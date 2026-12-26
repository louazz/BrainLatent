"""Evaluate reconstructions: NSD metrics, uncertainty calibration, faithfulness.

    python -m brainlatent.eval.evaluate --config configs/eval.yaml [key=value ...]
    python -m brainlatent.eval.evaluate --debug

Reads {output_root}/{eval.recon_dir}/{mode}/ written by reconstruct.py, and writes to
{output_root}/{run_name}/:
    results.csv       long format: mode, subject, metric, value  (subject "mean" = across subjects)
    per_trial.csv     per-trial metrics and uncertainties
    calibration.json  Spearman, ECE, AURC per uncertainty type
    report.md         tables + figures/
Faithfulness = metric(real) - metric(prior-only mode), for every control mode present.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch

from brainlatent.data.stimuli import open_stimuli
from brainlatent.eval import calibration as cal
from brainlatent.eval import metrics as M
from brainlatent.eval import report as R
from brainlatent.inference.reconstruct import MODES
from brainlatent.train.common import config_from_args, make_parser, resolve_output, setup_run

log = logging.getLogger(__name__)
LOWER_IS_BETTER = {"effnet_b1", "swav", "clip_err", "one_minus_ssim"}


def load_png(path: Path) -> torch.Tensor:
    from PIL import Image

    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1)


def load_mode(mode_dir: Path, recon_root: Path, recon_image: str) -> dict:
    with open(mode_dir / "trials.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["subject"], r["image_id"] = int(r["subject"]), int(r["image_id"])
        r["pixel_unc"], r["semantic_unc"] = float(r["pixel_unc"]), float(r["semantic_unc"])
        r["abs_dir"] = str(recon_root / r["dir"])
    pred = dict(np.load(mode_dir / "predictions.npz"))
    return {"rows": rows, "pred": pred, "recon_image": recon_image}


def evaluate_subject(rows, pred, subject, stimuli, feature_models, gt_feat_cache, ec, device) -> tuple[dict, list]:
    rows = [r for r in rows if r["subject"] == subject]
    ids = [r["image_id"] for r in rows]
    recon = torch.stack([load_png(Path(r["abs_dir"]) / f"{ec.recon_image}.png") for r in rows]).float() / 255
    gt = stimuli.get(ids) if stimuli is not None else torch.stack(
        [load_png(Path(r["abs_dir"]) / "gt.png") for r in rows]).float() / 255
    size = int(ec.image_size)
    res = {}
    pix = M.pixcorr_per_image(gt, recon, size, gray=bool(ec.get("pixcorr_gray", False)))
    ssim = M.ssim_per_image(gt, recon, size)
    res["pixcorr"], res["ssim"] = float(pix.mean()), float(ssim.mean())
    bs = int(ec.batch_size)
    for fm in feature_models:
        key = (fm.name, subject, tuple(ids))
        if key not in gt_feat_cache:
            gt_feat_cache[key] = fm.features(gt, bs, device)
        g, p = gt_feat_cache[key], fm.features(recon, bs, device)
        if fm.metric == "2way":
            res[fm.name], _ = M.two_way_identification(g, p)
        else:
            res[fm.name] = float(M.correlation_distance(g, p).mean())
    # retrieval on all predicted items of this subject (independent of max_trials)
    sel = pred["subject"] == subject
    fwd, bwd = M.retrieval_accuracy(pred["c_hat"][sel], pred["c"][sel], int(ec.retrieval.n_candidates),
                                    int(ec.retrieval.n_draws), seed=int(ec.get("seed", 0)))
    res["retrieval_image"], res["retrieval_brain"] = fwd, bwd
    # generator-CLIP space: per-trial distance to gt embedding and 2-way accuracy
    c_by_id = {int(i): c for i, c in zip(pred["image_id"][sel], pred["c"][sel])}
    emb_key = "medoid_embed" if ec.recon_image == "medoid" else "mean_embed"
    rec_emb = np.stack([np.load(Path(r["abs_dir"]) / "arrays.npz")[emb_key] for r in rows])
    c_gt = np.stack([c_by_id[i] for i in ids])
    clip_err = M.cosine_distance(rec_emb, c_gt)
    clip_acc = M.clip_identification_per_trial(rec_emb, c_gt)
    res["clip_err"], res["clip_2way_gen"] = float(clip_err.mean()), float(clip_acc.mean())
    res["pixel_unc"] = float(np.mean([r["pixel_unc"] for r in rows]))
    res["semantic_unc"] = float(np.mean([r["semantic_unc"] for r in rows]))
    res["n_trials"] = len(rows)
    per_trial = []
    for k, r in enumerate(rows):
        per_trial.append({"subject": subject, "image_id": r["image_id"], "pixcorr": float(pix[k]),
                          "ssim": float(ssim[k]), "one_minus_ssim": float(1 - ssim[k]),
                          "clip_err": float(clip_err[k]), "clip_acc": float(clip_acc[k]),
                          "pixel_unc": r["pixel_unc"], "semantic_unc": r["semantic_unc"], "abs_dir": r["abs_dir"]})
    return res, per_trial


def run_calibration(per_trial: list[dict], ec, fig_dir: Path, tag: str) -> dict:
    out = {}
    if len(per_trial) < 4:
        return out
    acc = np.array([t["clip_acc"] for t in per_trial])
    errors = {"one_minus_ssim": np.array([t["one_minus_ssim"] for t in per_trial]),
              "clip_err": np.array([t["clip_err"] for t in per_trial])}
    for ukey in ec.uncertainty:
        u = np.array([t[ukey] for t in per_trial])
        rep = cal.calibration_report(u, errors, acc, int(ec.calibration_bins), seed=int(ec.get("seed", 0)))
        R.plot_reliability(rep["reliability"], fig_dir / f"reliability_{tag}_{ukey}.png", f"{tag}: {ukey}")
        R.plot_coverage(rep["coverage"], fig_dir / f"coverage_{tag}_{ukey}.png", f"{tag}: {ukey}")
        out[ukey] = {
            "spearman": {k: {"rho": v[0], "p": v[1]} for k, v in rep["spearman"].items()},
            "ece": rep["reliability"]["ece"],
            "aurc": {k: {kk: c[kk] for kk in ("aurc", "aurc_oracle", "aurc_random")}
                     for k, c in rep["coverage"].items()},
        }
    return out


def main(argv=None):
    args = make_parser(__doc__, "configs/eval.yaml").parse_args(argv)
    cfg = config_from_args(args)
    out = setup_run(cfg)
    ec = cfg.eval
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    recon_root = resolve_output(cfg, ec.recon_dir)
    modes = ec.get("modes") or [m for m in MODES if (recon_root / m / "trials.csv").exists()]
    if "real" not in modes:
        raise FileNotFoundError(f"no 'real' reconstructions under {recon_root}")
    device = torch.device("cuda" if torch.cuda.is_available() and ec.get("device", "auto") != "cpu" else "cpu")
    stimuli = open_stimuli(cfg, "test", required=False)  # ground-truth images (test subset in lean mode)
    feature_models = [M.build_feature_model(n, device) for n in ec.feature_models]

    results: dict[str, dict] = {}
    per_trial_all: dict[str, list] = {}
    gt_cache: dict = {}
    for mode in modes:
        md = load_mode(recon_root / mode, recon_root, ec.recon_image)
        subjects = sorted({r["subject"] for r in md["rows"]})
        results[mode], per_trial_all[mode] = {}, []
        for s in subjects:
            res, pt = evaluate_subject(md["rows"], md["pred"], s, stimuli, feature_models, gt_cache, ec, device)
            results[mode][str(s)] = res
            per_trial_all[mode] += pt
            log.info("[%s] subj%02d  %s", mode, s, "  ".join(f"{k}={v:.3f}" for k, v in res.items()
                                                             if isinstance(v, float)))
        keys = [k for k in next(iter(results[mode].values())) if k != "n_trials"]
        results[mode]["mean"] = {k: float(np.mean([results[mode][str(s)][k] for s in subjects])) for k in keys}

    # faithfulness: real minus control
    faith = {}
    for mode in modes:
        if mode == "real":
            continue
        faith[mode] = {k: results["real"]["mean"][k] - results[mode]["mean"][k] for k in results["real"]["mean"]
                       if k in results[mode]["mean"]}

    calib = {"pooled": run_calibration(per_trial_all["real"], ec, fig_dir, "real")}
    for s in sorted({t["subject"] for t in per_trial_all["real"]}):
        calib[f"subj{s:02d}"] = run_calibration([t for t in per_trial_all["real"] if t["subject"] == s], ec,
                                                fig_dir, f"real_subj{s:02d}")
    R.plot_examples(per_trial_all["real"], fig_dir / "examples_real.png")

    # ---- write outputs ----
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "subject", "metric", "value"])
        for mode, by_s in results.items():
            for s, res in by_s.items():
                for k, v in res.items():
                    w.writerow([mode, s, k, v])
        for mode, gap in faith.items():
            for k, v in gap.items():
                w.writerow([f"gap_real_minus_{mode}", "mean", k, v])
    with open(out / "per_trial.csv", "w", newline="") as f:
        fields = ["mode", "subject", "image_id", "pixcorr", "ssim", "one_minus_ssim", "clip_err", "clip_acc",
                  "pixel_unc", "semantic_unc"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for mode, pts in per_trial_all.items():
            for t in pts:
                w.writerow(dict(t, mode=mode))
    (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    write_report(out, cfg, results, faith, calib, modes)
    log.info("evaluation written to %s", out)
    return out


def write_report(out: Path, cfg, results, faith, calib, modes) -> None:
    ec = cfg.eval
    metric_cols = ["pixcorr", "ssim", *[n for n in ec.feature_models], "retrieval_image", "retrieval_brain",
                   "clip_2way_gen", "clip_err", "pixel_unc", "semantic_unc"]
    lines = ["# BrainLatent evaluation report", "",
             f"Reconstructions: `{resolve_output(cfg, ec.recon_dir)}` (image used: **{ec.recon_image}**).",
             "Metric conventions follow MindEye2 (see `brainlatent/eval/metrics.py`). Lower is better for "
             "`effnet_b1`, `swav` and `clip_err`; 2-way scores have chance 0.5.", ""]
    for mode in modes:
        rows = [dict(subject=s, **{k: v for k, v in r.items() if k in metric_cols}) for s, r in results[mode].items()]
        lines += [f"## Mode: {mode}", "", R.markdown_table(rows, ["subject"] + [c for c in metric_cols
                                                                                if c in rows[0]]), ""]
    if faith:
        lines += ["## Faithfulness (real − prior-only, subject mean)", "",
                  "Positive gaps on higher-is-better metrics mean the reconstruction depends on the actual fMRI.", ""]
        rows = [dict(control=m, **{k: v for k, v in g.items() if k in metric_cols}) for m, g in faith.items()]
        lines += [R.markdown_table(rows, ["control"] + [c for c in metric_cols if c in rows[0]]), ""]
    pooled = calib.get("pooled", {})
    if pooled:
        lines += ["## Uncertainty calibration (real mode, all subjects pooled)", "",
                  "Spearman ρ(uncertainty, error) > 0 means uncertain trials are worse. ECE uses an isotonic, "
                  "cross-fitted map from uncertainty to expected CLIP 2-way accuracy. AURC: area under "
                  "error-vs-coverage (lower is better).", ""]
        rows = []
        for u, d in pooled.items():
            rows.append({"uncertainty": u, "rho(1-SSIM)": d["spearman"]["one_minus_ssim"]["rho"],
                         "rho(CLIP err)": d["spearman"]["clip_err"]["rho"], "ECE": d["ece"],
                         "AURC CLIP": d["aurc"]["clip_err"]["aurc"],
                         "AURC CLIP random": d["aurc"]["clip_err"]["aurc_random"],
                         "AURC CLIP oracle": d["aurc"]["clip_err"]["aurc_oracle"]})
        lines += [R.markdown_table(rows, list(rows[0])), ""]
        for u in pooled:
            lines += [f"![reliability {u}](figures/reliability_real_{u}.png) "
                      f"![coverage {u}](figures/coverage_real_{u}.png)", ""]
    lines += ["## Examples (least and most semantically uncertain)", "", "![examples](figures/examples_real.png)", ""]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
