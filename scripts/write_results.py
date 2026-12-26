"""Collect one run's settings, training curves and evaluation into a plain-text results file.

    python scripts/write_results.py OUTPUT_ROOT RESULTS_TXT [--log LOG] [--note TEXT ...]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import yaml


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def training_section(stage_dir: Path, name: str) -> list[str]:
    rows = read_jsonl(stage_dir / "metrics.jsonl")
    if not rows:
        return [f"{name}: no metrics found in {stage_dir}"]
    val = [r for r in rows if any(k.startswith("val/") for k in r)]
    train = [r for r in rows if "train/loss" in r]
    out = [f"{name}  ({stage_dir})"]
    if train:
        last = train[-1]
        out.append(f"  steps: {last['step']}   wall time: {last.get('time', 0) / 3600:.2f} h   "
                   f"final train loss: {fmt(last['train/loss'])}")
    if val:
        best = min(val, key=lambda r: r.get("val/loss", float("inf")))
        for label, r in (("best val (lowest val/loss)", best), ("last val", val[-1])):
            kv = "  ".join(f"{k[4:]}={fmt(v)}" for k, v in r.items() if k.startswith("val/"))
            out.append(f"  {label} @ step {r['step']}: {kv}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output_root")
    ap.add_argument("results_txt")
    ap.add_argument("--log", default=None, help="pipeline log with '=== ... ===' step lines and timestamps")
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--eval-dir", default="eval", help="evaluation folder, relative to output_root")
    a = ap.parse_args()
    root = Path(a.output_root)
    L: list[str] = []
    bar = "=" * 100
    L += [bar, "BrainLatent results", f"written {time.strftime('%Y-%m-%d %H:%M')}   output root: {root}", bar, ""]

    cfg_p = root / "stage2" / "config.yaml"
    if cfg_p.exists():
        c = yaml.safe_load(cfg_p.read_text())
        m, d = c.get("model", {}), c.get("data", {})
        L += ["SETTINGS",
              f"  subjects: {d.get('subjects')}   betas dtype: {d.get('betas_dtype', 'float32')}   "
              f"stimuli: {d.get('stimuli', {}).get('source', 'local')}",
              f"  model: tokens={m.get('n_tokens')} dim={m.get('dim')} "
              f"encoder depth={(m.get('encoder') or {}).get('depth')} adapter rank={(m.get('adapter') or {}).get('rank')}",
              ""]
    rc_p = root / "recon" / "config.yaml"
    if rc_p.exists():
        rc = yaml.safe_load(rc_p.read_text()).get("reconstruct", {})
        L += [f"  reconstruction: K={rc.get('K')} steps={rc.get('num_inference_steps')} strength={rc.get('strength')} "
              f"guidance={rc.get('guidance_scale')} test_mode={rc.get('test_mode')}", ""]
    if a.note:
        L += ["NOTES / DEVIATIONS FROM THE SPEC DEFAULTS"] + [f"  - {n}" for n in a.note] + [""]

    L += ["TRAINING", *training_section(root / "stage1", "Stage 1 (MAE pre-training)"), "",
          *training_section(root / "stage2", "Stage 2 (alignment to CLIP / VAE targets)"), ""]

    for mode_dir in sorted((root / "recon").glob("*/trials.csv")):
        n = sum(1 for _ in open(mode_dir)) - 1
        L.append(f"  reconstructed trials, mode {mode_dir.parent.name}: {n}")
    L.append("")

    rep = root / a.eval_dir / "report.md"
    L += [bar, f"EVALUATION ({a.eval_dir}/report.md)", bar]
    L += [rep.read_text() if rep.exists() else f"missing: {rep}", ""]
    cal = root / a.eval_dir / "calibration.json"
    if cal.exists():
        L += [f"CALIBRATION ({a.eval_dir}/calibration.json)", json.dumps(json.loads(cal.read_text()), indent=2), ""]
    res = root / a.eval_dir / "results.csv"
    if res.exists():
        L += [f"RAW RESULTS ({a.eval_dir}/results.csv)", res.read_text(), ""]

    if a.log and Path(a.log).exists():
        steps = [ln for ln in Path(a.log).read_text().splitlines() if ln.startswith("[") and "===" in ln]
        L += ["PIPELINE TIMELINE", *[f"  {s}" for s in steps], ""]
    du = shutil.disk_usage(root)
    L += [f"free disk at end: {du.free / 1e9:.1f} GB", ""]
    Path(a.results_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results_txt).write_text("\n".join(L))
    print(f"wrote {a.results_txt}")


if __name__ == "__main__":
    main()
