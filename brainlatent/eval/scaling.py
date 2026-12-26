"""Data-scaling curve for Stage 3: metrics vs minutes of calibration data.

    python -m brainlatent.eval.scaling --config configs/stage3.yaml [key=value ...]

Reads {output_root}/{run_name}/scaling_quick.csv (written by stage3.py) and, when present,
full image metrics from {output_root}/{run_name}/subjXX_{m}min/eval/results.csv (written
by reconstruct.py + evaluate.py, see scripts/run_all.sh). Writes scaling.csv,
scaling.png and scaling.md next to them.
"""

from __future__ import annotations

import csv
import logging

from brainlatent.eval.report import markdown_table, plot_scaling
from brainlatent.train.common import config_from_args, make_parser, output_dir
from brainlatent.utils.logging import setup_logging

log = logging.getLogger(__name__)
FULL_METRICS = ("pixcorr", "ssim", "alexnet2", "alexnet5", "inception", "clip_vitl14", "effnet_b1", "swav",
                "clip_2way_gen", "semantic_unc", "mock")


def main(argv=None):
    args = make_parser(__doc__, "configs/stage3.yaml").parse_args(argv)
    cfg = config_from_args(args)
    root = output_dir(cfg)
    setup_logging(root)
    with open(root / "scaling_quick.csv") as f:
        rows = list(csv.DictReader(f))
    merged = []
    for r in rows:
        m, s = float(r["minutes"]), int(r["subject"])
        rec = {"minutes": m, "subject": s, "n_train_trials": int(r["n_train_trials"])}
        rec.update({k: float(r[k]) for k in ("retrieval_image", "retrieval_brain", "c_cosine", "z_mse")})
        full = root / f"subj{s:02d}_{m:g}min" / "eval" / "results.csv"
        if full.exists():
            with open(full) as f:
                for e in csv.DictReader(f):
                    if e["mode"] == "real" and e["subject"] == "mean" and e["metric"] in FULL_METRICS:
                        rec[e["metric"]] = float(e["value"])
        merged.append(rec)
    merged.sort(key=lambda r: r["minutes"])
    cols = list(dict.fromkeys(k for r in merged for k in r))
    with open(root / "scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(merged)
    metrics = [c for c in cols if c not in ("minutes", "subject", "n_train_trials")
               and all(c in r for r in merged)]
    plot_scaling([r["minutes"] for r in merged], {k: [r[k] for r in merged] for k in metrics},
                 root / "scaling.png", "test metrics vs calibration data")
    (root / "scaling.md").write_text("# Stage 3 data-scaling\n\n" + markdown_table(merged, cols) +
                                     "\n![scaling](scaling.png)\n")
    log.info("scaling curve: %s", root / "scaling.md")


if __name__ == "__main__":
    main()
