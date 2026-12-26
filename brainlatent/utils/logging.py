"""Console/file logging and a metric logger (JSONL, optional wandb)."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path


def setup_logging(out_dir: Path | None = None, main_process: bool = True, level=logging.INFO) -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level if main_process else logging.WARNING)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    root.addHandler(h)
    if out_dir is not None and main_process:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(out_dir) / "log.txt")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    for noisy in ("httpx", "urllib3", "PIL", "matplotlib", "h5py"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("brainlatent")


class MetricLogger:
    """Appends metrics to metrics.jsonl; forwards to wandb through accelerate if enabled."""

    def __init__(self, out_dir: Path, accelerator=None, use_tracker: bool = False):
        self.path = Path(out_dir) / "metrics.jsonl"
        self.accelerator, self.use_tracker = accelerator, use_tracker
        self.t0 = time.time()

    def log(self, metrics: dict, step: int) -> None:
        if self.accelerator is not None and not self.accelerator.is_main_process:
            return
        rec = {"step": step, "time": round(time.time() - self.t0, 1)}
        rec.update({k: (float(v) if hasattr(v, "__float__") else v) for k, v in metrics.items()})
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.use_tracker and self.accelerator is not None:
            self.accelerator.log(metrics, step=step)
