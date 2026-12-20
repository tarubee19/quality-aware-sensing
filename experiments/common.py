import json, time, yaml, subprocess
from pathlib import Path
import numpy as np, torch
from src.data.dataset import SITES, available_participants, make_folds, load_set, load_aligned


def load_cfg(path):
    cfg = yaml.safe_load(open(path)); cfg["_data"] = yaml.safe_load(open(cfg["data_config"])); return cfg


def git_rev():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception: return "no-commit"


def make_splits(cfg, participants=None):
    cache = cfg["_data"]["cache_root"]; ps = participants or available_participants(cache)
    nw = {p: len(load_aligned(cache, p, keys=["hr", "t0_ms"])["hr"]) for p in ps}
    return make_folds(ps, cfg["n_folds"], cfg["n_val"], cfg["fold_seed"], nw), nw


def to_t(d, keys):
    return {k: torch.from_numpy(np.ascontiguousarray(d[k])) for k in keys}
