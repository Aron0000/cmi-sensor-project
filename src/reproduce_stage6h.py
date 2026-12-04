# -*- coding: utf-8 -*-
"""Rebuild and verify every posterior needed by stage6h_freeze.py.

The portable result is artifacts/stage6h (about 4 MB), which is intentionally
outside the ignored outputs/ directory. Completed folds are reused. No model
from another experiment is accepted as a substitute for a missing member.

Run from any directory:
    ./.venv/Scripts/python.exe -u src/reproduce_stage6h.py
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PY = Path(sys.executable)
S2C = ROOT / "outputs/stage2c"
S2E = ROOT / "outputs/stage2e"
BUNDLE = ROOT / "artifacts/stage6h"
LOGS = ROOT / "logs"

RECIPES = {
    "public_cnn": ["--tag", "public_cnn", "--epochs", "120", "--folds", "5",
                   "--batch", "64", "--patience", "30", "--lr", "0.001",
                   "--seed", "42", "--hier-loss", "0"],
    # The paper's member table specifies 160 epochs. An older scratch note said
    # 180; the manuscript is the authoritative public protocol.
    "cnn_hier": ["--tag", "cnn_hier", "--epochs", "160", "--folds", "5",
                 "--batch", "64", "--patience", "30", "--lr", "0.001",
                 "--seed", "43", "--hier-loss", "1"],
    "m42": ["--tag", "m42", "--epochs", "180", "--batch", "128", "--seed", "42",
            "--hier-loss", "1", "--lam8", "0", "--blend8", "0"],
    "m43": ["--tag", "m43", "--epochs", "180", "--batch", "128", "--seed", "43",
            "--hier-loss", "1", "--lam8", "0", "--blend8", "0"],
    "m44": ["--tag", "m44", "--epochs", "180", "--batch", "128", "--seed", "44",
            "--hier-loss", "1", "--lam8", "0", "--blend8", "0"],
    "tf42": ["--tag", "tf42", "--epochs", "180", "--batch", "64", "--patience", "45",
             "--lr", "0.0006", "--wd", "0.003", "--seed", "42", "--hier-loss", "1",
             "--aux-mid", "0.2", "--folds", "0,1,2,3,4"],
}
MEMBERS = ["cnn_hier", "m43", "m44", "m42", "tf42"]
EXPECTED_ARGS = {
    "public_cnn": dict(epochs=120, folds=5, batch=64, patience=30, lr=0.001, seed=42, hier_loss=0.0),
    "cnn_hier": dict(epochs=160, folds=5, batch=64, patience=30, lr=0.001, seed=43, hier_loss=1.0),
    "m42": dict(epochs=180, batch=128, seed=42, hier_loss=1.0, lam8=0.0, blend8=0.0),
    "m43": dict(epochs=180, batch=128, seed=43, hier_loss=1.0, lam8=0.0, blend8=0.0),
    "m44": dict(epochs=180, batch=128, seed=44, hier_loss=1.0, lam8=0.0, blend8=0.0),
    "tf42": dict(epochs=180, batch=64, patience=45, lr=0.0006, wd=0.003, seed=42,
                 hier_loss=1.0, aux_mid=0.2, folds="0,1,2,3,4"),
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(name, args, dry_run=False):
    cmd = [str(PY), "-u", str(SRC / name)] + [str(x) for x in args]
    print(f"\n[{datetime.now().isoformat(timespec='seconds')}] RUN {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"reproduce_{Path(name).stem}.log"
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1")
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                              stderr=subprocess.STDOUT)
    if proc.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"{name} failed ({proc.returncode}); see {log_path}\n{tail}")
    print(f"[OK] {name}; log={log_path}", flush=True)


def valid_oof(path, shape):
    if not path.exists():
        return False
    p = np.load(path, allow_pickle=False)
    return p.shape == shape and np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=2e-4)


def preflight():
    required = [ROOT / "outputs/stage1/train_cache.parquet",
                ROOT / "outputs/stage1/train_sequence_index.csv",
                ROOT / "cmi-detect-behavior-with-sensor-data/train_demographics.csv",
                ROOT / "outputs/stage6/orientation_meta.json",
                ROOT / "outputs/stage6/orientation_oof_proba.npy",
                ROOT / "outputs/stage6/orientation_oof_pred.npy"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("missing prerequisites:\n  " + "\n  ".join(missing))


def validate_outputs():
    y = np.load(S2C / "tf42_y.npy")
    groups = np.load(S2C / "tf42_groups.npy", allow_pickle=True).astype(str)
    classes = json.load(open(S2C / "tf42_classes.json"))
    shape = (len(y), len(classes))
    public_args = json.load(open(S2C / "public_cnn_metrics.json"))["args"]
    for key, expected in EXPECTED_ARGS["public_cnn"].items():
        if public_args.get(key) != expected:
            raise ValueError(f"public_cnn recipe mismatch for {key}: {public_args.get(key)} != {expected}")
    for member in MEMBERS:
        metrics_path = S2C / f"{member}_metrics.json"
        if not metrics_path.exists():
            raise ValueError(f"missing training metadata: {metrics_path}")
        actual_args = json.load(open(metrics_path))["args"]
        for key, expected in EXPECTED_ARGS[member].items():
            if actual_args.get(key) != expected:
                raise ValueError(f"{member} recipe mismatch for {key}: {actual_args.get(key)} != {expected}")
        path = S2C / f"{member}_oof_full.npy"
        if not valid_oof(path, shape):
            raise ValueError(f"missing/invalid posterior: {path}")
        if not np.array_equal(np.load(S2C / f"{member}_y.npy"), y):
            raise ValueError(f"label mismatch: {member}")
        if not np.array_equal(np.load(S2C / f"{member}_groups.npy", allow_pickle=True).astype(str), groups):
            raise ValueError(f"subject mismatch: {member}")
        if json.load(open(S2C / f"{member}_classes.json")) != classes:
            raise ValueError(f"class-order mismatch: {member}")
    if not valid_oof(S2E / "gbt_slevel_oof.npy", shape):
        raise ValueError("missing/invalid GBT-S posterior")
    if json.load(open(S2E / "classes.json"))["classes"] != classes:
        raise ValueError("GBT-S class order mismatch")
    print(f"[validate] six posteriors aligned: n={len(y)}, classes={len(classes)}, "
          f"subjects={len(np.unique(groups))}", flush=True)


def verify_bundle(dry_run=False):
    sums = BUNDLE / "SHA256SUMS.txt"
    if not sums.exists():
        raise FileNotFoundError(f"bundle checksum file missing: {sums}")
    for line in sums.read_text().splitlines():
        expected, rel = line.split("  ", 1)
        path = BUNDLE / rel
        if not path.exists() or digest(path) != expected:
            raise ValueError(f"bundle checksum mismatch: {rel}")
    print("[verify] all bundle SHA256 checksums match", flush=True)
    if dry_run:
        return
    check_dir = LOGS / "stage6h_bundle_check"
    run("stage6h_freeze.py", ["--bundle", BUNDLE, "--output-dir", check_dir])
    original = json.load(open(BUNDLE / "results/stage6h_freeze.json"))
    replayed = json.load(open(check_dir / "stage6h_freeze.json"))
    ignored = {"runtime", "provenance"}
    original_science = {k: v for k, v in original.items() if k not in ignored}
    replayed_science = {k: v for k, v in replayed.items() if k not in ignored}
    if original_science != replayed_science:
        raise ValueError("bundle replay differs from archived scientific results")
    print("[verify] bundle-only replay reproduces every scientific field exactly", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-training", action="store_true",
                    help="validate existing posteriors, freeze and export only")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    started = time.time()
    if args.verify_only:
        verify_bundle(args.dry_run)
        return
    preflight()

    if not args.skip_training:
        base = ROOT / "outputs/stage2"
        if not all((base / f).exists() for f in ["features_raw.parquet", "oof_proba.npy", "oof_pred.npy"]):
            run("stage2_modeling.py", [], args.dry_run)
        else:
            print("[skip] stage2 baseline artifacts already exist", flush=True)

        run("stage2c_public_cnn.py", RECIPES["public_cnn"], args.dry_run)
        run("stage2c_public_cnn.py", RECIPES["cnn_hier"], args.dry_run)
        for member in ["m42", "m43", "m44"]:
            run("stage2f_champion.py", RECIPES[member], args.dry_run)
        run("stage2i_transformer.py", RECIPES["tf42"], args.dry_run)
        run("stage2e_slevel.py", ["--only-gbt-slevel"], args.dry_run)

    if args.dry_run:
        print("[dry-run] no files changed", flush=True)
        return
    validate_outputs()
    BUNDLE.mkdir(parents=True, exist_ok=True)
    import torch
    training_manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cudnn=torch.backends.cudnn.version(), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        seed=42, n_folds=5, split="StratifiedGroupKFold(shuffle=True, random_state=42), Target stratification, subject groups",
        note="OOF bundle replay is exact. Retraining on CUDA is not guaranteed bitwise identical to the lost historical run.",
        recipes=RECIPES,
        inputs={str(p.relative_to(ROOT)): digest(p) for p in [
            S2C / "chan_clean.npz", S2E / "gbt_slevel_oof.npy",
            *[S2C / f"{m}_oof_full.npy" for m in MEMBERS]]})
    json.dump(training_manifest, open(BUNDLE / "training_manifest.json", "w"), indent=2)
    run("stage6h_freeze.py", [])
    verify_bundle()
    print(f"[complete] portable bundle={BUNDLE}; elapsed={time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
