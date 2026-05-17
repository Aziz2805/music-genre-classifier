# -*- coding: utf-8 -*-
"""
Inference script for AST music genre classifier.

Loads a trained checkpoint, runs inference on the test set,
writes submission.csv to a folder named:
    submissions/<checkpoint_name>_<timestamp>/

Usage:
    uv run python infer_model.py --checkpoint ./ast-finetuned/checkpoint-3430
    uv run python infer_model.py                              # auto-pick latest
"""

import argparse
import re
from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import ASTForAudioClassification


# ----------------------------------------------------------------------
# Same constants/dataset as training
# ----------------------------------------------------------------------
DATA_ROOT = Path(
    "music-genre-classification-from-mel-spectrograms-dl4cv/"
    "spectrograms_unnormalized"
)
DATA_DIR = DATA_ROOT / "data"
TEST_DIR = DATA_ROOT / "test"


def discover_genres():
    return sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])


def index_test(test_dir):
    return [(f, None) for f in sorted(test_dir.glob("*.npy"))]


def index_train_for_stats():
    GENRES = discover_genres()
    GENRE_TO_IDX = {g: i for i, g in enumerate(GENRES)}
    samples = []
    for genre in GENRES:
        for f in sorted((DATA_DIR / genre).glob("*.npy")):
            samples.append((f, GENRE_TO_IDX[genre]))
    return samples


def compute_train_stats(train_samples):
    """Same train-only mean/std as during training."""
    n_pixels, sum_x, sum_x2 = 0, 0.0, 0.0
    for fp, _ in train_samples:
        arr = np.load(fp).astype(np.float64)
        n_pixels += arr.size
        sum_x += arr.sum()
        sum_x2 += (arr ** 2).sum()
    mean = sum_x / n_pixels
    std = np.sqrt(sum_x2 / n_pixels - mean ** 2)
    return mean, std


class SpectrogramDataset(Dataset):
    def __init__(self, samples, mean, std):
        self.samples = samples
        self.mean = np.float32(mean)
        self.std = np.float32(std)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fp, _ = self.samples[idx]
        spec = np.load(fp).astype(np.float32)
        spec = (spec - self.mean) / self.std
        spec = torch.from_numpy(spec).T.contiguous()  # (T, F)
        return {"input_values": spec, "stem": fp.stem}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def find_best_checkpoint(root="./ast-finetuned"):
    """
    Return the BEST checkpoint under `root`.

    Strategy:
      1. Look at every checkpoint-*/trainer_state.json. The most recent one
         (highest step) records `best_model_checkpoint` -- the path the HF
         Trainer considered best at the end of training. Prefer that.
      2. If that path doesn't exist on disk (e.g. it was rotated out), fall
         back to scanning each checkpoint's `best_metric` and picking the
         max.
      3. Last resort: latest checkpoint by step number.
    """
    import json
    root = Path(root)
    if not root.exists():
        return None
    ckpts = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
    if not ckpts:
        return None

    def step_of(p):
        m = re.match(r"checkpoint-(\d+)", p.name)
        return int(m.group(1)) if m else -1
    ckpts.sort(key=step_of)

    # 1. consult most-recent trainer_state.json
    latest_state = ckpts[-1] / "trainer_state.json"
    if latest_state.exists():
        try:
            state = json.loads(latest_state.read_text(encoding="utf-8"))
            best_path = state.get("best_model_checkpoint")
            if best_path and Path(best_path).exists():
                return Path(best_path)
        except Exception:
            pass

    # 2. scan each checkpoint for its `best_metric`
    best, best_score = None, -float("inf")
    for c in ckpts:
        sf = c / "trainer_state.json"
        if not sf.exists():
            continue
        try:
            s = json.loads(sf.read_text(encoding="utf-8"))
            score = s.get("best_metric")
            if score is not None and score > best_score:
                best_score = score
                best = c
        except Exception:
            continue
    if best is not None:
        return best

    # 3. fallback
    return ckpts[-1]


def collate(batch):
    return {
        "input_values": torch.stack([b["input_values"] for b in batch]),
        "stems": [b["stem"] for b in batch],
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        nargs="+",                 # accept 1 or more
        default=None,
        help="Path(s) to trained checkpoint folder(s). "
             "If multiple are given, logits are averaged (ensemble). "
             "Default: BEST checkpoint under ./ast-finetuned (via trainer_state.json)",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out_root", default="submissions")
    args = parser.parse_args()

    # --- resolve checkpoint list ---
    if args.checkpoint is None:
        best = find_best_checkpoint()
        if best is None:
            raise SystemExit("No checkpoint found under ./ast-finetuned")
        ckpts = [best]
    else:
        ckpts = [Path(c) for c in args.checkpoint]
    for c in ckpts:
        assert c.exists(), f"Checkpoint not found: {c}"
    print(f"Using {len(ckpts)} checkpoint(s):")
    for c in ckpts:
        print(f"  - {c}")

    # --- prepare data ---
    GENRES = discover_genres()
    IDX_TO_GENRE = {i: g for i, g in enumerate(GENRES)}
    NUM_CLASSES = len(GENRES)
    print(f"Genres: {GENRES}")

    print("Computing TRAIN mean/std (same as training) ...")
    train_samples = index_train_for_stats()
    train_mean, train_std = compute_train_stats(train_samples)
    print(f"mean={train_mean:.3f} std={train_std:.3f}")

    test_samples = index_test(TEST_DIR)
    test_ds = SpectrogramDataset(test_samples, train_mean, train_std)
    print(f"Test clips: {len(test_ds)}")

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate,
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    autocast_dtype = torch.bfloat16 if use_cuda else torch.float32

    # --- run each checkpoint, accumulate logits ---
    all_stems = None
    summed_logits = None
    model_names = []

    for ckpt_path in ckpts:
        print(f"\nLoading {ckpt_path} ...")
        model = ASTForAudioClassification.from_pretrained(str(ckpt_path)).to(device)
        model.eval()

        # Try config._name_or_path (e.g. "MIT/ast-finetuned-audioset-10-10-0.4593")
        # then fall back to model_type (e.g. "audio-spectrogram-transformer").
        cfg = model.config
        raw = getattr(cfg, "_name_or_path", "") or getattr(cfg, "model_type", "")
        # last path component, sanitized for filesystems
        short = Path(raw).name if raw else "model"
        short = re.sub(r"[^A-Za-z0-9._-]+", "_", short).strip("_") or "model"
        model_names.append(short)

        stems_this = []
        logits_this = []
        with torch.no_grad():
            for batch in test_loader:
                x = batch["input_values"].to(device, non_blocking=True)
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                        out = model(input_values=x).logits
                else:
                    out = model(input_values=x).logits
                logits_this.append(out.float().cpu())
                stems_this.extend(batch["stems"])
        logits_this = torch.cat(logits_this, dim=0)

        if summed_logits is None:
            summed_logits = logits_this
            all_stems = stems_this
        else:
            assert stems_this == all_stems, "Test order mismatch across checkpoints"
            summed_logits = summed_logits + logits_this

        del model
        if use_cuda:
            torch.cuda.empty_cache()

    avg_logits = summed_logits / len(ckpts)
    preds = avg_logits.argmax(dim=-1).numpy()
    print("\nPrediction distribution:",
          Counter(IDX_TO_GENRE[p] for p in preds))

    # --- output folder: <model_tag>_<n_models>models_<timestamp> ---
    # If all checkpoints share the same model name, use it; else "mixed".
    unique = sorted(set(model_names))
    model_tag = unique[0] if len(unique) == 1 else "mixed"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / f"{model_tag}_{len(ckpts)}models_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame(
        {
            "clip_id": all_stems,
            "genre": [IDX_TO_GENRE[p] for p in preds],
        }
    )
    out_csv = out_dir / "submission.csv"
    submission.to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(submission)} rows)")
    print(submission.head())

    # also dump a small manifest of which checkpoints were used
    manifest = out_dir / "manifest.txt"
    with manifest.open("w") as f:
        f.write(f"timestamp: {ts}\n")
        f.write(f"model_tag: {model_tag}\n")
        f.write(f"n_models: {len(ckpts)}\n")
        for c, name in zip(ckpts, model_names):
            f.write(f"checkpoint: {c}    (model={name})\n")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
