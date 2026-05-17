# Music Genre Classification — AST Fine-Tuning

Pipeline for the Kaggle "Music Genre Classification from Mel Spectrograms (DL4CV)" competition.

Fine-tunes [Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778) (AST), pretrained on AudioSet, to classify 6 music genres from log-mel spectrograms.

**Current status:** rank 1 on public LB with 0.87222 (single-model AST). See `architecture.md` for the planned roadmap to push further.

---

## Setup

Requires Python ≥ 3.10 and a CUDA 12.8 capable GPU (Blackwell-tested on RTX 5070 Ti).

```bash
uv sync
```

`pyproject.toml` should pin torch/torchvision to the CUDA 12.8 PyTorch index. Verify the GPU is reachable:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda); x=torch.randn(8,8,device='cuda'); print((x@x).sum().item())"
```

## Data layout

Drop the unzipped Kaggle data so the structure is:

```
music-genre-classification-from-mel-spectrograms-dl4cv/
  spectrograms_unnormalized/
    data/
      Classical/   *.npy   (128 mel bins × 431 time frames, log scale, dB)
      Electronic/  *.npy
      Folk/        *.npy
      Hip-Hop/     *.npy
      Jazz/        *.npy
      Rock/        *.npy
    test/          *.npy   (unlabeled)
```

17,382 labeled clips (2,897 per genre, perfectly balanced) and 1,446 unlabeled test clips.

## Training

```bash
uv run python music_genre_ast.py
```

Trains AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) on a 90/10 stratified split. Best model is kept on disk via `EarlyStoppingCallback(patience=3)` and `load_best_model_at_end=True`. Output directory: `./ast-finetuned/checkpoint-XXXX/`.

Typical run on RTX 5070 Ti: ~28 minutes, stops around epoch 14–17, best val accuracy ≈ 97.5%.

## Inference

```bash
# best checkpoint, auto-resolved from trainer_state.json
uv run python infer_model.py

# explicit checkpoint
uv run python infer_model.py --checkpoint ./ast-finetuned/checkpoint-3920

# ensemble (logit averaging)
uv run python infer_model.py \
    --checkpoint ./ast-finetuned/checkpoint-3920 \
                 ./ast-finetuned-fold2/checkpoint-XXXX
```

Outputs:

```
submissions/
  ast-finetuned-audioset-10-10-0.4593_1models_20260501_184523/
    submission.csv     # clip_id, genre
    manifest.txt       # checkpoint paths and timestamp
```

## Pipeline summary

What's in `music_genre_ast.py`:

- Stratified 90/10 train/val split (preserves class balance)
- Train-only mean/std normalization (no val leakage)
- **Position-embedding interpolation** from pretrained 12×101 grid to 12×42 grid (preserves spatial prior — this is the single largest accuracy contributor; see `architecture.md`)
- SpecAugment time and frequency masking on training samples
- Mixup with α = 0.5 on training batches
- Cosine LR schedule with 10% warmup
- Discriminative LR (1e-5 backbone, 1e-4 classifier head)
- Weight decay 1e-2 (excluding bias and LayerNorm parameters)
- `EarlyStoppingCallback(patience=3)` on val accuracy
- bf16 mixed precision (Blackwell-friendly, fp16 alternative also supported)

## Why these choices?

For each design decision and how it impacts performance, see `architecture.md`.

## Files

| File | Purpose |
|---|---|
| `music_genre_ast.py` | Training script |
| `infer_model.py` | Inference + ensemble + submission CSV |
| `architecture.md` | Design rationale + roadmap |
| `README.md` | This file |
