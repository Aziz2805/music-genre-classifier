# Architecture & Roadmap

This document explains why the current pipeline looks the way it does, and what to try next to improve the leaderboard score (currently 0.87222 on public LB, 97.5% on stratified val).

---

## Why AST and not something else?

The competition exposes pre-computed log-mel spectrograms as `.npy` arrays of shape (128, 431). Three families of models could plausibly handle this input:

1. **Image models** (ConvNeXt, EfficientNetV2, ViT, Swin) — treat the array as a 2-channel-broadcast image, fine-tune from ImageNet pretraining.
2. **Audio transformers** (AST, PaSST, BEATs, EAT, M2D) — designed to consume mel spectrograms with audio-specific pretraining (AudioSet).
3. **Custom CNN trained from scratch** — likely weakest at 15k samples.

We chose AST because the input format matches the model's expected input format almost exactly. AST was pretrained on ~2M AudioSet clips with the same 128-mel representation. AudioSet contains music genre classes already, so the pretrained features are pre-aligned with the downstream task. Image-pretrained models would need to bridge a much larger domain gap (natural images → spectrograms).

This decision required confirming that the data was raw mel arrays (`.npy`) rather than rendered RGB images (`.png`). If the dataset had been PNGs, AST would have been the wrong choice — colormap inversion is lossy.

Reference: Gong et al., "AST: Audio Spectrogram Transformer", Interspeech 2021. https://arxiv.org/abs/2104.01778

---

## What the current pipeline does, and why each piece exists

### Position embedding interpolation (highest-impact change)

AST was pretrained with `max_length=1024` time frames, producing a 12×101 patch grid plus 2 special tokens — total 1214 position embeddings. Our input has 431 time frames, producing a 12×42 grid (506 position embeddings).

`from_pretrained(..., ignore_mismatched_sizes=True)` discards the pretrained position embeddings on shape mismatch and reinitializes them randomly. That throws away learned spatial structure that took 2M AudioSet clips to learn, and forces the model to relearn it from 15k samples.

The fix is to bicubic-interpolate the pretrained 12×101 grid down to 12×42 along the time axis, then copy those interpolated weights into the new model. This preserves the spatial prior. In our run, epoch 1 val accuracy improved from a slow start to 77.5%, and the rest of training converged ~2× faster.

This trick is standard for ViT family models when fine-tuning at a different input resolution. See DeiT (Touvron et al. 2021) and ViT (Dosovitskiy et al. 2020).

### Stratified 90/10 split

Random splits on a balanced dataset can still produce noticeable per-class imbalance in val. With 6 classes and 1,739 val samples, stratification gives ~290 per class — enough that a 1pp accuracy change reflects real model behavior, not split noise.

### Train-only normalization

Mean and standard deviation are computed from training indices only, then applied to train, val, and test. Computing stats over the whole dataset would leak val/test distribution information. The practical effect at 15k samples is small, but methodology matters for reproducible comparisons.

### SpecAugment

Time masking (up to 192 frames, 2 masks per sample) and frequency masking (up to 48 bins, 2 masks per sample) applied at training time only. This is the standard regularizer in audio transformer fine-tuning. It adds robustness to small temporal/spectral occlusions and substantially reduces overfitting on small datasets.

Reference: Park et al., "SpecAugment", Interspeech 2019. https://arxiv.org/abs/1904.08779

### Mixup with α = 0.5

Beta(0.5, 0.5) mixing of input pairs and one-hot label pairs, with `λ = max(λ, 1−λ)` to keep one sample dominant. Smooths the decision boundary and adds a complementary regularizer to SpecAugment. The α value follows the AST paper.

Side effect to keep in mind: train loss has an irreducible floor with mixup because soft labels (e.g., 0.7 Jazz + 0.3 Rock) cannot be driven to zero. The train/eval loss gap is structural, not a bug.

Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018. https://arxiv.org/abs/1710.09412

### Cosine LR schedule with 10% warmup

Warmup prevents the random classifier head from sending destabilizing gradients into the pretrained encoder during the first few hundred steps. Cosine decay then anneals the LR smoothly toward zero, which is the recipe used in AST, ViT, BEATs, ConvNeXt fine-tuning. We do not use ReduceLROnPlateau because cosine is a fixed-shape schedule and starts decaying immediately rather than waiting for a plateau.

### Discriminative LR

Backbone LR = 1e-5, head LR = 1e-4. The classifier head starts from random init and needs to move 10× faster than the pretrained encoder, which only needs gentle adaptation. AdamW handles per-group LRs cleanly.

### Weight decay 1e-2 (excluding biases and LayerNorm)

Standard transformer recipe. Decay applied to weight matrices but not to biases or normalization parameters, which is the convention from BERT/ViT/AST training.

### Early stopping

`EarlyStoppingCallback(patience=3)` on val accuracy, combined with `load_best_model_at_end=True` and `metric_for_best_model="accuracy"`. This guarantees the final in-memory model is the best checkpoint, regardless of where in training that occurred. In our run, epoch 14 was best (97.52%); training continued through epoch 17 then stopped.

### bf16 mixed precision

bfloat16 has the same exponent range as float32 (no underflow at small gradient magnitudes), making it more stable for transformer fine-tuning than float16. Blackwell GPUs (RTX 5070 Ti included) handle bf16 natively in Tensor Cores. Halves memory and roughly doubles throughput vs fp32.

---

## Roadmap — what to try next

The current 87.22% LB vs 97.5% val gap suggests there is room to improve, either through stronger regularization (closing the val/test gap), ensembling (lower variance), or better base models (higher ceiling). Ordered by expected reward / effort ratio.

### 1. Test-Time Augmentation (TTA)

Run inference 4–8 times per test sample with different SpecAugment masks, average the resulting logits before argmax. Typical gain: 0.2–0.5 pp on top of a single model. Implementation cost: ~10 lines added to `infer_model.py`. Very low risk.

### 2. Calibration sanity check on val

Build a confusion matrix on val. If certain genre pairs (e.g. Jazz↔Folk, Electronic↔Hip-Hop) account for most errors, targeted strategies become possible (class-aware augmentation, per-class loss weighting, hard-negative mining). Implementation cost: ~20 lines of analysis code, no training rerun needed.

### 3. K-fold ensemble (5-fold stratified)

Train 5 models on 5 different stratified splits, average logits at inference. Strongest reliable improvement available. Typical gain: 1–2 pp. Cost: 5× training time (~2.5 hours total at current rate). Already supported by `infer_model.py` — just pass multiple `--checkpoint` paths.

### 4. Validate clip-level vs track-level identity

Music genre datasets often contain multiple clips from the same track. If train and test/val share tracks, the val accuracy is overoptimistic and the LB gap is partially explained. Check filenames and metadata for any track ID. If track leakage is found, redo the split with `GroupKFold(groups=track_ids)`. This won't directly improve the LB but will give an honest val number to optimize against.

### 5. Add a second base model and ensemble

Three candidates with different inductive biases:

- **PaSST** (Koutini et al. 2022) — AST + patchout regularization. Better data efficiency. https://arxiv.org/abs/2110.05069
- **BEATs** (Microsoft 2023) — iterative acoustic tokenizer + masked prediction. SOTA on AudioSet at the time. https://arxiv.org/abs/2212.09058
- **HTS-AT** (2022) — hierarchical Swin-style audio transformer. Smaller and faster than AST. https://arxiv.org/abs/2202.00874

Different architectural priors generally ensemble better than copies of the same model. Ensembling AST + BEATs typically gives larger gains than ensembling 2× AST.

### 6. ConvNeXt-V2 baseline (ablation, not necessarily for the LB)

Treat the spectrogram as a single-channel image and fine-tune a ConvNeXt-V2 (Woo et al. 2023, https://arxiv.org/abs/2301.00808) or DINOv3-pretrained ConvNeXt (Meta 2025, https://arxiv.org/abs/2508.10104) from `timm`. Domain mismatch (ImageNet → spectrograms) is real, but ConvNets bring different inductive biases — locality and translation equivariance — and often complement transformers in ensembles.

### 7. Longer training with stronger regularization

If the val→test gap survives the above, the model may be overfitting val itself. Try increasing:
- mixup α to 0.8
- SpecAugment time mask to 256
- weight decay to 5e-2
- and training for 30 epochs with the same cosine schedule

This is a "throw more regularization at it" pass — useful only after diagnostics in steps 2 and 4.

### 8. Pseudo-labeling from the test set

Run the current best model on test, take high-confidence predictions (probability > 0.95), add them to the training set, retrain. Standard semi-supervised technique. Typical gain: 0.5–1 pp on small datasets. Risk: if confident predictions are systematically biased, they reinforce the same bias.

---

## Things deliberately NOT in the roadmap

- **Custom architectures.** Designing a new model from scratch on 15k samples is hard to beat strong pretrained baselines.
- **Heavy hyperparameter sweeps.** Returns are usually small and the search space is large. Better to spend that compute on ensembling.
- **Image-style augmentations** (RandAugment, Cutout in image space, geometric distortions). Spectrograms have meaningful axes — frequency is not exchangeable with itself, and time has direction. Image augmentation libraries break this structure.
- **Switching to raw audio input.** The competition provides spectrograms, not audio. Reconstructing audio would be lossy and pointless.

---

## References

- Gong, Y., Chung, Y.-A., Glass, J. *AST: Audio Spectrogram Transformer.* Interspeech 2021. https://arxiv.org/abs/2104.01778
- Park, D. S. et al. *SpecAugment.* Interspeech 2019. https://arxiv.org/abs/1904.08779
- Zhang, H. et al. *mixup: Beyond Empirical Risk Minimization.* ICLR 2018. https://arxiv.org/abs/1710.09412
- Touvron, H. et al. *Training data-efficient image transformers (DeiT).* ICML 2021. https://arxiv.org/abs/2012.12877
- Koutini, K. et al. *Efficient Training of Audio Transformers with Patchout (PaSST).* Interspeech 2022. https://arxiv.org/abs/2110.05069
- Chen, S. et al. *BEATs: Audio Pre-Training with Acoustic Tokenizers.* ICML 2023. https://arxiv.org/abs/2212.09058
- Chen, K. et al. *HTS-AT.* ICASSP 2022. https://arxiv.org/abs/2202.00874
- Woo, S. et al. *ConvNeXt V2.* CVPR 2023. https://arxiv.org/abs/2301.00808
- Siméoni, O. et al. *DINOv3.* arXiv 2508.10104, August 2025. https://arxiv.org/abs/2508.10104
