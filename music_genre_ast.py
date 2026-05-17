# -*- coding: utf-8 -*-
"""
Music Genre Classification with AST (fine-tuned on AudioSet)

Key features:
  - Stratified train/val split (10% per genre)
  - Train-only mean/std (no leakage)
  - SpecAugment (time + frequency masking) at training time
  - Mixup with Beta(alpha, alpha)
  - Cosine LR schedule with warmup
  - Discriminative LR (lower on backbone, higher on head)
  - Weight decay
  - Position-embedding interpolation: pretrained 1024-frame grid -> 431-frame grid
  - EarlyStoppingCallback (patience=3 evals)
  - bf16 (preferred on Blackwell GPUs like RTX 5070 Ti)
  - Test inference + submission CSV
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from collections import Counter

import kagglehub
import evaluate
from sklearn.model_selection import train_test_split
from transformers import (
    ASTForAudioClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    DATA_ROOT = Path(
        "music-genre-classification-from-mel-spectrograms-dl4cv/"
        "spectrograms_unnormalized"
    )
    DATA_DIR = DATA_ROOT / "data"
    TEST_DIR = DATA_ROOT / "test"
    assert DATA_DIR.exists(), f"Data dir not found at {DATA_DIR}"
    assert TEST_DIR.exists(), f"Test dir not found at {TEST_DIR}"

    GENRES = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    GENRE_TO_IDX = {g: i for i, g in enumerate(GENRES)}
    IDX_TO_GENRE = {i: g for g, i in GENRE_TO_IDX.items()}
    NUM_CLASSES = len(GENRES)
    print(f"Found {NUM_CLASSES} genres: {GENRES}")

    def index_split(split_dir, is_test=False):
        samples = []
        if is_test:
            for f in sorted(split_dir.glob("*.npy")):
                samples.append((f, None))
        else:
            for genre in GENRES:
                genre_dir = split_dir / genre
                for f in sorted(genre_dir.glob("*.npy")):
                    samples.append((f, GENRE_TO_IDX[genre]))
        return samples

    all_samples = index_split(DATA_DIR)
    test_samples = index_split(TEST_DIR, is_test=True)
    print(f"Total labeled clips: {len(all_samples)}")
    print(f"Test clips:          {len(test_samples)}")
    print("Class balance:", Counter(IDX_TO_GENRE[s[1]] for s in all_samples))

    # ------------------------------------------------------------------
    # Stratified split (10% per genre)
    # ------------------------------------------------------------------
    labels = [s[1] for s in all_samples]
    train_idx, val_idx = train_test_split(
        np.arange(len(all_samples)),
        test_size=0.10,
        stratify=labels,
        random_state=SEED,
    )
    train_samples = [all_samples[i] for i in train_idx]
    val_samples = [all_samples[i] for i in val_idx]
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")
    print("Val class balance:", Counter(IDX_TO_GENRE[s[1]] for s in val_samples))

    # ------------------------------------------------------------------
    # Train-only mean/std (no leakage)
    # ------------------------------------------------------------------
    print("\nComputing mean/std on TRAIN split only ...")
    n_pixels, sum_x, sum_x2 = 0, 0.0, 0.0
    for fp, _ in train_samples:
        arr = np.load(fp).astype(np.float64)
        n_pixels += arr.size
        sum_x += arr.sum()
        sum_x2 += (arr ** 2).sum()
    TRAIN_MEAN = sum_x / n_pixels
    TRAIN_STD = np.sqrt(sum_x2 / n_pixels - TRAIN_MEAN ** 2)
    print(f"Train mean: {TRAIN_MEAN:.3f} | Train std: {TRAIN_STD:.3f}")

    # ------------------------------------------------------------------
    # Dataset with SpecAugment (train only)
    # ------------------------------------------------------------------
    class SpectrogramDataset(Dataset):
        def __init__(
            self,
            samples,
            mean,
            std,
            training=False,
            time_mask_param=192,
            freq_mask_param=48,
            n_time_masks=2,
            n_freq_masks=2,
        ):
            self.samples = samples
            self.mean = np.float32(mean)
            self.std = np.float32(std)
            self.training = training
            self.time_mask_param = time_mask_param
            self.freq_mask_param = freq_mask_param
            self.n_time_masks = n_time_masks
            self.n_freq_masks = n_freq_masks

        def __len__(self):
            return len(self.samples)

        def _spec_augment(self, spec):
            T, F_ = spec.shape
            for _ in range(self.n_time_masks):
                t = random.randint(0, self.time_mask_param)
                t = min(t, T)
                if t > 0:
                    t0 = random.randint(0, T - t)
                    spec[t0:t0 + t, :] = 0.0
            for _ in range(self.n_freq_masks):
                f = random.randint(0, self.freq_mask_param)
                f = min(f, F_)
                if f > 0:
                    f0 = random.randint(0, F_ - f)
                    spec[:, f0:f0 + f] = 0.0
            return spec

        def __getitem__(self, idx):
            fp, label = self.samples[idx]
            spec = np.load(fp).astype(np.float32)
            spec = (spec - self.mean) / self.std
            # (128, 431) -> (431, 128) i.e. (T, F)
            spec = torch.from_numpy(spec).T.contiguous()
            if self.training:
                spec = self._spec_augment(spec)
            if label is None:
                return {"input_values": spec}
            return {
                "input_values": spec,
                "labels": torch.tensor(label, dtype=torch.long),
            }

    train_ds = SpectrogramDataset(train_samples, TRAIN_MEAN, TRAIN_STD, training=True)
    val_ds = SpectrogramDataset(val_samples, TRAIN_MEAN, TRAIN_STD, training=False)
    test_ds = SpectrogramDataset(test_samples, TRAIN_MEAN, TRAIN_STD, training=False)

    # ------------------------------------------------------------------
    # Model loading + position-embedding interpolation
    #
    # AST pretrained on AudioSet: max_length=1024, num_mel_bins=128
    #   freq_patches = (128 - 16) / 10 + 1 = 12
    #   time_patches = (1024 - 16) / 10 + 1 = 101
    #   total positions = 12 * 101 + 2 (CLS + dist) = 1214
    #
    # Our config: max_length=431, num_mel_bins=128
    #   freq_patches = 12
    #   time_patches = (431 - 16) / 10 + 1 = 42
    #   total positions = 12 * 42 + 2 = 506
    # ------------------------------------------------------------------
    id2label = {i: g for i, g in IDX_TO_GENRE.items()}
    label2id = {g: i for i, g in id2label.items()}

    print("\nLoading pretrained AST to extract position embeddings ...")
    pretrained = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593",
    )
    old_pos = (
        pretrained.audio_spectrogram_transformer.embeddings
        .position_embeddings.data.clone()
    )
    del pretrained
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Pretrained position embeddings shape: {tuple(old_pos.shape)}")

    def interpolate_ast_pos(old_pos, old_freq, old_time, new_freq, new_time):
        """Bicubic interpolation of AST position embeddings on (freq, time) grid."""
        n_special = old_pos.shape[1] - old_freq * old_time
        specials = old_pos[:, :n_special, :]
        patches = old_pos[:, n_special:, :]
        embed_dim = patches.shape[-1]
        # (1, F*T, D) -> (1, F, T, D) -> (1, D, F, T)
        patches = patches.reshape(1, old_freq, old_time, embed_dim).permute(0, 3, 1, 2)
        patches = F.interpolate(
            patches, size=(new_freq, new_time), mode="bicubic", align_corners=False
        )
        # (1, D, F, T) -> (1, F, T, D) -> (1, F*T, D)
        patches = patches.permute(0, 2, 3, 1).reshape(1, new_freq * new_time, embed_dim)
        return torch.cat([specials, patches], dim=1)

    new_pos = interpolate_ast_pos(
        old_pos, old_freq=12, old_time=101, new_freq=12, new_time=42
    )
    print(f"Interpolated position embeddings shape: {tuple(new_pos.shape)}")

    print("\nLoading AST with target config (max_length=431) ...")
    model = ASTForAudioClassification.from_pretrained(
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        max_length=431,
        num_mel_bins=128,
    )
    with torch.no_grad():
        model.audio_spectrogram_transformer.embeddings.position_embeddings.copy_(new_pos)
    print("Replaced position embeddings with interpolated pretrained values.")

    # ------------------------------------------------------------------
    # Mixup + collate
    # ------------------------------------------------------------------
    MIXUP_ALPHA = 0.5

    def mixup_batch(input_values, labels, num_classes, alpha=MIXUP_ALPHA):
        lam = np.random.beta(alpha, alpha)
        lam = float(max(lam, 1.0 - lam))
        perm = torch.randperm(input_values.size(0))
        mixed_x = lam * input_values + (1.0 - lam) * input_values[perm]
        y_onehot = F.one_hot(labels, num_classes).float()
        y_perm = y_onehot[perm]
        mixed_y = lam * y_onehot + (1.0 - lam) * y_perm
        return mixed_x, mixed_y

    def collate_fn_train(batch):
        input_values = torch.stack([b["input_values"] for b in batch])
        labels = torch.stack([b["labels"] for b in batch])
        mixed_x, mixed_y = mixup_batch(input_values, labels, NUM_CLASSES)
        return {"input_values": mixed_x, "labels": mixed_y}

    def collate_fn_eval(batch):
        input_values = torch.stack([b["input_values"] for b in batch])
        labels = torch.stack([b["labels"] for b in batch])
        return {"input_values": input_values, "labels": labels}

    # ------------------------------------------------------------------
    # Custom Trainer (soft labels on train, hard labels on eval)
    # ------------------------------------------------------------------
    class MixupTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if labels.dim() == 2:
                log_probs = F.log_softmax(logits, dim=-1)
                loss = -(labels * log_probs).sum(dim=-1).mean()
            else:
                loss = F.cross_entropy(logits, labels)
            return (loss, outputs) if return_outputs else loss

    class MixupTrainerWithEvalCollate(MixupTrainer):
        def get_eval_dataloader(self, eval_dataset=None):
            eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
            return DataLoader(
                eval_dataset,
                batch_size=self.args.per_device_eval_batch_size,
                collate_fn=collate_fn_eval,
                shuffle=False,
                num_workers=0,        # avoid Windows multiprocessing pain
                pin_memory=True,
            )

    # ------------------------------------------------------------------
    # Discriminative LR
    # ------------------------------------------------------------------
    def build_param_groups(model, backbone_lr=1e-5, head_lr=1e-4, weight_decay=1e-2):
        no_decay = ("bias", "LayerNorm.weight", "layernorm.weight")
        head_params, backbone_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            target = head_params if "classifier" in name else backbone_params
            target.append((name, p))

        def split(params, lr):
            decay = [p for n, p in params if not any(nd in n for nd in no_decay)]
            no_dec = [p for n, p in params if any(nd in n for nd in no_decay)]
            return [
                {"params": decay, "lr": lr, "weight_decay": weight_decay},
                {"params": no_dec, "lr": lr, "weight_decay": 0.0},
            ]

        return split(backbone_params, backbone_lr) + split(head_params, head_lr)

    optim_groups = build_param_groups(model, backbone_lr=1e-5, head_lr=1e-4)
    optimizer = torch.optim.AdamW(optim_groups)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy.compute(predictions=preds, references=labels)

    # ------------------------------------------------------------------
    # Training arguments
    # ------------------------------------------------------------------
    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir="./ast-finetuned",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=4,
        num_train_epochs=20,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        push_to_hub=False,
        bf16=use_cuda,                # Blackwell-friendly mixed precision
        fp16=False,
        dataloader_num_workers=0,     # train loader: no workers on Windows
        report_to="none",
    )

    trainer = MixupTrainerWithEvalCollate(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn_train,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()

    # ------------------------------------------------------------------
    # Test inference -> submission.csv
    # ------------------------------------------------------------------
    print("\nRunning inference on test set ...")
    model.eval()
    device = next(model.parameters()).device

    test_loader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda b: {
            "input_values": torch.stack([x["input_values"] for x in b])
        },
    )

    autocast_dtype = torch.bfloat16 if use_cuda else torch.float32
    all_preds = []
    with torch.no_grad():
        for batch in test_loader:
            x = batch["input_values"].to(device)
            if use_cuda:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    logits = model(input_values=x).logits
            else:
                logits = model(input_values=x).logits
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())

    submission = pd.DataFrame(
        {
            "id": [fp.stem for fp, _ in test_samples],
            "genre": [IDX_TO_GENRE[p] for p in all_preds],
        }
    )
    submission.to_csv("submission.csv", index=False)
    print(f"Wrote submission.csv with {len(submission)} rows")
    print(submission.head())
