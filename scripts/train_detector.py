"""Train RobustChunkRoBERTa with AMP, full resume, balanced val selection, and smoke test."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from fakenews.attacks.dilution import apply_dilution_attack
from fakenews.data.datasets import read_jsonl
from fakenews.models.chunk_encoder import ChunkAggregator, split_into_overlapping_chunks
from fakenews.models.grl import GradientReversalLayer, grl_lambda_schedule
from fakenews.models.losses import combined_robust_loss


class TinyEncoder(nn.Module):
    """Offline embedding encoder for fast CPU smoke tests without HF downloads."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.hidden_size = hidden_size

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        x = self.embed(input_ids)
        mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled: Tensor = (x * mask).sum(dim=1) / denom
        return pooled


class HFEncoder(nn.Module):
    """Thin wrapper returning the [CLS] hidden state from a Hugging Face encoder."""

    def __init__(self, model_name: str, backbone: nn.Module | None = None) -> None:
        super().__init__()
        if backbone is not None:
            self.backbone = backbone
        else:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(model_name)
        config: Any = getattr(self.backbone, "config", None)
        self.hidden_size = int(config.hidden_size) if config is not None else 0

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden: Tensor = out.last_hidden_state[:, 0, :]
        return cls_hidden


class RobustChunkDetector(nn.Module):
    """Shared chunk encoder + mask-safe pooling + veracity, attr, and GRL style heads."""

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        *,
        pooling: str = "gated",
        num_styles: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.aggregator = ChunkAggregator(hidden_size=hidden_size, pooling=pooling)
        self.dropout = nn.Dropout(0.1)
        self.veracity_head = nn.Linear(hidden_size, 2)
        self.attr_head = nn.Linear(hidden_size, 4)
        # GRL sits strictly between the shared pooled representation and the style adversary head.
        self.grl = GradientReversalLayer(lambda_=0.0)
        self.style_head = nn.Linear(hidden_size, num_styles)

    def encode_pooled(
        self, chunks: Tensor, token_mask: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        bsz, n_chunks, seq_len = chunks.shape
        flat_ids = chunks.reshape(bsz * n_chunks, seq_len)
        flat_mask = token_mask.reshape(bsz * n_chunks, seq_len)
        flat_valid = valid_mask.reshape(bsz * n_chunks)
        if bool(flat_valid.all().item()):
            flat_emb = self.encoder(flat_ids, flat_mask)
        elif bool(flat_valid.any().item()):
            active_emb = self.encoder(flat_ids[flat_valid], flat_mask[flat_valid])
            flat_emb = active_emb.new_zeros((bsz * n_chunks, active_emb.shape[-1]))
            flat_emb[flat_valid] = active_emb
        else:
            flat_emb = self.encoder(flat_ids, flat_mask)
        chunk_emb = flat_emb.reshape(bsz, n_chunks, -1)
        pooled, weights = self.aggregator(chunk_emb, valid_mask)
        return pooled, weights

    def forward(
        self, chunks: Tensor, token_mask: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pooled, weights = self.encode_pooled(chunks, token_mask, valid_mask)
        feat = self.dropout(pooled)
        veracity_logits: Tensor = self.veracity_head(feat)
        attr_logits: Tensor = self.attr_head(feat)
        style_logits: Tensor = self.style_head(self.grl(feat))
        return veracity_logits, attr_logits, style_logits, weights


def _simple_hash_tokenize(text: str, vocab_size: int = 256) -> list[int]:
    return [(sum(ord(ch) for ch in tok) % (vocab_size - 1)) + 1 for tok in text.split()] or [1]


class ArticlePairDataset(Dataset[dict[str, Any]]):
    """JSONL-backed dataset emitting original + optional paired reframing chunk tensors."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenize_fn: Any,
        *,
        chunk_size: int = 384,
        stride: int = 256,
        max_chunks: int = 3,
        pad_id: int = 1,
        a5_pad_ratio: float = 0.0,
        load_views: bool = True,
        seed: int = 42,
    ) -> None:
        self.rows = rows
        self.tokenize_fn = tokenize_fn
        self.chunk_size = chunk_size
        self.stride = stride
        self.max_chunks = max_chunks
        self.pad_id = pad_id
        self.load_views = load_views

        # Apply A5 neutral padding 50/50 balanced across Real (0) and Fake (1) rows.
        rng = np.random.default_rng(seed)
        self.pad_indices: set[int] = set()
        if a5_pad_ratio > 0.0:
            for lbl in (0, 1):
                idxs = [i for i, r in enumerate(rows) if int(r["label"]) == lbl]
                n_pad = int(round(len(idxs) * a5_pad_ratio))
                if n_pad > 0:
                    chosen = rng.choice(idxs, size=min(n_pad, len(idxs)), replace=False)
                    self.pad_indices.update(int(c) for c in chosen)

        # Pre-tokenize once so later epochs do not repeat Python tokenization on CPU.
        self._orig_ids: list[list[int]] = []
        self._main_ids: list[list[int] | None] = []
        self._tab_ids: list[list[int] | None] = []
        for idx, row in enumerate(rows):
            text = str(row["text"])
            if idx in self.pad_indices:
                text = apply_dilution_attack(text, min_filler_words=260)
            self._orig_ids.append(list(tokenize_fn(text)))
            if load_views:
                main_txt = str(row.get("mainstream_rewrite", "") or "")
                tab_txt = str(row.get("tabloid_rewrite", "") or "")
                if main_txt and tab_txt:
                    self._main_ids.append(list(tokenize_fn(main_txt)))
                    self._tab_ids.append(list(tokenize_fn(tab_txt)))
                else:
                    self._main_ids.append(None)
                    self._tab_ids.append(None)

    def __len__(self) -> int:
        return len(self.rows)

    def _chunk_ids(self, ids: list[int]) -> tuple[Tensor, Tensor, Tensor]:
        return split_into_overlapping_chunks(
            ids,
            chunk_size=self.chunk_size,
            stride=self.stride,
            max_chunks=self.max_chunks,
            pad_id=self.pad_id,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        oc, om, ov = self._chunk_ids(self._orig_ids[idx])
        item: dict[str, Any] = {
            "orig_chunks": oc,
            "orig_mask": om,
            "orig_valid": ov,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "attr_target": torch.tensor(row.get("orig_fg", [0, 0, 0, 0]), dtype=torch.float32),
            "source": str(row.get("source") or "default"),
        }
        if self.load_views:
            m_ids = self._main_ids[idx]
            t_ids = self._tab_ids[idx]
            if m_ids is not None and t_ids is not None:
                mc, mm, mv = self._chunk_ids(m_ids)
                tc, tm, tv = self._chunk_ids(t_ids)
                item["main_chunks"], item["main_mask"], item["main_valid"] = mc, mm, mv
                item["tab_chunks"], item["tab_mask"], item["tab_valid"] = tc, tm, tv
        return item


def _binary_metrics(ys: list[int], preds: list[int]) -> dict[str, float]:
    real_total = sum(1 for y in ys if y == 0)
    fp = sum(1 for y, p in zip(ys, preds, strict=True) if y == 0 and p == 1)
    return {
        "macro_f1": float(f1_score(ys, preds, average="macro")),
        "clean_fpr": (fp / real_total) if real_total else 0.0,
    }


def evaluate_epoch(
    model: RobustChunkDetector, loader: DataLoader[dict[str, Any]], device: torch.device
) -> dict[str, Any]:
    """Evaluate clean val overall, per dataset, and by unweighted dataset macro-F1 mean."""
    model.eval()
    ys: list[int] = []
    preds: list[int] = []
    sources: list[str] = []
    with torch.no_grad():
        for batch in loader:
            logits, _, _, _ = model(
                batch["orig_chunks"].to(device),
                batch["orig_mask"].to(device),
                batch["orig_valid"].to(device),
            )
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            ys.extend(batch["label"].cpu().tolist())
            sources.extend(str(s) for s in batch["source"])

    by_source: dict[str, tuple[list[int], list[int]]] = {}
    for s, y, p in zip(sources, ys, preds, strict=True):
        s_ys, s_ps = by_source.setdefault(s, ([], []))
        s_ys.append(y)
        s_ps.append(p)

    per_dataset = {s: _binary_metrics(s_ys, s_ps) for s, (s_ys, s_ps) in sorted(by_source.items())}
    overall = _binary_metrics(ys, preds)
    selection_f1 = float(np.mean([m["macro_f1"] for m in per_dataset.values()]))
    return {
        "macro_f1": selection_f1,
        "pooled_macro_f1": overall["macro_f1"],
        "clean_fpr": overall["clean_fpr"],
        "per_dataset": per_dataset,
    }


def _amp_step_and_schedule(
    scaler: Any,
    optimizer: Any,
    scheduler: Any,
    loss: Any,
    *,
    amp_enabled: bool,
) -> bool:
    """Backprop via GradScaler and advance LR scheduler only when optimizer actually stepped."""
    prev_scale = float(scaler.get_scale()) if amp_enabled else 1.0
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if not amp_enabled or float(scaler.get_scale()) >= prev_scale:
        scheduler.step()
        return True
    return False


def _cosine_warmup_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(denom))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def save_checkpoint(
    path: Path,
    model: RobustChunkDetector,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_f1: float,
    best_val_fpr: float,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "best_val_f1": best_val_f1,
            "best_val_fpr": best_val_fpr,
            "meta": meta,
        },
        path,
    )


def train_one_run(
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    encoder: nn.Module,
    hidden_size: int,
    tokenize_fn: Any,
    output_dir: Path,
    pooling: str = "gated",
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    chunk_size: int = 384,
    stride: int = 256,
    max_chunks: int = 3,
    pad_id: int = 1,
    worst_weight: float = 1.0,
    jsd_weight: float = 0.5,
    attr_weight: float = 0.0,
    style_weight: float = 0.1,
    a5_pad_ratio: float = 0.0,
    use_amp: bool = False,
    resume: bool = False,
    seed: int = 42,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run training with full resume, AMP toggle, balanced val selection, and best.pt export."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")

    needs_views = worst_weight > 0.0 or jsd_weight > 0.0 or style_weight > 0.0
    train_ds = ArticlePairDataset(
        train_rows,
        tokenize_fn,
        chunk_size=chunk_size,
        stride=stride,
        max_chunks=max_chunks,
        pad_id=pad_id,
        a5_pad_ratio=a5_pad_ratio,
        load_views=needs_views,
        seed=seed,
    )
    # Clean validation split is never A5-padded and only uses original views.
    val_ds = ArticlePairDataset(
        val_rows,
        tokenize_fn,
        chunk_size=chunk_size,
        stride=stride,
        max_chunks=max_chunks,
        pad_id=pad_id,
        a5_pad_ratio=0.0,
        load_views=False,
    )
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )

    model = RobustChunkDetector(encoder, hidden_size, pooling=pooling).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * max(1, len(train_loader)))
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_warmup_factor(s, total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    best_val_f1 = -math.inf
    best_val_fpr = 1.0
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    meta_base: dict[str, Any] = {
        "pooling": pooling,
        "hidden_size": hidden_size,
        "pad_id": pad_id,
        "seed": seed,
        "chunk_size": chunk_size,
        "stride": stride,
        "max_chunks": max_chunks,
        "worst_weight": worst_weight,
        "jsd_weight": jsd_weight,
        "attr_weight": attr_weight,
        "style_weight": style_weight,
        "a5_pad_ratio": a5_pad_ratio,
        **(meta_extra or {}),
    }

    if resume and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_val_fpr = float(ckpt["best_val_fpr"])

    global_step = start_epoch * len(train_loader)
    history: list[dict[str, Any]] = []

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = max(1, len(train_loader))
        log_every = max(1, n_batches // 4)
        for step_idx, batch in enumerate(train_loader):
            progress = min(1.0, global_step / total_steps)
            model.grl.lambda_ = grl_lambda_schedule(progress) if style_weight > 0.0 else 0.0
            optimizer.zero_grad(set_to_none=True)

            labels = batch["label"].to(device)
            attr_targets = batch["attr_target"].to(device)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                orig_logits, attr_logits, orig_style, _ = model(
                    batch["orig_chunks"].to(device),
                    batch["orig_mask"].to(device),
                    batch["orig_valid"].to(device),
                )
                view_logits: Tensor | None = None
                style_logits: Tensor | None = None
                style_targets: Tensor | None = None
                if needs_views and "main_chunks" in batch and "tab_chunks" in batch:
                    m_logits, _, m_style, _ = model(
                        batch["main_chunks"].to(device),
                        batch["main_mask"].to(device),
                        batch["main_valid"].to(device),
                    )
                    t_logits, _, t_style, _ = model(
                        batch["tab_chunks"].to(device),
                        batch["tab_mask"].to(device),
                        batch["tab_valid"].to(device),
                    )
                    view_logits = torch.stack([m_logits, t_logits], dim=1)
                    if style_weight > 0.0:
                        style_logits = torch.cat([orig_style, m_style, t_style], dim=0)
                        bsz = labels.shape[0]
                        style_targets = torch.cat(
                            [
                                torch.zeros(bsz, dtype=torch.long, device=device),
                                torch.ones(bsz, dtype=torch.long, device=device),
                                torch.full((bsz,), 2, dtype=torch.long, device=device),
                            ],
                            dim=0,
                        )

                loss = combined_robust_loss(
                    orig_logits=orig_logits,
                    view_logits=view_logits,
                    labels=labels,
                    worst_weight=worst_weight,
                    jsd_weight=jsd_weight,
                    attr_logits=attr_logits,
                    attr_targets=attr_targets,
                    attr_weight=attr_weight,
                    fake_only_mask=True,
                    style_logits=style_logits,
                    style_targets=style_targets,
                    style_weight=style_weight,
                )

            _amp_step_and_schedule(scaler, optimizer, scheduler, loss, amp_enabled=amp_enabled)
            loss_val = float(loss.detach().cpu().item())
            running_loss += loss_val
            global_step += 1
            if (step_idx + 1) % log_every == 0 and (step_idx + 1) < len(train_loader):
                elapsed = time.perf_counter() - t0
                avg_loss = running_loss / (step_idx + 1)
                print(
                    f"  epoch={epoch + 1}/{epochs} step={step_idx + 1}/{len(train_loader)} "
                    f"loss={avg_loss:.4f} elapsed={elapsed:.1f}s",
                    flush=True,
                )

        val_metrics = evaluate_epoch(model, val_loader, device)
        elapsed = time.perf_counter() - t0
        row_metrics: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": running_loss / n_batches,
            "elapsed_s": round(elapsed, 1),
            **val_metrics,
        }
        history.append(row_metrics)
        print(
            f"epoch={epoch + 1}/{epochs} train_loss={row_metrics['train_loss']:.4f} "
            f"val_f1={float(val_metrics['macro_f1']):.4f} "
            f"clean_fpr={float(val_metrics['clean_fpr']):.4f} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if float(val_metrics["macro_f1"]) >= best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_val_fpr = float(val_metrics["clean_fpr"])
            best_meta = {
                **meta_base,
                "best_val_f1": best_val_f1,
                "best_val_pooled_f1": float(val_metrics["pooled_macro_f1"]),
                "best_val_clean_fpr": best_val_fpr,
                "per_dataset_val": val_metrics["per_dataset"],
            }
            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_f1,
                best_val_fpr,
                best_meta,
            )
            (output_dir / "best_meta.json").write_text(
                json.dumps(best_meta, indent=2), encoding="utf-8"
            )
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_val_f1,
            best_val_fpr,
            meta_base,
        )

    return {
        "best_val_f1": best_val_f1,
        "best_val_clean_fpr": best_val_fpr,
        "history": history,
        "best_checkpoint": str(best_path),
    }


def _load_splits(
    processed_dir: Path, datasets: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for ds in datasets:
        train_rows.extend(read_jsonl(processed_dir / ds / "train.jsonl"))
        val_rows.extend(read_jsonl(processed_dir / ds / "val.jsonl"))
    return train_rows, val_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RobustChunkRoBERTa detector.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--datasets", default="lun", help="Comma-separated datasets (e.g. lun,politifact)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/run"))
    parser.add_argument("--backbone", default="roberta-base")
    parser.add_argument("--pooling", choices=("soft", "gated", "max"), default="gated")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--worst-weight", type=float, default=1.0)
    parser.add_argument("--jsd-weight", type=float, default=0.5)
    parser.add_argument("--attr-weight", type=float, default=0.0)
    parser.add_argument("--style-weight", type=float, default=0.1)
    parser.add_argument("--a5-pad-ratio", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke_test:
        synth_train = [
            {
                "text": "Officials issued a routine budget update on Tuesday morning."
                if i % 2 == 0
                else "SHOCKING secret bill signed overnight with zero witnesses!",
                "mainstream_rewrite": "Officials published a brief update regarding the budget.",
                "tabloid_rewrite": "SHOCKING insiders stun voters over dramatic Tuesday update!",
                "label": i % 2,
                "source": "lun" if i < 6 else "politifact",
                "orig_fg": [0, 0, 0, 0] if i % 2 == 0 else [1, 1, 0, 1],
            }
            for i in range(8)
        ]
        res = train_one_run(
            train_rows=synth_train,
            val_rows=synth_train[:4] + synth_train[6:],
            encoder=TinyEncoder(vocab_size=256, hidden_size=32),
            hidden_size=32,
            tokenize_fn=_simple_hash_tokenize,
            output_dir=args.output_dir,
            pooling=args.pooling,
            epochs=1,
            batch_size=4,
            chunk_size=16,
            stride=12,
            max_chunks=3,
            pad_id=0,
            worst_weight=args.worst_weight,
            jsd_weight=args.jsd_weight,
            attr_weight=args.attr_weight,
            style_weight=args.style_weight,
            a5_pad_ratio=args.a5_pad_ratio,
            use_amp=args.amp,
            resume=args.resume,
            seed=args.seed,
            meta_extra={"backbone": "tiny_smoke"},
        )
        print(json.dumps(res, indent=2))
        return

    from transformers import AutoTokenizer

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    train_rows, val_rows = _load_splits(args.processed_dir, datasets)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    encoder = HFEncoder(args.backbone)
    res = train_one_run(
        train_rows=train_rows,
        val_rows=val_rows,
        encoder=encoder,
        hidden_size=encoder.hidden_size,
        tokenize_fn=lambda txt: tokenizer.encode(txt, add_special_tokens=True, truncation=False),
        output_dir=args.output_dir,
        pooling=args.pooling,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pad_id=int(tokenizer.pad_token_id or 1),
        worst_weight=args.worst_weight,
        jsd_weight=args.jsd_weight,
        attr_weight=args.attr_weight,
        style_weight=args.style_weight,
        a5_pad_ratio=args.a5_pad_ratio,
        use_amp=args.amp,
        resume=args.resume,
        seed=args.seed,
        meta_extra={"backbone": args.backbone, "datasets": datasets},
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
