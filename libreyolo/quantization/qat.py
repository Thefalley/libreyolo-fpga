"""Quantization-Aware Training for LibreYOLO FPGA models.

Uses eager mode QAT on the backbone (QuantStub + FakeQuantize + fuse_modules).
The detection head stays in float because:
    1. FX graph mode can't trace the YOLOX head
    2. sigmoid/exp in the head run on ARM CPU during FPGA deployment anyway

For full-model INT8 QAT, use Vitis AI's vai_q_pytorch or Brevitas.

Recipe (from research consensus):
    - Start from a fully-trained FP32 checkpoint
    - LR = original_lr / 100, cosine annealing
    - ~10% of the original training epochs (e.g. 30 if trained 300)
    - Freeze batch norm after epoch 3
    - Disable aggressive augmentation (mosaic, mixup)
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.ao.quantization import (
    convert,
    get_default_qat_qconfig,
    prepare_qat,
)

from .ptq import QuantizedBackboneWrapper, _fuse_backbone


def qat(
    model: nn.Module,
    data: str,
    *,
    epochs: int = 30,
    batch: int = 32,
    lr: float = 0.0001,
    input_size: int = 416,
    backend: str = "qnnpack",
    freeze_bn_epoch: int = 3,
    output_path: Optional[str] = None,
    device: str = "auto",
    workers: int = 4,
) -> nn.Module:
    """Run Quantization-Aware Training on the backbone of a LibreYOLO FPGA model.

    Args:
        model: The ``LibreYOLOFPGAModel`` with trained FP32 weights.
        data: Path to data.yaml for training.
        epochs: Number of QAT fine-tuning epochs (default 30).
        batch: Batch size.
        lr: Learning rate (default 1e-4).
        input_size: Input resolution (default 416).
        backend: Quantization backend.
        freeze_bn_epoch: Freeze BN statistics after this epoch.
        output_path: If set, save the full quantized model.
        device: Training device.
        workers: Dataloader workers.

    Returns:
        The model with a quantized backbone after QAT.
    """
    prev_engine = torch.backends.quantized.engine
    try:
        torch.backends.quantized.engine = backend

        # Resolve device
        if device == "auto":
            if torch.cuda.is_available():
                dev = torch.device("cuda")
            elif torch.backends.mps.is_available():
                dev = torch.device("mps")
            else:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)

        model.cpu()

        # Wrap and fuse backbone
        wrapped = QuantizedBackboneWrapper(deepcopy(model.backbone))
        _fuse_backbone(wrapped.backbone)

        # Prepare for QAT
        wrapped.qconfig = get_default_qat_qconfig(backend)
        wrapped.train()
        prepared = prepare_qat(wrapped, inplace=False)

        # The head stays float — attach it for end-to-end forward
        head = model.head

        # Move to training device
        prepared.to(dev)
        head.to(dev)

        # Build dataloader
        from ..data import load_data_config
        from ..data.dataset import YOLODataset, create_dataloader
        from ..training.augment import TrainTransform

        data_cfg = load_data_config(data, autodownload=True)
        train_path = data_cfg.get("train", "")

        preproc = TrainTransform(max_labels=50, flip_prob=0.5, hsv_prob=1.0)
        dataset = YOLODataset(
            data_dir=train_path, img_size=input_size, preproc=preproc, cache=False
        )
        train_loader = create_dataloader(
            dataset, batch_size=batch, num_workers=workers, shuffle=True
        )

        # Optimizer
        all_params = list(prepared.parameters()) + list(head.parameters())
        optimizer = torch.optim.SGD(all_params, lr=lr, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr * 0.01
        )

        print(f"QAT: {epochs} epochs, lr={lr}, batch={batch}, freeze_bn@{freeze_bn_epoch}")

        for epoch in range(epochs):
            prepared.train()
            head.train()

            # Freeze BN after specified epoch
            if epoch >= freeze_bn_epoch:
                prepared.apply(torch.nn.intrinsic.qat.freeze_bn_stats)

            epoch_loss = 0.0
            n_batches = 0

            for imgs, targets, _, _ in train_loader:
                imgs = imgs.to(dev).float()
                targets = targets.to(dev)

                # Forward: quantized backbone → float head
                fpn_outs = prepared(imgs)
                outputs = head(fpn_outs, labels=targets, imgs=imgs)

                if isinstance(outputs, dict):
                    loss = outputs.get("total_loss", sum(outputs.values()))
                else:
                    loss = outputs

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"  Epoch {epoch+1}/{epochs}  loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.6f}")

        # Convert to true INT8
        prepared.eval()
        prepared.cpu()
        head.cpu()
        quantized_backbone = convert(prepared, inplace=False)

        # Reassemble model
        model.backbone = quantized_backbone
        model.head = head
        model.cpu()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model, output_path)
            print(f"Saved QAT model to {output_path}")

        return model

    finally:
        torch.backends.quantized.engine = prev_engine
