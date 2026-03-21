"""Quantization-Aware Training for LibreYOLO FPGA models.

Fine-tunes a pretrained LibreYOLO FPGA model with fake-quantize nodes
inserted so that the weights learn to be INT8-friendly. Typically
recovers most of the accuracy lost during PTQ.

Recipe (from research consensus):
    - Start from a fully-trained FP32 checkpoint
    - LR = original_lr / 100, cosine annealing
    - ~10% of the original training epochs (e.g. 30 if trained 300)
    - Freeze batch norm after epoch 3
    - Disable aggressive augmentation (mosaic, mixup)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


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
    """Run Quantization-Aware Training on a LibreYOLO FPGA model.

    Args:
        model: The nn.Module with trained FP32 weights loaded.
        data: Path to data.yaml for training.
        epochs: Number of QAT fine-tuning epochs (default 30).
        batch: Batch size.
        lr: Learning rate (default 1e-4, ~1/100 of original).
        input_size: Input resolution (default 416 for Nano).
        backend: Quantization backend ("qnnpack" or "x86").
        freeze_bn_epoch: Freeze BN statistics after this epoch (default 3).
        output_path: If set, save the final quantized state dict.
        device: Training device.
        workers: Dataloader workers.

    Returns:
        The quantized nn.Module after QAT (converted to true INT8).
    """
    prev_engine = torch.backends.quantized.engine
    torch.backends.quantized.engine = backend

    model.train()
    model.cpu()

    # Insert fake-quantize observers
    from torch.ao.quantization import get_default_qat_qconfig, QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

    qconfig = get_default_qat_qconfig(backend)
    qconfig_mapping = QConfigMapping().set_global(qconfig)

    example_input = (torch.randn(1, 3, input_size, input_size),)
    prepared = prepare_qat_fx(model, qconfig_mapping, example_input)

    # Move to training device
    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)
    prepared.to(dev)

    # Build dataloader (reuse LibreYOLO data pipeline)
    from ..data import load_data_config
    from ..data.dataset import YOLODataset, create_dataloader
    from ..training.augment import TrainTransform

    data_cfg = load_data_config(data, autodownload=True)
    train_path = data_cfg.get("train", "")
    nc = data_cfg.get("nc", 80)

    preproc = TrainTransform(
        max_labels=50,
        flip_prob=0.5,
        hsv_prob=1.0,
    )

    dataset = YOLODataset(
        data_dir=train_path,
        img_size=input_size,
        preproc=preproc,
        cache=False,
    )
    train_loader = create_dataloader(
        dataset,
        batch_size=batch,
        num_workers=workers,
        shuffle=True,
    )

    # Optimizer — SGD with cosine annealing, low LR
    optimizer = torch.optim.SGD(
        prepared.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    # QAT training loop
    print(f"QAT: {epochs} epochs, lr={lr}, batch={batch}, freeze_bn@{freeze_bn_epoch}")
    for epoch in range(epochs):
        prepared.train()

        # Freeze BN after specified epoch
        if epoch >= freeze_bn_epoch:
            prepared.apply(torch.ao.quantization.disable_observer)
            for m in prepared.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        epoch_loss = 0.0
        n_batches = 0
        for imgs, targets, _, _ in train_loader:
            imgs = imgs.to(dev).float() / 255.0
            targets = targets.to(dev)

            outputs = prepared(imgs, targets=targets)

            if isinstance(outputs, dict):
                loss = outputs.get("total_loss", sum(outputs.values()))
            elif isinstance(outputs, torch.Tensor):
                loss = outputs.mean()
            else:
                loss = sum(o.mean() for o in outputs if isinstance(o, torch.Tensor))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        current_lr = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1}/{epochs}  loss={avg_loss:.4f}  lr={current_lr:.6f}")

    # Convert to true INT8
    prepared.eval()
    prepared.cpu()
    quantized = convert_fx(prepared)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(quantized.state_dict(), output_path)
        print(f"Saved quantized model to {output_path}")

    torch.backends.quantized.engine = prev_engine
    return quantized
