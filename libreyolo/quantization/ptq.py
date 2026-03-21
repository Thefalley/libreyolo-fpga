"""Post-Training Quantization for LibreYOLO FPGA models.

Uses eager mode quantization (QuantStub/DeQuantStub + fuse_modules + calibration).
FX graph mode does NOT work on the YOLOX head (for loops, dict returns, dynamic
control flow), so we quantize the backbone+neck and keep the head in float.

For full-model INT8, use Vitis AI's vai_q_pytorch or export to ONNX and quantize
with ONNX Runtime.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import (
    DeQuantStub,
    QuantStub,
    convert,
    fuse_modules,
    get_default_qconfig,
    prepare,
)

from ..models.yolox.utils import preprocess_numpy


def _collect_calibration_images(
    data_yaml: str,
    num_images: int,
    input_size: int,
) -> list[torch.Tensor]:
    """Load and preprocess calibration images from a data.yaml dataset."""
    from ..data import load_data_config

    data_cfg = load_data_config(data_yaml, autodownload=True)
    val_path = data_cfg.get("val", "")
    if not val_path:
        raise FileNotFoundError(f"No 'val' path found in {data_yaml}")

    img_dir = Path(val_path)
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    img_files: list[Path] = []
    for ext in extensions:
        img_files.extend(img_dir.glob(ext))
    img_files = sorted(img_files)[:num_images]

    if not img_files:
        raise FileNotFoundError(f"No images found in {img_dir}")

    from PIL import Image

    tensors = []
    for f in img_files:
        img = np.array(Image.open(f).convert("RGB"))
        arr, _ = preprocess_numpy(img, input_size)
        tensors.append(torch.from_numpy(arr).unsqueeze(0).float())

    return tensors


def _fuse_backbone(backbone: nn.Module) -> nn.Module:
    """Fuse Conv+BN+ReLU patterns in the FPGA backbone."""
    for name, module in backbone.named_modules():
        # BaseConv has: self.conv (Conv2d), self.bn (BN), self.act (ReLU/LeakyReLU)
        if hasattr(module, "conv") and hasattr(module, "bn") and hasattr(module, "act"):
            if isinstance(module.act, nn.ReLU):
                fuse_modules(module, ["conv", "bn", "act"], inplace=True)
            else:
                # LeakyReLU / other — fuse conv+bn only
                fuse_modules(module, ["conv", "bn"], inplace=True)
    return backbone


class QuantizedBackboneWrapper(nn.Module):
    """Wraps the FPGA backbone with QuantStub/DeQuantStub for eager mode PTQ."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.quant = QuantStub()
        self.backbone = backbone
        self.dequant0 = DeQuantStub()
        self.dequant1 = DeQuantStub()
        self.dequant2 = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        out0, out1, out2 = self.backbone(x)
        return self.dequant0(out0), self.dequant1(out1), self.dequant2(out2)


def ptq(
    model: nn.Module,
    calibration_data: str,
    *,
    num_calibration: int = 500,
    input_size: int = 416,
    backend: str = "qnnpack",
    output_path: Optional[str] = None,
) -> nn.Module:
    """Apply post-training quantization to the backbone of a LibreYOLO FPGA model.

    The detection head stays in float (sigmoid/exp are not DPU ops anyway —
    they run on the ARM CPU during FPGA deployment).

    Args:
        model: The ``LibreYOLOFPGAModel`` with trained weights loaded.
        calibration_data: Path to a data.yaml file for calibration images.
        num_calibration: Number of images for calibration (default 500).
        input_size: Input resolution (default 416).
        backend: Quantization backend ("qnnpack" for ARM, "x86" for Intel).
        output_path: If set, save the full model (not just state_dict).

    Returns:
        The model with a quantized backbone (head remains float).
    """
    prev_engine = torch.backends.quantized.engine
    try:
        torch.backends.quantized.engine = backend

        model.eval()
        model.cpu()

        # Wrap backbone with quant/dequant stubs
        wrapped = QuantizedBackboneWrapper(deepcopy(model.backbone))
        _fuse_backbone(wrapped.backbone)

        wrapped.qconfig = get_default_qconfig(backend)
        prepared = prepare(wrapped, inplace=False)

        # Calibrate on real images
        cal_tensors = _collect_calibration_images(
            calibration_data, num_calibration, input_size
        )
        print(f"Calibrating on {len(cal_tensors)} images...")
        with torch.no_grad():
            for t in cal_tensors:
                prepared(t)

        quantized_backbone = convert(prepared, inplace=False)

        # Replace backbone in model
        model.backbone = quantized_backbone

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model, output_path)
            print(f"Saved quantized model to {output_path}")

        return model

    finally:
        torch.backends.quantized.engine = prev_engine
