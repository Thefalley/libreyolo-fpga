"""Post-Training Quantization for LibreYOLO FPGA models.

Applies FX graph mode static quantization with real-image calibration.
The model must use FPGA-friendly activations (ReLU / LeakyReLU) — SiLU
will produce near-zero accuracy under INT8 PTQ.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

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
    img_dir = Path(val_path)

    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    img_files: list[Path] = []
    for ext in extensions:
        img_files.extend(img_dir.glob(ext))
    img_files = sorted(img_files)[:num_images]

    if not img_files:
        raise FileNotFoundError(
            f"No calibration images found in {img_dir}. "
            f"Check that {data_yaml} points to a valid dataset."
        )

    from PIL import Image

    tensors = []
    for f in img_files:
        img = np.array(Image.open(f).convert("RGB"))
        arr, _ = preprocess_numpy(img, input_size)
        tensors.append(torch.from_numpy(arr).unsqueeze(0).float())

    return tensors


def ptq(
    model: nn.Module,
    calibration_data: str,
    *,
    num_calibration: int = 500,
    input_size: int = 416,
    backend: str = "qnnpack",
    output_path: Optional[str] = None,
) -> nn.Module:
    """Apply post-training quantization to a LibreYOLO FPGA model.

    Args:
        model: The nn.Module (e.g. ``LibreYOLOFPGAModel``) to quantize.
            Must already be eval mode with trained weights loaded.
        calibration_data: Path to a data.yaml file for calibration images.
        num_calibration: Number of images to use for calibration.
        input_size: Input resolution (default 416 for Nano).
        backend: Quantization backend ("qnnpack" for ARM/macOS, "x86" for Intel).
        output_path: If set, save the quantized state dict to this path.

    Returns:
        The quantized nn.Module (FX GraphModule).
    """
    prev_engine = torch.backends.quantized.engine
    torch.backends.quantized.engine = backend

    model.eval()
    model.cpu()

    # FX graph mode quantization
    from torch.ao.quantization import get_default_qconfig, QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    qconfig = get_default_qconfig(backend)
    qconfig_mapping = QConfigMapping().set_global(qconfig)

    example_input = (torch.randn(1, 3, input_size, input_size),)
    prepared = prepare_fx(model, qconfig_mapping, example_input)

    # Calibrate on real images
    cal_tensors = _collect_calibration_images(
        calibration_data, num_calibration, input_size
    )
    with torch.no_grad():
        for t in cal_tensors:
            prepared(t)

    quantized = convert_fx(prepared)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(quantized.state_dict(), output_path)

    torch.backends.quantized.engine = prev_engine
    return quantized
