#!/usr/bin/env python3
"""Quantize a trained LibreYOLO FPGA model (PTQ, then optional QAT).

Quantizes the backbone+neck to INT8 while keeping the detection head in
float (sigmoid/exp run on ARM CPU during FPGA deployment).

Usage:
    # PTQ only
    python scripts/quantize_fpga.py --weights runs/train-fpga/exp/best.pt --data coco.yaml

    # PTQ + QAT
    python scripts/quantize_fpga.py --weights runs/train-fpga/exp/best.pt --data coco.yaml --qat

    # PTQ + validate
    python scripts/quantize_fpga.py --weights best.pt --data coco.yaml --val
"""

import argparse
from pathlib import Path

import torch


def _make_output_path(weights_path: str, suffix: str) -> str:
    """Generate output path by inserting suffix before extension."""
    p = Path(weights_path)
    return str(p.with_stem(p.stem + suffix))


def main():
    parser = argparse.ArgumentParser(description="Quantize LibreYOLO FPGA")
    parser.add_argument("--weights", type=str, required=True, help="Trained .pt checkpoint")
    parser.add_argument("--data", type=str, required=True, help="data.yaml for calibration/QAT")
    parser.add_argument("--num-calibration", type=int, default=500, help="PTQ calibration images")
    parser.add_argument("--backend", type=str, default="qnnpack", choices=["qnnpack", "x86"])
    parser.add_argument("--qat", action="store_true", help="Run QAT after PTQ")
    parser.add_argument("--qat-epochs", type=int, default=30)
    parser.add_argument("--qat-lr", type=float, default=0.0001)
    parser.add_argument("--qat-batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val", action="store_true", help="Validate after quantization")
    parser.add_argument("--output", type=str, default="", help="Output path (auto-generated if empty)")
    args = parser.parse_args()

    from libreyolo.models.libre_yolo_fpga import LibreYOLOFPGA

    # Load trained model
    print(f"Loading {args.weights}...")
    model = LibreYOLOFPGA(model_path=args.weights, size="n", device="cpu")
    model.model.eval()

    fp32_params = sum(p.numel() for p in model.model.parameters())
    print(f"FP32 model: {fp32_params:,} params")

    # Float baseline validation
    if args.val:
        print("\n=== Float baseline ===")
        f = model.val(data=args.data, batch=16, device="cpu")
        print(f"Float mAP50={f['metrics/mAP50']:.4f}  mAP50-95={f['metrics/mAP50-95']:.4f}")

    # PTQ
    ptq_output = args.output or _make_output_path(args.weights, "_int8")
    print(f"\n=== PTQ ({args.num_calibration} calibration images) ===")
    from libreyolo.quantization import ptq

    ptq(
        model.model,
        calibration_data=args.data,
        num_calibration=args.num_calibration,
        backend=args.backend,
        output_path=ptq_output,
    )
    print(f"Saved PTQ model: {ptq_output}")

    # Validate PTQ
    if args.val:
        # Reload the saved quantized model
        ptq_model = torch.load(ptq_output, map_location="cpu", weights_only=False)
        model.model = ptq_model
        model.device = torch.device("cpu")
        print("\n=== PTQ validation ===")
        q = model.val(data=args.data, batch=16, device="cpu")
        print(f"PTQ  mAP50={q['metrics/mAP50']:.4f}  mAP50-95={q['metrics/mAP50-95']:.4f}")

    # QAT (optional)
    if args.qat:
        print(f"\n=== QAT ({args.qat_epochs} epochs) ===")
        # Reload fresh FP32 model for QAT (don't QAT on top of PTQ)
        model_qat = LibreYOLOFPGA(model_path=args.weights, size="n", device="cpu")

        from libreyolo.quantization import qat

        qat_output = _make_output_path(args.weights, "_qat_int8")
        qat(
            model_qat.model,
            data=args.data,
            epochs=args.qat_epochs,
            batch=args.qat_batch,
            lr=args.qat_lr,
            backend=args.backend,
            output_path=qat_output,
            device=args.device,
        )
        print(f"Saved QAT model: {qat_output}")

        if args.val:
            qat_model = torch.load(qat_output, map_location="cpu", weights_only=False)
            model_qat.model = qat_model
            model_qat.device = torch.device("cpu")
            print("\n=== QAT validation ===")
            q2 = model_qat.val(data=args.data, batch=16, device="cpu")
            print(f"QAT  mAP50={q2['metrics/mAP50']:.4f}  mAP50-95={q2['metrics/mAP50-95']:.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
