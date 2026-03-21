#!/usr/bin/env python3
"""Train LibreYOLO FPGA Nano from scratch.

Usage:
    python scripts/train_fpga.py --data coco.yaml --epochs 300
    python scripts/train_fpga.py --data coco.yaml --epochs 300 --batch 64 --device 0
    python scripts/train_fpga.py --data coco128.yaml --epochs 10  # quick test
"""

import argparse

from libreyolo.models.libre_yolo_fpga import LibreYOLOFPGA


def main():
    parser = argparse.ArgumentParser(description="Train LibreYOLO FPGA Nano")
    parser.add_argument("--data", type=str, required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="SGD")
    parser.add_argument("--device", type=str, default="", help="cuda device (0, 0,1, cpu)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=str, default="runs/train-fpga")
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    args = parser.parse_args()

    model = LibreYOLOFPGA(size="n", nb_classes=80, device="cpu")

    if args.resume:
        model = LibreYOLOFPGA(model_path=args.resume, size="n", device="cpu")

    print(f"LibreYOLO FPGA Nano — {sum(p.numel() for p in model.model.parameters()):,} params")
    print(f"Activations: ReLU (backbone) + LeakyReLU (head)")
    print(f"Training: {args.data}, {args.epochs} epochs, batch={args.batch}, imgsz={args.imgsz}")

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        optimizer=args.optimizer,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=args.project,
        name=args.name,
        resume=bool(args.resume),
        amp=not args.no_amp,
        patience=args.patience,
    )

    print(f"\nTraining complete!")
    print(f"Best mAP50: {results.get('best_mAP50', 'N/A')}")
    print(f"Best mAP50-95: {results.get('best_mAP50_95', 'N/A')}")
    print(f"Best checkpoint: {results.get('best_checkpoint', 'N/A')}")


if __name__ == "__main__":
    main()
