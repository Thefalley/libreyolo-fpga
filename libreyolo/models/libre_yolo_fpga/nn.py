"""Libre YOLO FPGA — YOLOX topology with FPGA-friendly activations (ReLU + LeakyReLU)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..yolox.nn import YOLOPAFPN, YOLOXHead

# Activations: SiLU replaced — PAFPN uses ReLU, detection head uses LeakyReLU (FPGA-friendly).
ACT_BACKBONE = "relu"
ACT_HEAD = "lrelu"

_FPGA_STATE_KEY = "_libre_yolo_fpga_v1"


class LibreYOLOFPGAModel(nn.Module):
    """
    YOLOX with ReLU in the PAFPN backbone and LeakyReLU in the YOLOX head.
    Same tensor layout / state-dict layout as YOLOX except for activation
    modules; includes a buffer key for family detection.

    All ops are FPGA/DPU-friendly: Conv+BN+ReLU, depthwise conv, MaxPool,
    Upsample(nearest), cat, element-wise add.
    """

    CONFIGS = {
        "n": {"depth": 0.33, "width": 0.25, "depthwise": True},
    }

    def __init__(self, config: str = "n", nb_classes: int = 80):
        super().__init__()

        if config not in self.CONFIGS:
            raise ValueError(
                f"Invalid config: {config}. Libre YOLO FPGA currently supports: "
                f"{list(self.CONFIGS.keys())}"
            )

        self.config = config
        self.nb_classes = nb_classes
        cfg = self.CONFIGS[config]
        depth = cfg["depth"]
        width = cfg["width"]
        depthwise = cfg["depthwise"]

        in_channels = [256, 512, 1024]

        self.backbone = YOLOPAFPN(
            depth=depth,
            width=width,
            in_channels=in_channels,
            depthwise=depthwise,
            act=ACT_BACKBONE,
        )

        self.head = YOLOXHead(
            num_classes=nb_classes,
            width=width,
            in_channels=in_channels,
            depthwise=depthwise,
            act=ACT_HEAD,
        )

        self.register_buffer(_FPGA_STATE_KEY, torch.zeros((), dtype=torch.float32))

    def forward(self, x, targets=None):
        fpn_outs = self.backbone(x)

        if self.training and targets is not None:
            outputs = self.head(fpn_outs, labels=targets, imgs=x)
        else:
            outputs = self.head(fpn_outs)

        return outputs

    def init_weights(self, prior_prob=0.01):
        self.head.initialize_biases(prior_prob)
