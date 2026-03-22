"""Libre YOLO FPGA — YOLOX topology with FPGA/DPU-compatible operations only.

Changes vs standard YOLOX:
    - Focus (slice indexing) → stride-2 6×6 convolution stem
    - SPPBottleneck (MaxPool 5/9/13) → SPPF (cascaded 5×5 MaxPool, DPU max=8)
    - SiLU → ReLU (backbone) + LeakyReLU (head)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..yolox.nn import (
    BaseConv,
    Bottleneck,
    CSPLayer,
    DWConv,
    YOLOXHead,
    get_activation,
)

ACT_BACKBONE = "relu"
ACT_HEAD = "lrelu"

_FPGA_STATE_KEY = "_libre_yolo_fpga_v1"


# ---------------------------------------------------------------------------
# DPU-compatible replacements for Focus and SPPBottleneck
# ---------------------------------------------------------------------------


class ConvStem(nn.Module):
    """Stride-2 convolution stem replacing Focus (which uses slice indexing).

    A 6×6 stride-2 conv is mathematically similar to Focus + 3×3 conv and
    is natively supported by Vitis AI DPU and FINN.
    """

    def __init__(self, in_channels: int, out_channels: int, act: str = "relu"):
        super().__init__()
        self.conv = BaseConv(in_channels, out_channels, ksize=6, stride=2, act=act)

    def forward(self, x):
        return self.conv(x)


class SPPF(nn.Module):
    """SPP-Fast: cascaded 5×5 MaxPool replacing SPPBottleneck(5, 9, 13).

    DPU supports MaxPool up to 8×8. Three sequential 5×5 pools produce
    equivalent receptive fields (5, 9, 13) while staying within DPU limits.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int = 5,
        act: str = "relu",
    ):
        super().__init__()
        hidden = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden, 1, stride=1, act=act)
        self.conv2 = BaseConv(hidden * 4, out_channels, 1, stride=1, act=act)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.conv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.conv2(torch.cat([x, p1, p2, p3], dim=1))


# ---------------------------------------------------------------------------
# FPGA-specific backbone (CSPDarknet with ConvStem + SPPF)
# ---------------------------------------------------------------------------


class FPGADarknet(nn.Module):
    """CSPDarknet backbone with DPU-compatible stem and SPP."""

    def __init__(self, dep_mul, wid_mul, depthwise=False, act="relu"):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv

        base_channels = int(wid_mul * 64)
        base_depth = max(round(dep_mul * 3), 1)

        self.stem = ConvStem(3, base_channels, act=act)

        self.dark2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(
                base_channels * 2,
                base_channels * 2,
                n=base_depth,
                depthwise=depthwise,
                act=act,
            ),
        )

        self.dark3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(
                base_channels * 4,
                base_channels * 4,
                n=base_depth * 3,
                depthwise=depthwise,
                act=act,
            ),
        )

        self.dark4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(
                base_channels * 8,
                base_channels * 8,
                n=base_depth * 3,
                depthwise=depthwise,
                act=act,
            ),
        )

        self.dark5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPF(base_channels * 16, base_channels * 16, act=act),
            CSPLayer(
                base_channels * 16,
                base_channels * 16,
                n=base_depth,
                shortcut=False,
                depthwise=depthwise,
                act=act,
            ),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.dark2(x)
        dark3 = self.dark3(x)
        dark4 = self.dark4(dark3)
        dark5 = self.dark5(dark4)
        return dark3, dark4, dark5


class FPGAPAFPN(nn.Module):
    """YOLO PAFPN with FPGADarknet backbone (no dict returns, no Focus, no large MaxPool)."""

    def __init__(
        self,
        depth=1.0,
        width=1.0,
        in_channels=(256, 512, 1024),
        depthwise=False,
        act="relu",
    ):
        super().__init__()
        self.backbone = FPGADarknet(depth, width, depthwise=depthwise, act=act)
        Conv = DWConv if depthwise else BaseConv

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Top-down path
        self.lateral_conv0 = BaseConv(
            int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act
        )
        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.reduce_conv1 = BaseConv(
            int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act
        )
        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # Bottom-up path
        self.bu_conv2 = Conv(
            int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act
        )
        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.bu_conv1 = Conv(
            int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act
        )
        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

    def forward(self, input):
        x2, x1, x0 = self.backbone(input)

        # Top-down
        fpn_out0 = self.lateral_conv0(x0)
        f_out0 = self.upsample(fpn_out0)
        f_out0 = torch.cat([f_out0, x1], 1)
        f_out0 = self.C3_p4(f_out0)

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = self.upsample(fpn_out1)
        f_out1 = torch.cat([f_out1, x2], 1)
        pan_out2 = self.C3_p3(f_out1)

        # Bottom-up
        p_out1 = self.bu_conv2(pan_out2)
        p_out1 = torch.cat([p_out1, fpn_out1], 1)
        pan_out1 = self.C3_n3(p_out1)

        p_out0 = self.bu_conv1(pan_out1)
        p_out0 = torch.cat([p_out0, fpn_out0], 1)
        pan_out0 = self.C3_n4(p_out0)

        return (pan_out2, pan_out1, pan_out0)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class LibreYOLOFPGAModel(nn.Module):
    """LibreYOLO FPGA: YOLOX with all DPU-incompatible ops replaced.

    - ConvStem replaces Focus (no slice indexing)
    - SPPF replaces SPPBottleneck (MaxPool ≤ 5×5)
    - ReLU/LeakyReLU replaces SiLU
    - Backbone returns a tuple (not a dict) for cleaner tracing
    """

    CONFIGS = {
        # Nano: ReLU backbone + LeakyReLU head, depthwise convs
        "n": {"depth": 0.33, "width": 0.25, "depthwise": True, "backbone_act": "relu"},
        # Small-Leaky: LeakyReLU everywhere (backbone + head), standard convs
        "s_leaky": {"depth": 0.67, "width": 0.50, "depthwise": False, "backbone_act": "lrelu"},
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
        backbone_act = cfg["backbone_act"]

        in_channels = [256, 512, 1024]

        self.backbone = FPGAPAFPN(
            depth=depth,
            width=width,
            in_channels=in_channels,
            depthwise=depthwise,
            act=backbone_act,
        )

        self.head = YOLOXHead(
            num_classes=nb_classes,
            width=width,
            in_channels=in_channels,
            depthwise=depthwise,
            act="lrelu",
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
