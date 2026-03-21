"""Smoke tests for LibreYOLO FPGA model family."""

import pytest
import torch

from libreyolo.models.libre_yolo_fpga.nn import (
    LibreYOLOFPGAModel,
    ACT_BACKBONE,
    ACT_HEAD,
)
from libreyolo.models.libre_yolo_fpga import LibreYOLOFPGA

pytestmark = pytest.mark.unit

INPUT_SIZE = 416


# ---------------------------------------------------------------------------
# Architecture sanity
# ---------------------------------------------------------------------------


class TestLibreYOLOFPGAActivations:
    """Verify FPGA-friendly activations are used throughout."""

    def test_backbone_uses_relu(self):
        assert ACT_BACKBONE == "relu"

    def test_head_uses_leaky_relu(self):
        assert ACT_HEAD == "lrelu"

    def test_no_silu_in_model(self):
        """SiLU is not FPGA-friendly — ensure none leak in."""
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        for name, m in model.named_modules():
            assert not isinstance(m, torch.nn.SiLU), (
                f"SiLU found at {name} — must use ReLU or LeakyReLU for FPGA"
            )

    def test_activations_are_relu_or_lrelu(self):
        """Every activation should be ReLU or LeakyReLU."""
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        non_fpga = (torch.nn.SiLU, torch.nn.GELU, torch.nn.Hardswish, torch.nn.Mish)
        for name, m in model.named_modules():
            assert not isinstance(m, non_fpga), (
                f"Non-FPGA-friendly activation {type(m).__name__} at {name}"
            )


# ---------------------------------------------------------------------------
# Forward pass smoke tests
# ---------------------------------------------------------------------------


class TestLibreYOLOFPGAForward:
    """Validate forward pass produces correct shapes in eval and train mode."""

    def test_eval_forward(self):
        """Eval forward returns a list of 3 feature maps."""
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        model.eval()
        x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.no_grad():
            outputs = model(x)
        assert isinstance(outputs, list)
        assert len(outputs) == 3
        for out in outputs:
            assert out.shape[0] == 1
            assert out.shape[1] == 85  # 5 + 80

    def test_eval_forward_custom_classes(self):
        """Forward works with non-COCO class counts."""
        nc = 5
        model = LibreYOLOFPGAModel(config="n", nb_classes=nc)
        model.eval()
        x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.no_grad():
            outputs = model(x)
        for out in outputs:
            assert out.shape[1] == 5 + nc

    def test_train_forward_with_targets(self):
        """Train mode with targets returns a loss dict."""
        bs = 2
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        model.train()
        x = torch.randn(bs, 3, INPUT_SIZE, INPUT_SIZE)
        targets = torch.zeros(bs, 1, 5)
        outputs = model(x, targets=targets)
        assert isinstance(outputs, dict)

    def test_batch_size_invariant(self):
        """Forward works with different batch sizes."""
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        model.eval()
        for bs in [1, 2, 4]:
            x = torch.randn(bs, 3, INPUT_SIZE, INPUT_SIZE)
            with torch.no_grad():
                outputs = model(x)
            for out in outputs:
                assert out.shape[0] == bs


# ---------------------------------------------------------------------------
# State dict / family detection
# ---------------------------------------------------------------------------


class TestLibreYOLOFPGAStateDict:
    """Verify checkpoint family markers and size detection."""

    def test_fpga_marker_in_state_dict(self):
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        sd = model.state_dict()
        assert "_libre_yolo_fpga_v1" in sd

    def test_can_load_detects_fpga(self):
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        sd = model.state_dict()
        assert LibreYOLOFPGA.can_load(sd) is True

    def test_detect_size(self):
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        sd = model.state_dict()
        assert LibreYOLOFPGA.detect_size(sd) == "n"

    def test_detect_nb_classes(self):
        for nc in [10, 80, 365]:
            model = LibreYOLOFPGAModel(config="n", nb_classes=nc)
            sd = model.state_dict()
            assert LibreYOLOFPGA.detect_nb_classes(sd) == nc


# ---------------------------------------------------------------------------
# Wrapper model
# ---------------------------------------------------------------------------


class TestLibreYOLOFPGAWrapper:
    """Test the LibreYOLOFPGA wrapper class."""

    def test_wrapper_init_no_weights(self):
        wrapper = LibreYOLOFPGA(model_path=None, size="n", nb_classes=80, device="cpu")
        assert wrapper.model is not None
        assert wrapper.size == "n"
        assert wrapper.FAMILY == "yolox_fpga"

    def test_wrapper_forward(self):
        wrapper = LibreYOLOFPGA(model_path=None, size="n", nb_classes=80, device="cpu")
        wrapper.model.eval()
        x = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.no_grad():
            out = wrapper._forward(x)
        assert isinstance(out, list)
        assert len(out) == 3

    def test_invalid_size_raises(self):
        with pytest.raises(ValueError, match="Invalid size"):
            LibreYOLOFPGA(model_path=None, size="xl", nb_classes=80, device="cpu")


# ---------------------------------------------------------------------------
# Parameter count (regression guard)
# ---------------------------------------------------------------------------


class TestLibreYOLOFPGAParamCount:
    """Sanity-check parameter count for Nano."""

    def test_param_count_in_range(self):
        model = LibreYOLOFPGAModel(config="n", nb_classes=80)
        total = sum(p.numel() for p in model.parameters())
        assert 0.5e6 < total < 1.5e6, f"Nano: {total:,} params — expected ~0.9M"
