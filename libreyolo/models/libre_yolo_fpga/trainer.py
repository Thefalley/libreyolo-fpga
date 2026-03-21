"""Trainer for Libre YOLO FPGA (YOLOX pipeline, separate checkpoint family)."""

from typing import Type

from libreyolo.training.config import TrainConfig, YOLOXConfig

from ..yolox.trainer import YOLOXTrainer


class LibreYOLOFPGATrainer(YOLOXTrainer):
    """Same training loop as YOLOX; checkpoints tagged as ``yolox_fpga``."""

    @classmethod
    def _config_class(cls) -> Type[TrainConfig]:
        return YOLOXConfig

    def get_model_family(self) -> str:
        return "yolox_fpga"

    def get_model_tag(self) -> str:
        return f"LibreYOLOFPGA-{self.config.size}"
