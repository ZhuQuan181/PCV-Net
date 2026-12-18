"""Clean, self-contained PCV-Net implementation."""

from .detector import PCVNet
from .metrics import binary_metrics

__all__ = ["PCVNet", "binary_metrics"]
