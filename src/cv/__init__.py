"""Computer-vision utilities for AutoRobotSystem."""

from .camera_detection import main
from .color_detection import DetectedPanel, detect_colored_square_panels

__all__ = ["DetectedPanel", "detect_colored_square_panels", "main"]