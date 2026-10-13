"""Computer-vision utilities for AutoRobotSystem."""

from .color_detection import DetectedPanel, detect_colored_square_panels
from .angle_system import AngleConfig, AngleDetector, AnglePanel


def main() -> None:
    """Load the camera entry point only when explicitly invoked."""
    from .camera_detection import main as camera_main

    camera_main()


__all__ = [
    "DetectedPanel", "detect_colored_square_panels", "AngleConfig",
    "AngleDetector", "AnglePanel", "main",
]
