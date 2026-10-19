"""Detection of front-facing colored square panels in BGR images."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DetectedPanel:
    """A colored square panel, numbered from left to right starting at one."""

    index: int
    color: str
    bounding_box: tuple[int, int, int, int]
    center: tuple[float, float]
    area: float


_COLOR_RANGES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "red": ((80, 170, 133), (220, 255, 255)),
    "green": ((80, 0, 125), (255, 100, 255)),
    "blue": ((30, 150, 0), (180, 255, 110)),
}


def detect_colored_square_panels(
    image: NDArray[np.uint8],
    *,
    min_area: float
) -> list[DetectedPanel]:
    """Detect red, green, and blue front-facing square panels in a BGR image.

    All valid panels are retained, then numbered from left to right. Fewer than four panels are returned when the image does not contain four valid targets.

    Args:
        image: Three-channel BGR image, as returned by :func:`cv2.imread`.
        min_area: Smallest contour area, in pixels, considered a panel.
        max_panels: Maximum number of panels to return.

    """
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    candidates: list[DetectedPanel] = []

    for color, (lower, upper) in _COLOR_RANGES.items():
        mask = cv2.inRange(
            lab_image,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area and not is_square(cv2.boundingRect(contour)):
                continue

            x, y, width, height = cv2.boundingRect(contour)
            candidates.append(
                DetectedPanel(
                    index=int(area),
                    color=color,
                    bounding_box=(x, y, width, height),
                    center=(x + width / 2.0, y + height / 2.0),
                    area=area,
                )
            )

    if (len(candidates) < 4):
        return []
    selected = sorted(
        candidates,
        key=lambda panel: panel.center[0],
    )

    final_selection = sorted(sorted(selected, key=lambda panel: abs(panel.center[1] - selected[1].center[1]))[:4], key=lambda panel: panel.center[0])

    return [
        DetectedPanel(
            index=index,
            color=panel.color,
            bounding_box=panel.bounding_box,
            center=panel.center,
            area=panel.area,
        )
        for index, panel in enumerate(final_selection, start=1)
    ]

def is_square(bounding_box: tuple[int, int, int, int], tolerance: float = 0.2) -> bool:
    """Check if a bounding box is approximately square.

    Args:
        bounding_box: Tuple of (x, y, width, height).
        tolerance: Allowed relative difference between width and height.

    Returns:
        True if the bounding box is approximately square, False otherwise.
    """
    _, _, width, height = bounding_box
    return abs(width - height) / max(width, height) <= tolerance