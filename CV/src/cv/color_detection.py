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
    "red": ((80, 170, 150), (220, 255, 255)),
    "green": ((80, 0, 163), (255, 120, 255)),
    "blue": ((30, 150, 0), (180, 255, 110)),
}


def detect_colored_square_panels(
    image: NDArray[np.uint8],
    *,
    min_area: float = 400.0,
    max_panels: int = 4,
) -> list[DetectedPanel]:
    """Detect red, green, and blue front-facing square panels in a BGR image.

    The largest ``max_panels`` valid panels are retained, then numbered from
    left to right. Fewer than four panels are returned when the image does not
    contain four valid targets.

    Args:
        image: Three-channel BGR image, as returned by :func:`cv2.imread`.
        min_area: Smallest contour area, in pixels, considered a panel.
        max_panels: Maximum number of panels to return.

    """
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    kernel = np.ones((3, 3), dtype=np.uint8)
    candidates: list[DetectedPanel] = []

    for color, (lower, upper) in _COLOR_RANGES.items():
        mask = cv2.inRange(
            lab_image,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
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

    selected = sorted(
        candidates,
        key=lambda panel: panel.center[0],
    )
    return [
        DetectedPanel(
            index=panel.index,
            color=panel.color,
            bounding_box=panel.bounding_box,
            center=panel.center,
            area=panel.area,
        )
        for index, panel in enumerate(selected, start=1)
    ]
