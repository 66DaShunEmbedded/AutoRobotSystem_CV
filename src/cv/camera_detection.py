"""Live camera display for colored square-panel detection."""
import time

import cv2
from cv2.typing import MatLike
import numpy as np
from numpy.typing import NDArray

from cv.color_detection import detect_colored_square_panels
from cv.angle_detection import detect_angle_and_distance

_DISPLAY_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
}
_FPS_SMOOTHING = 0.1


def main() -> None:
    camera_index = 1
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Unable to open camera {camera_index}")

    window_name = "CV system"
    fps = 0.0
    total_frames = 0
    total_elapsed = 0.0
    
    while True:
        frame_start = time.perf_counter()
        success, frame = camera.read()
        if not success:
            raise RuntimeError(f"Unable to read a frame from camera {camera_index}")
        angle = frame.copy()
        
        angle_detection(frame, angle)

        total_frames += 1
        total_elapsed += time.perf_counter() - frame_start
        fps = total_frames / max(total_elapsed, 1e-5)
        cv2.putText(
                angle,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        cv2.imshow(window_name, angle)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
    
    camera.release()
    cv2.destroyAllWindows()


def color_detection(image: NDArray[np.uint8], min_color_area: float) -> NDArray[np.uint8]:
    annotated = image.copy()
    for panel in detect_colored_square_panels(annotated, min_area=min_color_area):
        x, y, width, height = panel.bounding_box
        color = _DISPLAY_COLORS[panel.color]
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, thickness=2)
        label = f"{panel.index}: {panel.color}"
        text_y = max(y - 10, 20)
        cv2.putText(
            annotated,
            label,
            (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
    return annotated

def angle_detection(
    image: MatLike, annotated: MatLike
):
    results = detect_angle_and_distance(image)
    for index, result in enumerate(results):
        image_points = result["image_points"]
        if not result["detected"] or not isinstance(image_points, np.ndarray):
            cv2.putText(
                annotated,
                "Pattern not detected",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            return result

        corners = np.round(image_points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [corners], isClosed=True, color=(0, 0, 255), thickness=1)
        msg = ""
        if abs(abs(result["yaw"]) - 30) < 10:
            msg = "target"
        else:
            msg = "empty"
        cv2.putText(
            annotated,
            f"No. {index + 1}: {msg}, {result['yaw']:.1f}",
            (10, 60 + index * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )


if __name__ == "__main__":
    main()
