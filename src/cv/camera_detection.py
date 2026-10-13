"""Live camera display; choose angle or color recognition independently."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from .color_detection import detect_colored_square_panels
from .angle_system import AngleConfig, AngleDetector, annotate_angles, results_as_dict

_DISPLAY_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
}
_FPS_SMOOTHING = 0.1


def main() -> None:
    """Run detection on a camera feed until the user presses q or Escape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("angle", "color"), default="angle")
    parser.add_argument("--single-panel", action="store_true", help="Test one angle board without four-slot initialization")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--config", help="JSON calibration and angle configuration")
    parser.add_argument("--simulate-camera", action="store_true")
    parser.add_argument("--horizontal-fov", type=float, default=55.0)
    parser.add_argument("--image", help="Process one image instead of opening a camera")
    parser.add_argument("--output", help="Save annotated --image result")
    parser.add_argument("--capture-dir", help="Save raw frames here when s is pressed")
    args = parser.parse_args()
    if args.single_panel and args.mode != "angle":
        parser.error("--single-panel requires --mode angle")
    if args.mode == "color" and (args.config or args.simulate_camera):
        parser.error("--config and --simulate-camera apply to angle mode only")
    if args.output and not args.image:
        parser.error("--output requires --image")
    if (args.width is None) != (args.height is None):
        parser.error("Supply both --width and --height")
    if args.width is not None and (args.width <= 0 or args.height <= 0):
        parser.error("Image dimensions must be positive")
    config = AngleConfig.load(args.config) if args.config else AngleConfig()
    if args.simulate_camera:
        config.simulated_fov = args.horizontal_fov
    detector = AngleDetector(config, single_panel=args.single_panel) if args.mode == "angle" else None
    if args.simulate_camera:
        print("SIMULATION: assumed intrinsics/zero reference; results are not competition measurements.", file=sys.stderr)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise RuntimeError(f"Unable to read image: {args.image}")
        if detector is not None:
            results = detector.detect_angles(frame)
            annotated = annotate_angles(frame, results)
            print(json.dumps(results_as_dict(results), indent=2))
        else:
            annotated = color_detection(frame, 1400.0)
        if args.output and not cv2.imwrite(args.output, annotated):
            raise RuntimeError(f"Unable to write image: {args.output}")
        return
    camera_index = args.camera
    min_area = 1400.0
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Unable to open camera {camera_index}")
    if args.width is not None:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    window_name = "CV system"
    fps = 0.0
    valid_since = None
    saved_message = ""
    saved_until = 0.0
    print("q/Escape: exit; s: save raw frame with --capture-dir; r: clear slots/zero/sign.")
    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = camera.read()
            if not success:
                raise RuntimeError(f"Unable to read a frame from camera {camera_index}")

            frame = np.asarray(frame, dtype=np.uint8)
            if detector is None:
                annotated = color_detection(frame, min_color_area=min_area)
                results = []
            else:
                results = detector.detect_angles(frame)
                annotated = annotate_angles(frame, results)

            cv2.putText(
                    annotated,
                    f"Loop FPS: {fps:.1f} (previous cycle)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            if time.perf_counter() < saved_until:
                cv2.putText(annotated, saved_message, (20, frame.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and args.capture_dir:
                directory = Path(args.capture_dir)
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"frame-{time.time_ns()}.png"
                if not cv2.imwrite(str(path), frame):
                    raise RuntimeError(f"Unable to save raw frame: {path}")
                path.with_suffix(".json").write_text(json.dumps({
                    "frame_size": [frame.shape[1], frame.shape[0]],
                    "mode": args.mode,
                    "single_panel": args.single_panel,
                    "threshold": config.threshold if detector is not None else None,
                    "assumed_horizontal_fov": config.simulated_fov,
                    "results": results_as_dict(results),
                }, indent=2, allow_nan=False))
                saved_message = f"Saved: {path.name}"
                saved_until = time.perf_counter() + 2.0
                print(f"\nSaved {path}")
            if detector is not None and not args.single_panel:
                duration = 0 if valid_since is None else time.perf_counter() - valid_since
                print(f"\rPrevious valid run at >=30 FPS: {duration:.1f}s", end="", flush=True)
            elapsed = time.perf_counter() - frame_start
            instant_fps = 1.0 / max(elapsed, 1e-9)
            fps = instant_fps if fps == 0.0 else fps + _FPS_SMOOTHING * (instant_fps - fps)
            # Include capture, processing, display and waitKey; no smoothing in this gate.
            valid = len(results) == 4 and all(p.status == "ok" for p in results) and elapsed <= 1 / 30
            now = time.perf_counter()
            valid_since = (now if valid_since is None else valid_since) if valid else None
            if key == ord("r") and detector is not None:
                config.slot_centers = None
                config.zero_rotation = None
                config.rule_sign = None
                detector.reset_slots()
                valid_since = None
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def color_detection(image: NDArray[np.uint8], min_color_area: float) -> NDArray[np.uint8]:
    """Detect colored square panels in the image and annotate them."""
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

if __name__ == "__main__":
    main()
