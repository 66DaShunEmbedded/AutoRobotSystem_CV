"""Offline intrinsic calibration and explicitly chosen zero-reference capture."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .angle_system import AngleConfig, AngleDetector


def calibrate_intrinsics(paths: list[str], columns: int, rows: int, square_mm: float) -> dict:
    if columns < 3 or rows < 3 or square_mm <= 0:
        raise ValueError("Use at least 3x3 inner corners and a positive square size")
    object_template = np.zeros((rows * columns, 3), np.float32)
    object_template[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_mm
    objects, images, used = [], [], []
    size = None
    for path in paths:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unable to read calibration image: {path}")
        current_size = (gray.shape[1], gray.shape[0])
        if size is not None and size != current_size:
            raise ValueError("All calibration images must have the same resolution")
        size = current_size
        success, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
        if success:
            objects.append(object_template.copy())
            images.append(corners)
            used.append(path)
    if len(used) < 8:
        raise ValueError("Need at least eight usable, varied chessboard views; collect more images")
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(objects, images, size, None, None)
    errors = []
    for obj, points, rotation, translation in zip(objects, images, rotations, translations):
        projected, _ = cv2.projectPoints(obj, rotation, translation, matrix, distortion)
        errors.append(float(np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=2)))))
    result = {
        "camera_matrix": matrix.tolist(), "distortion": distortion.reshape(-1).tolist(),
        "image_size": list(size), "zero_rotation": None, "rule_sign": None,
        "slot_centers": None, "calibration_rms_px": float(rms),
        "per_view_rms_px": errors, "calibration_images": used,
        "note": "Check coverage and held-out images; low training RMS alone does not validate calibration.",
    }
    AngleConfig(**{key: result[key] for key in ("camera_matrix", "distortion", "image_size")}).validate()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    intrinsic = commands.add_parser("intrinsics")
    intrinsic.add_argument("images", nargs="+")
    intrinsic.add_argument("--columns", type=int, required=True, help="Inner corners, not squares")
    intrinsic.add_argument("--rows", type=int, required=True)
    intrinsic.add_argument("--square-mm", type=float, required=True)
    intrinsic.add_argument("--output", required=True)
    zero = commands.add_parser("zero")
    zero.add_argument("--config", required=True)
    zero.add_argument("--image", required=True, help="Known zero-board image from the fixed camera")
    zero.add_argument("--panel", type=int, choices=(1, 2, 3, 4), required=True)
    zero.add_argument("--single-panel", action="store_true", help="Use only one zero board; --panel must be 1")
    zero.add_argument("--pose-choice", type=int, choices=(1, 2), required=True,
                      help="Explicitly choose a reviewed zero-pose alternative; no automatic choice")
    zero.add_argument("--rule-sign", type=int, choices=(-1, 1), help="Only after verifying a known +30 placement")
    zero.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "intrinsics":
        data = calibrate_intrinsics(args.images, args.columns, args.rows, args.square_mm)
    else:
        config = AngleConfig.load(args.config)
        if config.camera_matrix is None or config.simulated_fov is not None:
            parser.error("Zero reference requires real intrinsic calibration")
        frame = cv2.imread(args.image)
        if frame is None:
            parser.error("Unable to read zero image")
        if args.single_panel and args.panel != 1:
            parser.error("Single-panel testing only has --panel 1")
        detector = AngleDetector(config, single_panel=args.single_panel)
        panel = detector.detect_angles(frame)[args.panel - 1]
        if len(panel.alternatives) < args.pose_choice:
            parser.error("Requested pose missing; initialize four slots or configure slot_centers")
        chosen = panel.alternatives[args.pose_choice - 1]
        if chosen.rms_px > config.max_rms:
            parser.error("Chosen zero pose has excessive reprojection error")
        data = json.loads(Path(args.config).read_text())
        data["zero_rotation"] = chosen.rotation
        if not args.single_panel:
            data["slot_centers"] = detector.centers.tolist()
        data["rule_sign"] = args.rule_sign  # Explicitly leave unconfirmed if omitted.
        data["zero_reference_source"] = args.image
        data["zero_pose_choice"] = args.pose_choice
        print("Saved your explicit pose choice; unresolved zero ambiguity requires external verification.")
    Path(args.output).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Configuration written to {args.output}")


if __name__ == "__main__":
    main()
