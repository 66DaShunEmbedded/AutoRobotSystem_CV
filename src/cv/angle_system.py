"""Stateful angle detection, calibration loading and display helpers."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import cv2
import numpy as np

from . import angle_detection as geometry


@dataclass
class AngleConfig:
    camera_matrix: np.ndarray | None = None
    distortion: np.ndarray = field(default_factory=lambda: np.zeros((5, 1)))
    image_size: tuple[int, int] | None = None
    zero_rotation: np.ndarray | None = None
    slot_centers: np.ndarray | None = None  # Four normalized (x, y) centres.
    min_area: float = 80.0
    min_outer_area: float = 500.0
    epsilon_ratio: float = 0.04
    threshold: int = 127
    max_rms: float = 1.0
    min_error_gap: float = 0.2
    class_tolerance: float = 8.0
    rule_sign: int | None = None  # Confirm +1/-1 using a known +30 placement.
    simulated_fov: float | None = None

    def validate(self) -> None:
        numbers = [self.threshold, self.epsilon_ratio, self.min_area, self.min_outer_area,
                   self.max_rms, self.min_error_gap, self.class_tolerance]
        if not np.isfinite(numbers).all():
            raise ValueError("Thresholds must be finite")
        if not 0 <= self.threshold <= 255 or not 0 < self.epsilon_ratio < 0.5:
            raise ValueError("Invalid threshold or polygon tolerance")
        if min(self.min_area, self.min_outer_area, self.max_rms, self.min_error_gap) <= 0:
            raise ValueError("Area and error thresholds must be positive")
        if not 0 < self.class_tolerance < 15 or self.rule_sign not in (None, -1, 1):
            raise ValueError("Invalid class tolerance or rule sign")
        if self.camera_matrix is not None:
            k = np.asarray(self.camera_matrix, dtype=np.float64)
            if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError("Invalid camera matrix")
            if not np.allclose(k[2], [0, 0, 1]) or self.image_size is None:
                raise ValueError("Calibration requires image_size and a valid camera matrix")
            self.camera_matrix = k
        if self.image_size is not None:
            if len(self.image_size) != 2 or any(int(v) != v or v <= 0 for v in self.image_size):
                raise ValueError("image_size must be [width, height]")
        self.distortion = np.asarray(self.distortion, dtype=np.float64).reshape(-1, 1)
        if self.distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(self.distortion).all():
            raise ValueError("Invalid distortion coefficients")
        if self.zero_rotation is not None:
            self.zero_rotation = np.asarray(self.zero_rotation, dtype=np.float64)
            geometry.angle_relative_to_zero(self.zero_rotation, self.zero_rotation)
        if self.slot_centers is not None:
            self.slot_centers = np.asarray(self.slot_centers, dtype=np.float64)
            if (self.slot_centers.shape != (4, 2) or not np.isfinite(self.slot_centers).all()
                    or np.any(self.slot_centers < 0) or np.any(self.slot_centers > 1)
                    or np.any(np.diff(self.slot_centers[:, 0]) <= 0)):
                raise ValueError("Four normalized slot centres in left-to-right order are required")
        if self.simulated_fov is not None:
            if self.camera_matrix is not None:
                raise ValueError("Do not combine simulation with real calibration")
            geometry.make_simulated_camera_matrix(1280, 720, self.simulated_fov)

    @classmethod
    def load(cls, path: str) -> "AngleConfig":
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object")
        metadata = {"calibration_rms_px", "per_view_rms_px", "calibration_images", "note",
                    "zero_reference_source", "zero_pose_choice"}
        unknown = data.keys() - cls.__dataclass_fields__.keys() - metadata
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = cls(**{key: value for key, value in data.items() if key in cls.__dataclass_fields__})
        config.validate()
        return config


@dataclass
class PoseOption:
    camera_angle_deg: float
    reference_angle_deg: float | None
    rms_px: float
    depth_mm: float
    rotation: list[list[float]]


@dataclass
class AnglePanel:
    index: int
    status: str = "missing"
    bounding_box: tuple[int, int, int, int] | None = None
    image_points: list[list[float]] = field(default_factory=list)
    angle_deg: float | None = None
    angle_class: int | None = None
    alternatives: list[PoseOption] = field(default_factory=list)


class AngleDetector:
    """Keep slot identities fixed after four-panel initialization.

    Prefer explicitly configured centres. Automatic initialization assumes the
    first exactly-four-candidate frame contains the four real targets. Press
    reset after camera movement; this cannot track a moving camera reliably.
    """

    def __init__(self, config: AngleConfig | None = None, *, single_panel: bool = False):
        self.config = config or AngleConfig()
        self.single_panel = single_panel
        self.config.validate()
        self.reset_slots()

    def reset_slots(self) -> None:
        self.centers = None if self.config.slot_centers is None else self.config.slot_centers.copy()
        self.frame_size = None

    def detect_angles(self, frame: np.ndarray) -> list[AnglePanel]:
        """Validate, find the pattern, assign positions, then estimate each pose."""
        size = self._validate_frame(frame)
        polygons, groups = self._find_candidates(frame)
        results, matches = self._assign_positions(polygons, groups, size)
        if not any(matches):
            return results

        camera_matrix, zero_rotation = self._camera_parameters(size)
        for result, indices in zip(results, matches):
            if len(indices) > 1:
                result.status = "slot_conflict"
            elif indices:
                self._estimate_panel(result, polygons, groups[indices[0]], camera_matrix, zero_rotation)
        return results

    def _validate_frame(self, frame: np.ndarray) -> tuple[int, int]:
        if (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] == 0 or frame.shape[1] == 0):
            raise ValueError("Expected uint8 BGR image with shape (height, width, 3)")
        height, width = frame.shape[:2]
        size = (width, height)
        if self.frame_size is not None and self.frame_size != size:
            raise ValueError("Frame size changed; recreate detector and verify calibration")
        self.frame_size = size
        if self.config.camera_matrix is not None and tuple(self.config.image_size) != size:
            raise ValueError(f"Calibration image size {self.config.image_size} does not match frame {size}")
        return size

    def _find_candidates(
        self, frame: np.ndarray,
    ) -> tuple[tuple[np.ndarray, ...], list[tuple[int, int, int, int]]]:
        config = self.config
        gray = geometry.to_grayscale(frame)
        binary = geometry.to_binary(gray, config.threshold)
        contours, hierarchy = geometry.find_contours(binary)
        polygons = geometry.approximate_contours(contours, config.epsilon_ratio)
        nested = geometry.find_panel_candidates(
            polygons, hierarchy, config.min_area, config.min_outer_area,
        )
        return polygons, geometry.filter_panel_geometry(polygons, nested)

    def _assign_positions(
        self, polygons: tuple[np.ndarray, ...], groups: list[tuple[int, int, int, int]],
        size: tuple[int, int],
    ) -> tuple[list[AnglePanel], list[list[int]]]:
        """Return one or four results and the candidate indices assigned to each."""
        if self.single_panel:
            results = [AnglePanel(1)]
            if len(groups) > 1:
                results[0].status = "multiple_candidates"
                return results, [[]]
            return results, [[0]] if groups else [[]]

        locations = [polygons[group[0]][:, 0, :].mean(axis=0) / size for group in groups]
        results = [AnglePanel(i + 1) for i in range(4)]
        matches: list[list[int]] = [[] for _ in results]
        if self.centers is None:
            if len(groups) == 4:
                centers = np.asarray(locations)
                if np.all(np.diff(centers[:, 0]) > 0):
                    self.centers = centers
            if self.centers is None:
                for result in results:
                    result.status = "waiting_for_four_slots"
                return results, matches

        separations = np.linalg.norm(self.centers[:, None] - self.centers[None, :], axis=2)
        np.fill_diagonal(separations, np.inf)
        gates = separations.min(axis=1) * 0.45
        for index, location in enumerate(locations):
            distances = np.linalg.norm(self.centers - location, axis=1)
            slot = int(np.argmin(distances))
            if distances[slot] <= gates[slot]:
                matches[slot].append(index)
        return results, matches

    def _camera_parameters(
        self, size: tuple[int, int],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        camera_matrix = self.config.camera_matrix
        zero_rotation = self.config.zero_rotation
        if self.config.simulated_fov is not None:
            camera_matrix = geometry.make_simulated_camera_matrix(*size, self.config.simulated_fov)
            zero_rotation = np.eye(3) if zero_rotation is None else zero_rotation
        return camera_matrix, zero_rotation

    def _estimate_panel(
        self, result: AnglePanel, polygons: tuple[np.ndarray, ...],
        group: tuple[int, int, int, int], camera_matrix: np.ndarray | None,
        zero_rotation: np.ndarray | None,
    ) -> None:
        result.bounding_box = cv2.boundingRect(polygons[group[0]])
        object_points, image_points = geometry.get_panel_correspondences(polygons, group)
        result.image_points = image_points.tolist()
        if camera_matrix is None:
            result.status = "uncalibrated"
            return

        poses = geometry.estimate_panel_poses(
            object_points, image_points, camera_matrix, self.config.distortion,
        )
        for rotation, translation, error in poses:
            reference = None if zero_rotation is None else geometry.angle_relative_to_zero(rotation, zero_rotation)
            result.alternatives.append(PoseOption(
                float(np.rad2deg(np.arctan2(rotation[2, 0], rotation[0, 0]))),
                reference, error, float(translation[2, 0]), rotation.tolist(),
            ))
        self._classify_result(result, zero_rotation)

    def _classify_result(self, result: AnglePanel, zero_rotation: np.ndarray | None) -> None:
        """Publish an angle only after fitting, ambiguity and reference checks."""
        config = self.config
        alternatives = result.alternatives
        if not alternatives:
            result.status = "pose_failed"
        elif alternatives[0].rms_px > config.max_rms:
            result.status = "poor_fit"
        elif len(alternatives) < 2 or alternatives[1].rms_px - alternatives[0].rms_px < config.min_error_gap:
            result.status = "ambiguous"
        elif zero_rotation is None:
            result.status = "no_zero_reference"
        elif config.rule_sign is None:
            result.status = "sign_unconfirmed"
        else:
            angle = alternatives[0].reference_angle_deg * config.rule_sign
            closest = min((-30, 0, 30), key=lambda value: abs(angle - value))
            if abs(angle - closest) > config.class_tolerance:
                result.status = "outside_classes"
            else:
                result.status = "simulated" if config.simulated_fov is not None else "ok"
                result.angle_deg = angle
                result.angle_class = closest


def annotate_angles(frame: np.ndarray, results: list[AnglePanel]) -> np.ndarray:
    annotated = frame.copy()
    for result in results:
        color = (0, 255, 0) if result.status == "ok" else (0, 180, 255)
        text = f"{result.index}: {result.status}"
        if result.angle_deg is not None:
            text += f" {result.angle_deg:+.1f} deg ({result.angle_class:+d})"
        if result.bounding_box is None:
            origin = (10, 65 + (result.index - 1) * 25)
        else:
            x, y, width, height = result.bounding_box
            cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 1)
            origin = (x, max(20, y - 10 - (result.index % 2) * 20))
        cv2.putText(annotated, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        if len(results) == 1:
            for i, (px, py) in enumerate(result.image_points):
                point_color = (0, 255, 255) if i < 4 else (255, 255, 0)
                cv2.circle(annotated, (int(px), int(py)), 2, point_color, -1)
            scale = max(0.6, min(2.0, frame.shape[0] / 540))
            lines = [("Status: " + result.status, color)]
            if result.angle_deg is not None:
                lines.append((f"Result: {result.angle_deg:+.1f} deg; class {result.angle_class:+d}", color))
            if result.alternatives:
                for i, pose in enumerate(result.alternatives):
                    lines.append((f"Candidate {i+1}: {pose.camera_angle_deg:+.1f} deg", (255, 255, 255)))
                errors = " / ".join(f"{p.rms_px:.3f}" for p in result.alternatives)
                lines.append(("Error (px): " + errors, (200, 200, 200)))
            else:
                lines.append(("No angle candidate", (200, 200, 200)))
            if result.status != "ok":
                lines.append(("Candidates are NOT confirmed angles", (0, 180, 255)))
            font = cv2.FONT_HERSHEY_SIMPLEX
            padding = int(10 * scale)
            line_height = int(32 * scale)
            text_width = max(cv2.getTextSize(line, font, scale * 0.8, 2)[0][0] for line, _ in lines)
            top = 45
            right = min(frame.shape[1] - 1, text_width + 2 * padding)
            cv2.rectangle(annotated, (0, top), (right, top + len(lines) * line_height + padding), (15, 15, 15), -1)
            for i, (line, line_color) in enumerate(lines):
                cv2.putText(annotated, line, (padding, top + (i + 1) * line_height),
                            font, scale * 0.8, line_color, 2, cv2.LINE_AA)
    return annotated


def results_as_dict(results: list[AnglePanel]) -> list[dict]:
    return [asdict(result) for result in results]
