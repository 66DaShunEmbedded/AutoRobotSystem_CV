"""Geometry and pose calculations for the angle-panel pattern."""

import cv2
import numpy as np
from numpy.typing import NDArray


def to_grayscale(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert a three-channel BGR image to a single-channel grayscale image."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_binary(gray: NDArray[np.uint8], threshold: int = 127) -> NDArray[np.uint8]:
    """Set pixels above the threshold to white and all other pixels to black."""
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return binary


def find_contours(binary: NDArray[np.uint8]):
    """Find outer and inner boundaries, retaining their nesting hierarchy."""
    return cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)


def draw_contours(
    image: NDArray[np.uint8], contours: tuple[NDArray[np.int32], ...]
) -> NDArray[np.uint8]:
    """Draw numbered contour boundaries on a copy of the original image."""
    annotated = image.copy()
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for index, contour in enumerate(contours):
        color = colors[index % len(colors)]
        cv2.drawContours(annotated, contours, index, color, thickness=2)
        x, y = contour[0, 0]
        cv2.putText(
            annotated, str(index), (int(x) + 8, int(y) + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness=2,
        )
    return annotated


def approximate_contours(
    contours: tuple[NDArray[np.int32], ...], epsilon_ratio: float = 0.04
) -> tuple[NDArray[np.int32], ...]:
    """Simplify each closed contour without changing its index in the list."""
    polygons = []
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        epsilon = epsilon_ratio * perimeter
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        polygons.append(polygon)
    return tuple(polygons)


def draw_polygon_vertices(
    image: NDArray[np.uint8], polygons: tuple[NDArray[np.int32], ...]
) -> NDArray[np.uint8]:
    """Preview the simplified boundaries and mark their vertices in orange."""
    annotated = draw_contours(image, polygons)
    for polygon in polygons:
        for x, y in polygon[:, 0, :]:
            cv2.circle(annotated, (int(x), int(y)), 5, (0, 165, 255), thickness=-1)
    return annotated


def find_panel_candidates(
    polygons: tuple[NDArray[np.int32], ...],
    hierarchy: NDArray[np.int32] | None,
    min_area: float = 80.0,
    min_outer_area: float = 500.0,
) -> list[tuple[int, int, int, int]]:
    """Group four nested quadrilaterals; geometry validation comes later.

    Each tuple contains the contour indices of the large frame's outer/inner
    edges followed by the small frame's outer/inner edges.
    min_area applies to every boundary; min_outer_area only to the large
    frame's outer edge. Areas are in square pixels. These initial defaults
    were tuned on a synthetic 1280x720 frame at approximately four metres.
    """
    if hierarchy is None:
        return []

    valid_indices = {
        index for index, polygon in enumerate(polygons)
        if len(polygon) == 4
        and cv2.isContourConvex(polygon)
        and cv2.contourArea(polygon) >= min_area
    }
    candidates = []
    for index in sorted(valid_indices):
        chain = [index]
        for _ in range(3):
            parent = int(hierarchy[0, chain[-1], 3])
            if parent not in valid_indices:
                break
            chain.append(parent)
        if len(chain) == 4:
            group = tuple(reversed(chain))
            if cv2.contourArea(polygons[group[0]]) >= min_outer_area:
                candidates.append(group)

    candidates.sort(key=lambda group: float(polygons[group[0]][:, 0, 0].mean()))
    return candidates


def order_upright_corners(polygon: NDArray[np.int32]) -> NDArray[np.float32]:
    """Order an upright panel's corners: top-left, top-right, bottom-right, bottom-left.

    Assumes both top corners are above both bottom corners in the image.
    Strong camera roll or extreme viewpoints need a different ordering method.
    """
    points = polygon[:, 0, :].astype(np.float32)
    by_y = points[np.argsort(points[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)


def filter_panel_geometry(
    polygons: tuple[NDArray[np.int32], ...],
    candidates: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Check the small frame after rectifying the large frame to 140x100 units.

    Expected small frame: 80x50, centred at (60, 50), ten units left
    of the large frame's centre. Tolerances are initial synthetic-test values.
    This mapping checks the pattern; it does not estimate the board's angle.
    """
    destination = np.array([[0, 0], [140, 0], [140, 100], [0, 100]], np.float32)
    accepted = []
    for group in candidates:
        outer, _, inner, _ = group
        source = order_upright_corners(polygons[outer])
        transform = cv2.getPerspectiveTransform(source, destination)
        rectified = cv2.perspectiveTransform(
            polygons[inner].astype(np.float32), transform,
        )[:, 0, :]
        if not np.isfinite(rectified).all():
            continue
        lower = rectified.min(axis=0)
        upper = rectified.max(axis=0)
        width, height = upper - lower
        center_x, center_y = (lower + upper) / 2
        # Also check the holes left by the 10-unit white strokes.
        holes_match = True
        for boundary, expected_lower, expected_upper in (
            (group[1], [10, 10], [130, 90]),
            (group[3], [30, 35], [90, 65]),
        ):
            hole = cv2.perspectiveTransform(
                polygons[boundary].astype(np.float32), transform,
            )[:, 0, :]
            if (
                not np.isfinite(hole).all()
                or np.any(np.abs(hole.min(axis=0) - expected_lower) > 12)
                or np.any(np.abs(hole.max(axis=0) - expected_upper) > 12)
            ):
                holes_match = False
        if (
            np.all(lower >= 0) and np.all(upper <= [140, 100])
            and abs(width - 80) <= 20
            and abs(height - 50) <= 15
            and abs(center_x - 60) <= 8
            and abs(center_y - 50) <= 10
            and holes_match
        ):
            accepted.append(group)
    return accepted


def get_panel_correspondences(
    polygons: tuple[NDArray[np.int32], ...],
    candidate: tuple[int, int, int, int],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Return matching board coordinates (mm) and image coordinates (pixels).

    Origin: large frame centre. X points right, Y down, Z is zero on the
    board plane. Both frames use top-left, top-right, bottom-right, bottom-left.
    Uses outer edges only; inner edges were used to check contour nesting.
    Assumes an upright panel, as in order_upright_corners.
    """
    object_points = np.array([
        [-70, -50, 0], [70, -50, 0], [70, 50, 0], [-70, 50, 0],
        [-50, -25, 0], [30, -25, 0], [30, 25, 0], [-50, 25, 0],
    ], dtype=np.float32)
    outer, _, inner, _ = candidate
    image_points = np.concatenate([
        order_upright_corners(polygons[outer]),
        order_upright_corners(polygons[inner]),
    ])
    return object_points, image_points


def make_simulated_camera_matrix(
    width: int, height: int, horizontal_fov: float = 55.0,
) -> NDArray[np.float64]:
    """Assume square pixels and a centred principal point; not calibration."""
    if width <= 0 or height <= 0 or not 0 < horizontal_fov < 180:
        raise ValueError("Positive image dimensions and a FOV between 0 and 180 are required.")
    focal = width / (2 * np.tan(np.deg2rad(horizontal_fov) / 2))
    return np.array([
        [focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1],
    ], dtype=np.float64)


def estimate_panel_poses(
    object_points: NDArray[np.float32],
    image_points: NDArray[np.float32],
    camera_matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], float]]:
    """Return planar pose alternatives as (rotation matrix, translation mm, RMS px).

    Rotation/translation map board coordinates into camera coordinates.
    Keep both IPPE solutions when in front of the camera, sorted by
    reprojection error. The lowest error alone does not resolve ambiguity.
    """
    success, rotations, translations, _ = cv2.solvePnPGeneric(
        object_points, image_points, camera_matrix, distortion,
        flags=cv2.SOLVEPNP_IPPE,
    )
    if not success:
        return []
    poses = []
    for rotation_vector, translation in zip(rotations, translations):
        rotation, _ = cv2.Rodrigues(rotation_vector)
        camera_points = object_points @ rotation.T + translation.reshape(1, 3)
        if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
            continue
        projected, _ = cv2.projectPoints(
            object_points, rotation_vector, translation, camera_matrix, distortion,
        )
        residual = projected[:, 0, :] - image_points
        error = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        if np.isfinite(error):
            poses.append((rotation, translation, error))
    poses.sort(key=lambda pose: pose[2])
    return poses


def angle_relative_to_zero(
    rotation: NDArray[np.float64], zero_rotation: NDArray[np.float64],
) -> float:
    """Return the board horizontal-axis angle in an upright zero-board frame.

    Both rotations map board coordinates to the same fixed camera frame.
    Reference axes: X right, Y down, Z into the zero board. Positive means
    the right edge rotates toward positive reference Z. Validate this sign
    against the field's known +30 placement before using competition labels.
    Requires a trusted zero pose; does not resolve planar pose ambiguity.
    """
    for matrix in (rotation, zero_rotation):
        if (
            matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-5)
        ):
            raise ValueError("Both inputs must be valid 3x3 rotation matrices.")
    relative = zero_rotation.T @ rotation
    x, z = relative[0, 0], relative[2, 0]
    if np.hypot(x, z) < 1e-8:
        raise ValueError("The board horizontal axis has no horizontal projection.")
    return float(np.rad2deg(np.arctan2(z, x)))


def draw_panel_candidates(
    image: NDArray[np.uint8],
    polygons: tuple[NDArray[np.int32], ...],
    candidates: list[tuple[int, int, int, int]],
) -> NDArray[np.uint8]:
    """Draw the two frame outlines for each candidate, numbered left to right."""
    annotated = image.copy()
    for number, (outer, _, inner, _) in enumerate(candidates, start=1):
        cv2.polylines(
            annotated, [polygons[outer], polygons[inner]], True, (0, 255, 0), 2,
        )
        x, y, _, _ = cv2.boundingRect(polygons[outer])
        cv2.putText(
            annotated, f"candidate {number}", (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), thickness=2,
        )
    return annotated
