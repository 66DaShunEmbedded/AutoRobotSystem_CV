import cv2
import numpy as np
import time


def _find_marker_points(frame: np.ndarray) -> np.ndarray | None:
    """Locate the outer quadrilateral of the marker's nested rectangular borders."""
    if frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 13, 31)
    result = detect_target_8_vertices(binary)
    return result

def detect_target_8_vertices(binary_img):
    contours, hierarchy = cv2.findContours(binary_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]

    for i, cnt0 in enumerate(contours):
        area0 = cv2.contourArea(cnt0)
        if area0 < 100:  # Skip too small contours
            continue
        approx0 = cv2.approxPolyDP(cnt0, 0.04 * cv2.arcLength(cnt0, True), True)
        if not (len(approx0) == 4 and cv2.isContourConvex(approx0)):
            continue

        for l1_idx, area1, approx1 in get_valid_quad_children(i, contours, hierarchy, area0 * 0.2):
            for l2_idx, area2, _ in get_valid_quad_children(l1_idx, contours, hierarchy, area1 * 0.2):
                for l3_idx, _, approx3 in get_valid_quad_children(l2_idx, contours, hierarchy, area2 * 0.15):
                    pts_out = refine_quad_by_line_fitting(contours[l1_idx], approx1)       
                    pts_in  = refine_quad_by_line_fitting(contours[l3_idx], approx3)  # 4x2: P4~P7

                    return np.vstack((pts_out, pts_in)).astype(np.float32)
    return None

def get_line_intersection(line1, line2):
  vx1, vy1, x0_1, y0_1 = np.array(line1).flatten()
  vx2, vy2, x0_2, y0_2 = np.array(line2).flatten()

  A1 = -vy1
  B1 = vx1
  C1 = A1 * x0_1 + B1 * y0_1

  A2 = -vy2
  B2 = vx2
  C2 = A2 * x0_2 + B2 * y0_2

  M = np.array([[A1, B1], [A2, B2]])
  v = np.array([C1, C2])

  # 计算行列式，判断是否平行
  det = np.linalg.det(M)  # 或用 np.linalg.det(M)
  if np.isclose(det, 0):
    return None  # 直线平行或重合，无唯一交点

  # 使用 NumPy 求解线性方程组
  intersection = np.linalg.solve(M, v)
  return intersection

def sort_quad_clockwise(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    rect[0] = pts[np.argmin(s)]     # TL
    rect[2] = pts[np.argmax(s)]     # BR
    rect[1] = pts[np.argmin(diff)]  # TR
    rect[3] = pts[np.argmax(diff)]  # BL
    return rect

def refine_quad_by_line_fitting(contour, approx):
    pts = contour.reshape(-1, 2)
    rough_quad = approx.reshape(4, 2)

    delta = pts[:, None, :] - rough_quad[None, :, :]
    distances = np.sum(np.abs(delta), axis=2)
    idxs = np.sort(np.argmin(distances, axis=0))

    lines = []
    for i in range(4):
        idx_start, idx_end = idxs[i], idxs[(i + 1) % 4]
        edge_pts = pts[idx_start:idx_end] if idx_end > idx_start else np.vstack((pts[idx_start:], pts[:idx_end]))

        # 剔除两端各 20% 的二值化圆角像素，只用中间 60% 笔直段拟合
        m = len(edge_pts)
        if m >= 5:
            trim = max(1, int(0.2 * m))
            edge_pts = edge_pts[trim : m - trim]

        line = cv2.fitLine(edge_pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
        lines.append(line)

    corners = [get_line_intersection(lines[i], lines[(i + 1) % 4]) for i in range(4)]
    if any(pt is None for pt in corners):
        return sort_quad_clockwise(rough_quad.astype(np.float32))
    return sort_quad_clockwise(np.array(corners))


def get_valid_quad_children(parent_idx, contours, hierarchy, min_area):
    valid = []
    c = hierarchy[parent_idx][2]  # First_Child
    while c != -1:
        area = cv2.contourArea(contours[c])
        if area >= min_area:
            approx = cv2.approxPolyDP(contours[c], 0.03 * cv2.arcLength(contours[c], True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                valid.append((c, area, approx))
        c = hierarchy[c][0]       # Next sibling (关键：防止被 ID 474 这类噪点挡住)
    valid.sort(key=lambda x: x[1], reverse=True)
    
    return valid


def detect_angle_and_distance(frame_or_points: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = {
        "detected": False,
        "image_points": None,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "distance": 0.0,
    }
    if frame_or_points is None:
        return result

    # points = np.asarray(frame_or_points, dtype=np.float32)
    if frame_or_points.ndim == 2 and frame_or_points.shape == (4, 2):
        image_points = frame_or_points
    else:
        image_points = _find_marker_points(frame_or_points)
    if image_points is None:
        return result

    f = 1000.0
    camera_matrix = np.array(
        [[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float32)

    object_points = np.array(
        [
            [-70, -50, 0.0],
            [70, -50, 0.0],
            [70, 50, 0.0],
            [-70, 50, 0.0],
            [-50, -25, 0.0],
            [30, -25, 0.0],
            [30, 25, 0.0],
            [-50, 25, 0.0],
        ],
        dtype=np.float32,
    )
    success, rvecs, tvecs = cv2.solvePnP(
        object_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return result
    rvec, tvec = rvecs, tvecs

    rotation_matrix, _ = cv2.Rodrigues(rvec)
    yaw_radians = np.arctan2(rotation_matrix[0, 2], rotation_matrix[2, 2])
    pitch_radians = np.arctan2(
        -rotation_matrix[1, 2],
        np.sqrt(rotation_matrix[0, 2] ** 2 + rotation_matrix[2, 2] ** 2),
    )
    roll_radians = np.arctan2(rotation_matrix[1, 0], rotation_matrix[1, 1])
    result.update(
        {
            "detected": True,
            "image_points": image_points,
            "yaw": float(np.degrees(yaw_radians)),
            "pitch": float(np.degrees(pitch_radians)),
            "roll": float(np.degrees(roll_radians)),
            "distance": float(tvec[2][0]),
        }
    )
    return result
