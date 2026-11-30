import cv2
import numpy as np


def _find_marker_points(frame: np.ndarray):
    if frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.41, fy=1.41, interpolation=cv2.INTER_LINEAR)

    gamma = 6
    table = np.array(
        [((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]
    ).astype("uint8")
    darkened = cv2.LUT(gray, table)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    result = clahe.apply(darkened)

    blurred = cv2.GaussianBlur(result, (3, 3), 0)
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 13, -7)
    # binary = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # cv2.imshow("test1", binary)
    # cv2.waitKey(1)
    # cv2.imshow("test2", darkened)
    # cv2.waitKey(1)

    result = detect_target_8_vertices(binary)

    return result

def line_intersection(p11, p12, p21, p22):
    x1, y1 = p11
    x2, y2 = p12
    x3, y3 = p21
    x4, y4 = p22

    a1, b1 = y2 - y1, x1 - x2
    c1 = a1 * x1 + b1 * y1

    a2, b2 = y4 - y3, x3 - x4
    c2 = a2 * x3 + b2 * y3

    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None

    x = (b2 * c1 - b1 * c2) / det
    y = (a1 * c2 - a2 * c1) / det
    return [x, y]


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

  det = np.linalg.det(M)  
  if np.isclose(det, 0):
    return None  

  intersection = np.linalg.solve(M, v)
  return intersection

def get_accurate_corners(cnt, _):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for epsilon in np.linspace(0.005 * peri, 0.1 * peri, 50):
        candidate = cv2.approxPolyDP(hull, epsilon, True)
        if len(candidate) == 4:
            approx = candidate
            break
    else:
        approx = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.int32).reshape(-1, 1, 2)

    

    # pts = approx.reshape(-1, 2)
    # edges = []
    # for i in range(len(pts)):
    #     pt0 = pts[i]
    #     pt1 = pts[(i + 1) % len(pts)]

    #     length = np.linalg.norm(pt0 - pt1)
    #     edges.append([pt0, pt1, length])

    # min_length = sorted(edges, key=lambda x: x[2], reverse=True)[:4][3][2]
    # edges = [e for e in edges if e[2] >= min_length]
    # intersections = []
    # for i in range(len(edges)):
    #     pt = line_intersection(edges[i][0], edges[i][1], edges[(i + 1) % len(edges)][0], edges[(i + 1) % len(edges)][1])
    #     if pt is not None:
    #         intersections.append(pt)

    # intersections = np.array(intersections, dtype=np.int32)
    cnt0 = cnt.reshape(-1, 2)
    if cv2.contourArea(cnt, True) < 0:
        cnt0 = cnt0[::-1]
    pts = cnt0.reshape(-1, 2)
    rough_quad = approx.reshape(4, 2)

    delta = pts[:, None, :] - rough_quad[None, :, :]
    distances = np.sum(np.abs(delta), axis=2)
    idxs = np.sort(np.argmin(distances, axis=0))

    lines = []
    for i in range(min(len(idxs), 4)):
        idx_start, idx_end = idxs[i], idxs[(i + 1) % min(len(idxs), 4)]
        edge_pts = pts[idx_start:idx_end] if idx_end > idx_start else np.vstack((pts[idx_start:], pts[:idx_end]))

        line = cv2.fitLine(edge_pts.astype(np.float32), cv2.DIST_LABEL_PIXEL, 0, 0.01, 0.01)
        lines.append(line)

    corners = [get_line_intersection(lines[i], lines[(i + 1) % min(len(lines), 4)]) for i in range(min(len(lines), 4))]
    if any(pt is None for pt in corners):
        return sort_quad_clockwise(rough_quad.astype(np.float32))
    return sort_quad_clockwise(np.array(corners))

    # pts_out = sort_quad_clockwise(approx.reshape(4, 2))
    # index_tl = np.argmin(np.sum((cnt0 - pts_out[0]) ** 2, axis=1))
    # cnt0 = np.roll(cnt0, -index_tl, axis=0)
    # index_tr = np.argmin(np.sum((cnt0 - pts_out[1]) ** 2, axis=1))
    # index_br = np.argmin(np.sum((cnt0 - pts_out[2]) ** 2, axis=1))
    # index_bl = np.argmin(np.sum((cnt0 - pts_out[3]) ** 2, axis=1))

    # raw_edges = [
    #     cnt0[index_bl:],        
    #     cnt0[0:index_tr + 1],       
    #     cnt0[index_tr:index_br + 1],  
    #     cnt0[index_br:index_bl + 1],  
    # ]

    # lines = []
    # for edge in raw_edges:
    #     m = len(edge)
    #     if m == 0:
    #         continue
    #     if m >= 6:
    #         trim = 1 if m < 12 else max(1, int(m * 0.15))
    #         clean_edge = edge[trim : m - trim]
    #     else:
    #         clean_edge = edge

    #     line = cv2.fitLine(clean_edge.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    #     lines.append(line.flatten())

    # intersections = []
    # for i in range(4):
    #     line1 = lines[i]
    #     line2 = lines[(i + 1) % 4]
    #     vx1, vy1, x01, y01 = line1
    #     vx2, vy2, x02, y02 = line2
    #     A = np.array([[vx1, -vx2], [vy1, -vy2]])
    #     b = np.array([x02 - x01, y02 - y01])
    #     t = np.linalg.lstsq(A, b, rcond=None)[0][0]
    #     intersection = np.array([x01 + t * vx1, y01 + t * vy1])
    #     intersections.append(intersection)
    # pts_out = sort_quad_clockwise(np.array(intersections))

    # return pts_out

def detect_target_8_vertices(edges):
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]

    for i, cnt0 in enumerate(contours):
        area0 = cv2.contourArea(cnt0)
        if area0 < 300:
            continue
        hull = cv2.convexHull(contours[i])
        approx0 = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
        if len(approx0) != 4 or not cv2.isContourConvex(approx0):
            continue

        child_list = get_valid_quad_children(i, contours, hierarchy, area0 * 0.1, area0 * 0.99)
        
        if len(child_list) == 3:
            pts_out = get_accurate_corners(cnt0, approx0)
            pts_out1 = get_accurate_corners(child_list[0][2], child_list[0][3])
            pts_in = get_accurate_corners(child_list[1][2], child_list[1][3])
            pts_in1 = get_accurate_corners(child_list[2][2], child_list[2][3])
            yield np.vstack(((pts_out) / 1, (pts_in) / 1)).astype(np.float32)
        
    return None


def sort_quad_clockwise(pts):
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    rect[0] = pts[np.argmin(s)]     # TL
    rect[2] = pts[np.argmax(s)]     # BR
    rect[1] = pts[np.argmin(diff)]  # TR
    rect[3] = pts[np.argmax(diff)]  # BL
    return rect

def get_valid_quad_children(parent_idx, contours, hierarchy, min_area, max_area):
    valid = []
    c = hierarchy[parent_idx][2]
    while c != -1:
        area = cv2.contourArea(contours[c])
        if max_area >= area >= min_area:
            hull = cv2.convexHull(contours[c])
            approx = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                valid.append((c, area, contours[c], approx))
                min_area = area * 0.1
                max_area = area * 0.9
                c = hierarchy[c][2] if hierarchy[c][2] != -1 else hierarchy[c][0]
            else:
                c = hierarchy[c][0]     
        elif area > max_area:
            c = hierarchy[c][2]     
        else:
            c = hierarchy[c][0]
                
    valid.sort(key=lambda x: x[1], reverse=True)
    
    return valid

rvecs = [None] * 4
tvecs = [None] * 4

def detect_angle_and_distance(frame_or_points: np.ndarray):
    global _filtered_yaw, rvecs, tvecs
    results = []
    if frame_or_points is None:
        return result

    image_points = _find_marker_points(frame_or_points)
    if image_points is None:
        return results

    camera_matrix = np.array(
         [[1616.68599, 0.0, 286.855208],
          [0.0, 1610.68059, 86.9824119],
          [0.0, 0.0, 1.0]],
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
    image_points = sorted(image_points, key=lambda x: x[0][0])
    for index, image_point in enumerate(image_points):
        if index > 3:
            break
        useExtrinsicGuess = True
        if rvecs[index] is None or tvecs[index] is None:
            useExtrinsicGuess = False
        success, rvec, tvec = cv2.solvePnP(
            object_points, image_point, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP
        )
        if not success:
            return results

        rvecs[index] = rvec
        tvecs[index] = tvec

        rotation_matrix, _ = cv2.Rodrigues(rvec)
        yaw_radians = np.arctan2(rotation_matrix[0, 2], rotation_matrix[2, 2])
        yaw = float(np.degrees(yaw_radians))
        
        results.append(
            {
                "detected": True,
                "image_points": image_point / 1.41,
                "yaw": yaw
            }
        )
    return results
