import cv2
import glob
import numpy as np


dimention = (9, 6)
size = 22.5

objp = np.zeros((dimention[0] * dimention[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:dimention[0], 0:dimention[1]].T.reshape(-1, 2) * size

obj_points = []
img_points = []
img_shape = None

for fname in glob.glob('src/cv/img/*.jpg'):
    img = cv2.imread(fname)
    if img_shape is None:
        img_shape = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, dimention, None)
    if ret:
        obj_points.append(objp)
        img_points.append(corners)

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, img_shape[::-1], None, None
)

print("Camera matrix:\n", camera_matrix)