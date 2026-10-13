"""Synthetic and mocked integration checks; no camera hardware required."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cv import angle_detection as geometry
from cv.angle_system import AngleConfig, AngleDetector, annotate_angles
from cv import camera_detection
from cv.calibrate_camera import calibrate_intrinsics


def make_frame():
    width, height, scale = 1280, 720, 4
    k = geometry.make_simulated_camera_matrix(width, height)
    image = np.full((height * scale, width * scale, 3), 120, np.uint8)
    for offset, angle in zip((-360, -120, 120, 360), (0, 30, -30, 0)):
        rotation = np.float64([0, -np.deg2rad(angle), 0])
        translation = np.float64([offset, 0, 4000])
        for cx, w, h, value in ((0, 160, 160, 0), (0, 140, 100, 255),
                               (0, 120, 80, 0), (-10, 80, 50, 255), (-10, 60, 30, 0)):
            obj = np.float32([[cx-w/2, -h/2, 0], [cx+w/2, -h/2, 0],
                              [cx+w/2, h/2, 0], [cx-w/2, h/2, 0]])
            projected, _ = cv2.projectPoints(obj, rotation, translation, k, None)
            cv2.fillConvexPoly(image, np.rint(projected[:, 0] * scale).astype(np.int32),
                              (value, value, value), cv2.LINE_AA)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


class AngleSystemTests(unittest.TestCase):
    def setUp(self):
        self.frame = make_frame()

    def single_frame(self):
        full = AngleDetector().detect_angles(self.frame)
        x, y, w, h = full[0].bounding_box
        image = np.full_like(self.frame, 120)
        image[y-3:y+h+3, x-3:x+w+3] = self.frame[y-3:y+h+3, x-3:x+w+3]
        return image

    def test_single_panel_without_slot_initialization(self):
        detector = AngleDetector(single_panel=True)
        result = detector.detect_angles(self.single_frame())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].status, "uncalibrated")
        self.assertEqual(len(result[0].image_points), 8)
        self.assertIsNone(detector.centers)
        moved = detector.detect_angles(np.roll(self.single_frame(), 200, axis=1))
        self.assertEqual(moved[0].status, "uncalibrated")
        self.assertGreater(moved[0].bounding_box[0], result[0].bounding_box[0])
        missing = detector.detect_angles(np.zeros_like(self.frame))
        self.assertEqual(missing[0].status, "missing")
        self.assertEqual(missing[0].image_points, [])

    def test_single_panel_rejects_multiple_candidates(self):
        result = AngleDetector(single_panel=True).detect_angles(self.frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].status, "multiple_candidates")
        self.assertIsNone(result[0].angle_deg)

    def test_single_panel_computes_pose_alternatives(self):
        result = AngleDetector(AngleConfig(simulated_fov=55), single_panel=True).detect_angles(self.single_frame())
        self.assertEqual(len(result[0].alternatives), 2)
        self.assertEqual(result[0].status, "ambiguous")
        self.assertIsNone(result[0].angle_deg)

    def test_single_panel_camera_entry(self):
        frame = self.single_frame()
        class FakeCamera:
            released = False
            def isOpened(self): return True
            def read(self): return True, frame
            def release(self): self.released = True
        camera = FakeCamera()
        with patch.object(sys, "argv", ["cv", "--single-panel"]), patch.object(cv2, "VideoCapture", return_value=camera), \
                patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", return_value=ord('q')), \
                patch.object(cv2, "destroyAllWindows"), \
                patch.object(camera_detection, "annotate_angles", wraps=annotate_angles) as display, \
                redirect_stdout(io.StringIO()):
            camera_detection.main()
        self.assertTrue(camera.released)
        self.assertEqual(len(display.call_args.args[1]), 1)
        self.assertEqual(display.call_args.args[1][0].status, "uncalibrated")

    def test_missing_panel_preserves_other_slot_numbers(self):
        detector = AngleDetector()
        full = detector.detect_angles(self.frame)
        self.assertEqual([p.status for p in full], ["uncalibrated"] * 4)
        image = self.frame.copy()
        x, y, w, h = full[1].bounding_box
        image[y-3:y+h+3, x-3:x+w+3] = 120
        partial = detector.detect_angles(image)
        self.assertEqual([p.index for p in partial], [1, 2, 3, 4])
        self.assertEqual(partial[1].status, "missing")
        for i in (0, 2, 3):
            self.assertEqual(partial[i].bounding_box, full[i].bounding_box)
        self.assertTrue(all(p.status == "missing" for p in detector.detect_angles(np.zeros_like(image))))

    def test_initialization_requires_four_or_configured_slots(self):
        result = AngleDetector().detect_angles(np.zeros_like(self.frame))
        self.assertTrue(all(p.status == "waiting_for_four_slots" for p in result))

    def test_duplicate_slot_does_not_publish_angle(self):
        detector = AngleDetector()
        full = detector.detect_angles(self.frame)
        x, y, w, h = full[0].bounding_box
        patch_image = self.frame[y-2:y+h+2, x-2:x+w+2].copy()
        image = self.frame.copy()
        image[y-2:y+h+2, x-2:x+w+2] = 120
        for shift in (-25, 25):
            image[y-2:y+h+2, x-2+shift:x+w+2+shift] = patch_image
        result = detector.detect_angles(image)
        self.assertEqual(result[0].status, "slot_conflict")
        self.assertIsNone(result[0].angle_deg)

    def test_zero_reference_cancels_camera_tilt(self):
        reference, _ = cv2.Rodrigues(np.float64([.35, .12, -.18]))
        for angle in (-30, 0, 30):
            local, _ = cv2.Rodrigues(np.float64([0, -np.deg2rad(angle), 0]))
            self.assertAlmostEqual(geometry.angle_relative_to_zero(reference @ local, reference), angle)

    def test_ambiguous_poses_never_publish_angle(self):
        detector = AngleDetector(AngleConfig(simulated_fov=55, rule_sign=1))
        close = [(np.eye(3), np.float64([[0], [0], [4000]]), .1),
                 (np.eye(3), np.float64([[0], [0], [4000]]), .11)]
        with patch.object(geometry, "estimate_panel_poses", return_value=close):
            result = detector.detect_angles(self.frame)
        self.assertTrue(all(p.status == "ambiguous" and p.angle_deg is None for p in result))

    def test_reference_and_sign_are_required(self):
        k = geometry.make_simulated_camera_matrix(1280, 720)
        cfg = AngleConfig(camera_matrix=k, image_size=(1280, 720))
        detector = AngleDetector(cfg)
        clean = [(np.eye(3), np.float64([[0], [0], [4000]]), .1),
                 (np.eye(3), np.float64([[0], [0], [4000]]), .5)]
        with patch.object(geometry, "estimate_panel_poses", return_value=clean):
            self.assertTrue(all(p.status == "no_zero_reference" for p in detector.detect_angles(self.frame)))
            cfg.zero_rotation = np.eye(3)
            self.assertTrue(all(p.status == "sign_unconfirmed" for p in detector.detect_angles(self.frame)))
            cfg.rule_sign = 1
            self.assertTrue(all(p.status == "ok" and p.angle_class == 0 for p in detector.detect_angles(self.frame)))

    def test_simulation_never_reports_real_ok(self):
        detector = AngleDetector(AngleConfig(simulated_fov=55, rule_sign=1))
        result = detector.detect_angles(self.frame)
        self.assertTrue(all(p.status != "ok" for p in result))
        original = self.frame.copy()
        annotate_angles(self.frame, result)
        np.testing.assert_array_equal(self.frame, original)

    def test_config_size_and_invalid_data(self):
        with self.assertRaises(ValueError):
            AngleDetector(AngleConfig(camera_matrix=np.eye(3), image_size=(640, 360))).detect_angles(self.frame)
        with self.assertRaises(ValueError):
            AngleDetector(AngleConfig(zero_rotation=np.zeros((3, 3))))
        with self.assertRaises(ValueError):
            AngleDetector().detect_angles(np.zeros((10, 10), np.uint8))

    def test_camera_loop_releases_device(self):
        class FakeCamera:
            released = False
            def isOpened(self): return True
            def read(self): return True, make_frame()
            def release(self): self.released = True
        camera = FakeCamera()
        with patch.object(sys, "argv", ["cv"]), patch.object(cv2, "VideoCapture", return_value=camera), \
                patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", return_value=ord('q')), \
                patch.object(cv2, "destroyAllWindows"), redirect_stdout(io.StringIO()):
            camera_detection.main()
        self.assertTrue(camera.released)

    def test_no_calibration_without_usable_views(self):
        with self.assertRaises(ValueError):
            calibrate_intrinsics([], 9, 6, 20)

    def test_config_loader_rejects_typos_but_keeps_calibration_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"threshold": 127, "note": "calibration metadata"}))
            self.assertEqual(AngleConfig.load(str(path)).threshold, 127)
            path.write_text(json.dumps({"threshhold": 180}))
            with self.assertRaisesRegex(ValueError, "threshhold"):
                AngleConfig.load(str(path))
            path.write_text("[]")
            with self.assertRaises(ValueError):
                AngleConfig.load(str(path))

    def test_empty_frame_is_rejected_before_opencv(self):
        with self.assertRaises(ValueError):
            AngleDetector().detect_angles(np.zeros((0, 0, 3), np.uint8))

    def test_capture_saves_raw_pixels_and_matching_result(self):
        frame = self.single_frame()
        class FakeCamera:
            released = False
            def isOpened(self): return True
            def read(self): return True, frame
            def release(self): self.released = True
        camera = FakeCamera()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, "argv", ["cv", "--single-panel", "--capture-dir", directory]), \
                    patch.object(cv2, "VideoCapture", return_value=camera), patch.object(cv2, "imshow"), \
                    patch.object(cv2, "waitKey", side_effect=[ord('s'), ord('q')]), \
                    patch.object(cv2, "destroyAllWindows"), redirect_stdout(io.StringIO()):
                camera_detection.main()
            path = next(Path(directory).glob("*.png"))
            np.testing.assert_array_equal(cv2.imread(str(path)), frame)
            record = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(record["frame_size"], [1280, 720])
            self.assertEqual(record["results"][0]["status"], "uncalibrated")
            self.assertEqual(len(record["results"][0]["image_points"]), 8)
            self.assertTrue(record["single_panel"])
        self.assertTrue(camera.released)

    def test_color_mode_rejects_angle_config_before_camera_open(self):
        with patch.object(sys, "argv", ["cv", "--mode", "color", "--simulate-camera"]), \
                patch.object(cv2, "VideoCapture") as capture, redirect_stdout(io.StringIO()), \
                patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                camera_detection.main()
        self.assertEqual(error.exception.code, 2)
        capture.assert_not_called()


if __name__ == "__main__":
    unittest.main()
