import unittest

import cv2
import numpy as np

from cv import detect_colored_square_panels
from cv.camera_detection import color_recognition


class DetectColoredSquarePanelsTests(unittest.TestCase):
    def test_numbers_four_mixed_color_panels_from_left_to_right(self) -> None:
        image = np.zeros((300, 700, 3), dtype=np.uint8)
        panels = [
            ((510, 80), (570, 140), (0, 0, 255), "red"),
            ((60, 80), (120, 140), (255, 0, 0), "blue"),
            ((350, 80), (410, 140), (0, 255, 0), "green"),
            ((190, 80), (250, 140), (0, 0, 255), "red"),
        ]
        for start, end, bgr, _ in panels:
            cv2.rectangle(image, start, end, bgr, thickness=-1)

        detected = detect_colored_square_panels(image, min_area=1_000)

        self.assertEqual([panel.index for panel in detected], [1, 2, 3, 4])
        self.assertEqual([panel.color for panel in detected], ["blue", "red", "green", "red"])
        self.assertEqual([panel.bounding_box[0] for panel in detected], [60, 190, 350, 510])

    def test_excludes_non_square_and_limits_to_four_largest_panels(self) -> None:
        image = np.zeros((300, 800, 3), dtype=np.uint8)
        for x, color in zip((20, 130, 240, 350, 460), ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 0))):
            cv2.rectangle(image, (x, 80), (x + 50, 130), color, thickness=-1)
        cv2.rectangle(image, (600, 80), (720, 120), (255, 0, 0), thickness=-1)

        detected = detect_colored_square_panels(image, min_area=1_000)

        self.assertEqual(len(detected), 4)
        self.assertEqual([panel.index for panel in detected], [1, 2, 3, 4])
        self.assertEqual([panel.bounding_box[0] for panel in detected], [20, 130, 240, 350])

    def test_rejects_non_bgr_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "three-channel BGR"):
            detect_colored_square_panels(np.zeros((100, 100), dtype=np.uint8))

    def test_annotation_draws_without_modifying_camera_frame(self) -> None:
        image = np.zeros((160, 160, 3), dtype=np.uint8)
        cv2.rectangle(image, (40, 40), (100, 100), (0, 0, 255), thickness=-1)

        annotated = color_recognition(image, min_color_area=1_000)

        np.testing.assert_array_equal(image[39, 40], (0, 0, 0))
        self.assertFalse(np.array_equal(annotated, image))


if __name__ == "__main__":
    unittest.main()
