"""Save intermediate detection images without opening a camera."""

import argparse
from pathlib import Path

import cv2

from . import angle_detection as geometry
from .angle_system import AngleConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_path")
    parser.add_argument("--output-dir", default="debug-output")
    args = parser.parse_args()
    image = cv2.imread(args.image_path)
    if image is None:
        parser.error(f"Unable to read image: {args.image_path}")
    config = AngleConfig()
    gray = geometry.to_grayscale(image)
    binary = geometry.to_binary(gray, config.threshold)
    contours, hierarchy = geometry.find_contours(binary)
    polygons = geometry.approximate_contours(contours, config.epsilon_ratio)
    groups = geometry.find_panel_candidates(polygons, hierarchy, config.min_area, config.min_outer_area)
    accepted = geometry.filter_panel_geometry(polygons, groups)
    previews = {
        "original": image, "gray": gray, "binary": binary,
        "contours": geometry.draw_contours(image, contours),
        "vertices": geometry.draw_polygon_vertices(image, polygons),
        "candidates": geometry.draw_panel_candidates(image, polygons, accepted),
    }
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, preview in previews.items():
        path = directory / f"{name}.png"
        if not cv2.imwrite(str(path), preview):
            raise RuntimeError(f"Unable to write image: {path}")
    print(f"Contours: {len(contours)}; nested candidates: {len(groups)}; accepted: {len(accepted)}")
    print(f"Intermediate images saved to {directory}")


if __name__ == "__main__":
    main()
