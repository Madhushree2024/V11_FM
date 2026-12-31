"""Run the adaptive grayscale renderer on cropped strips and verify path clearance."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from counter import Settings, render_scan

ROOT = Path(__file__).resolve().parent
EXPECTED = {"dim-rim-below-bright.png": 25, "dim_rims_next_to_bright.png": 6,
            "tilted-single-rim.png": 3, "terminal-seam.jpg": 15}


def verify(result):
    assert not result["settings"]["binary_mode"] and not result["settings"]["rim_tracing"]
    paths = result["rim_paths"]
    minimum = result["ridge_details"]["min_line_separation"]
    assert len(paths) == result["count"]
    assert all(i in range(1, len(paths) + 1) for i in result["uncertain_rims"])
    clearance = float("inf")
    for i, (upper, lower) in enumerate(zip(paths, paths[1:]), 1):
        x1, y1 = np.asarray(upper).T
        x2, y2 = np.asarray(lower).T
        shared = np.arange(max(x1[0], x2[0]), min(x1[-1], x2[-1]) + 1)
        assert shared.size, f"Paths {i} and {i+1} have no common columns"
        delta = np.interp(shared, x2, y2) - np.interp(shared, x1, y1)
        clearance = min(clearance, float(delta.min()))
        assert delta.min() >= minimum - 1e-6, (i, i+1, delta.min(), minimum)
    return clearance, minimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strips", nargs="*", type=Path)
    parser.add_argument("--separation", type=int, help="Override minimum separation in pixels")
    args = parser.parse_args()
    if args.separation is not None:
        from adaptive_ridges import RIDGE_CONFIG
        RIDGE_CONFIG["min_line_separation"] = args.separation
    paths = args.strips or [ROOT / "tests" / "fixtures" / name for name in EXPECTED]
    for index, path in enumerate(paths, 1):
        image = cv2.imread(str(path))
        if image is None or min(image.shape[:2]) < 22:
            raise ValueError(f"Unreadable or too small: {path}")
        out = ROOT / "verification" / f"{index:02d}-{path.stem}"
        out.mkdir(exist_ok=True, parents=True)
        # Fixtures are strips from a 960px working frame, already cropped.
        result = render_scan(out, [0.], [0.], [True], dict(width=960, height=len(image)),
                             Settings(binary_mode=False), out, path.name, panorama=image, endpoint=0)
        assert (out / "phase.png").is_file()
        actual, minimum = verify(result)
        print(f"{path.name}: {result['count']} lines, ? {result['uncertain_rims']}, "
              f"minimum clearance {actual:g} px (required {minimum})")
        if not args.strips and args.separation is None:
            assert result["count"] == EXPECTED[path.name], path.name


if __name__ == "__main__":
    main()
