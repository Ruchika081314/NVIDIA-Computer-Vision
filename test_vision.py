"""Reproducible evaluation with held-out handwritten digit samples."""
from pathlib import Path
import numpy as np
from PIL import Image
from vision import DigitDetector, Report


def make_scene(detector, digits):
    canvas = Image.new("L", (520, 220), 0)
    for i, digit in enumerate(digits):
        candidates = np.flatnonzero(detector.labels == digit)
        # Select a predetermined held-out sample, never a training sample.
        sample = detector.samples[candidates[0]]
        tile = Image.fromarray((sample / 16 * 255).astype("uint8"))
        tile = tile.resize((112, 112), Image.Resampling.NEAREST)
        canvas.paste(tile, (32 + 162*i, 58))
    return canvas.convert("RGB")


def main():
    detector = DigitDetector()
    print(f"Held-out classification: {detector.accuracy:.2%} "
          f"on {detector.test_size} samples")
    cases = {"single": [7], "multiple": [3, 8, 2], "empty": []}
    for name, expected in cases.items():
        image = make_scene(detector, expected)
        Path("samples").mkdir(exist_ok=True)
        image.save(f"samples/{name}.png")
        actual = detector.detect(image)
        labels = [int(d.label) for d in actual]
        assert labels == expected, (name, expected, labels)
        assert all(0 <= d.confidence <= 1 for d in actual)
        assert all(0 <= d.box[0] < d.box[2] <= image.width
                   and 0 <= d.box[1] < d.box[3] <= image.height
                   for d in actual)
        Report.save(image, actual, f"results/{name}",
                    "digits / CPU", f"{name}.png")
        print(f"PASS {name}: expected {expected}; actual {labels}")


if __name__ == "__main__":
    main()
