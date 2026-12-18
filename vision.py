"""Object detection and recognition demonstration."""
import argparse
import base64
from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple


class DigitDetector:
    """Recognize separated, bright handwritten digits on a dark background."""

    def __init__(self):
        from sklearn.datasets import load_digits
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        data = load_digits()
        train, test = train_test_split(
            np.arange(len(data.target)), test_size=0.2,
            random_state=42, stratify=data.target)
        self.model = LogisticRegression(max_iter=1000)
        features = [self.feature(img) for img in data.images]
        self.model.fit(np.array(features)[train], data.target[train])
        self.accuracy = self.model.score(
            np.array(features)[test], data.target[test])
        self.test_size = len(test)
        self.samples = data.images[test]
        self.labels = data.target[test]

    @staticmethod
    def feature(image):
        a = np.asarray(image, dtype=float)
        if a.max() == 0:
            return np.zeros(64)
        a = a / a.max()
        y, x = np.where(a > 0.12)
        crop = a[y.min():y.max()+1, x.min():x.max()+1]
        img = Image.fromarray((crop * 255).astype("uint8"))
        img = img.resize((8, 8), Image.Resampling.BILINEAR)
        return np.asarray(img).ravel() / 255.0

    def detect(self, image):
        gray = np.asarray(image.convert("L"))
        mask = gray > 31
        columns = np.flatnonzero(mask.any(axis=0))
        groups = np.split(columns, np.where(np.diff(columns) > 1)[0] + 1)
        results = []
        for group in groups:
            if len(group) < 2:
                continue
            x1, x2 = int(group[0]), int(group[-1]) + 1
            ys = np.flatnonzero(mask[:, x1:x2].any(axis=1))
            if len(ys) < 2:
                continue
            y1, y2 = int(ys[0]), int(ys[-1]) + 1
            probs = self.model.predict_proba(
                [self.feature(gray[y1:y2, x1:x2])])[0]
            i = int(np.argmax(probs))
            results.append(Detection(str(self.model.classes_[i]),
                                     float(probs[i]), (x1,y1,x2,y2)))
        return results


class YoloDetector:
    """Optional photo detector; requires Ultralytics and model weights."""

    def __init__(self, weights, device):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device = device

    def detect(self, image):
        result = self.model.predict(image, conf=0.25,
                                    device=self.device, verbose=False)[0]
        return [
            Detection(result.names[int(c)], float(p),
                      tuple(int(x) for x in b))
            for b, p, c in zip(result.boxes.xyxy.cpu().tolist(),
                               result.boxes.conf.cpu().tolist(),
                               result.boxes.cls.cpu().tolist())
        ]


class Report:
    @staticmethod
    def annotate(image, detections):
        output = image.convert("RGB").copy()
        draw = ImageDraw.Draw(output)
        font = ImageFont.load_default(size=17)
        for d in detections:
            x1, y1, x2, y2 = d.box
            draw.rectangle((x1, y1, x2-1, y2-1),
                           outline="#8fe354", width=3)
            text = f"{d.label}: {d.confidence:.0%}"
            y = max(0, y1 - 23)
            draw.rectangle((x1, y, x1+draw.textlength(text,font=font)+10,
                            y+23), fill="#8fe354")
            draw.text((x1+5, y+2), text, font=font, fill="#142318")
        return output

    @staticmethod
    def data_uri(image):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()).decode()

    @classmethod
    def save(cls, image, detections, destination, mode, source):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        annotated = cls.annotate(image, detections)
        annotated.save(destination / "annotated.png")
        rows = "".join(
            f"<tr><td>{escape(d.label)}</td><td>{d.confidence:.1%}</td>"
            f"<td>{d.box}</td></tr>" for d in detections)
        if not rows:
            rows = '<tr><td colspan="3">No objects detected.</td></tr>'
        html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Vision Lab | Detection result</title><style>
body{{font:18px Arial;background:#101c25;color:#eaf3f6;margin:34px}}
h1{{margin:0 0 7px;font-size:32px}} h2{{font-size:19px;margin:0 0 12px}}
header{{display:flex;justify-content:space-between;align-items:center;
border-bottom:1px solid #536470;padding-bottom:20px}}
strong{{color:#a6ed6e}} .sub{{color:#a7bec9}}
.panes{{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:24px}}
img{{width:100%;display:block;background:#000;border:1px solid #536470}}
table{{border-collapse:collapse;width:100%;margin-top:14px}}
th,td{{text-align:left;padding:10px;border-bottom:1px solid #536470}}
th{{color:#a6ed6e}} footer{{font-size:14px;color:#a7bec9;margin-top:18px}}
</style><header><div><h1>Vision Lab</h1><div class="sub">Object detection and recognition</div></div>
<div><strong>{len(detections)}</strong> detected objects<br>{escape(mode)}</div></header>
<p>Input: {escape(source)}</p><div class="panes">
<section><h2>Original image</h2><img alt="Original" src="{cls.data_uri(image)}"></section>
<section><h2>Detected objects</h2><img alt="Annotated" src="{cls.data_uri(annotated)}"></section></div>
<table><thead><tr><th>Class</th><th>Model confidence</th><th>Box (x1, y1, x2, y2)</th></tr></thead>
<tbody>{rows}</tbody></table><footer>FNU RUCHIKA | Module 8A | Confidence is a model estimate, not a guarantee.</footer></html>"""
        (destination / "report.html").write_text(html, encoding="utf-8")
        # Save a portable visual report directly from the live results.
        height = max(560, 480 + 25 * len(detections))
        canvas = Image.new("RGB", (1140, height), "#101c25")
        pen = ImageDraw.Draw(canvas)
        big = ImageFont.load_default(size=33)
        font = ImageFont.load_default(size=20)
        small = ImageFont.load_default(size=16)
        pen.text((28, 22), "Vision Lab", font=big, fill="white")
        pen.text((28, 67), f"Input: {source} | Mode: {mode}",
                 font=small, fill="#a7bec9")
        pen.text((760, 29), f"{len(detections)} detected objects",
                 font=font, fill="#a6ed6e")
        for x, title, picture in [(28, "Original image", image),
                                  (584, "Detected objects", annotated)]:
            pen.text((x, 103), title, font=font, fill="white")
            panel = picture.copy()
            panel.thumbnail((528, 224))
            canvas.paste(panel, (x, 137))
        pen.line((28, 382, 1112, 382), fill="#526773", width=2)
        pen.text((28, 394), "Class       Confidence       Bounding box",
                 font=font, fill="#a6ed6e")
        for i, d in enumerate(detections):
            pen.text((28, 430+25*i),
                     f"{d.label:12} {d.confidence:9.1%}          {d.box}",
                     font=small, fill="white")
        if not detections:
            pen.text((28, 430), "No objects detected.", font=font,
                     fill="white")
        pen.text((740, height-30), "FNU RUCHIKA | Module 8A",
                 font=small, fill="#a7bec9")
        canvas.save(destination / "visual_report.png")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", default="results/run")
    parser.add_argument("--mode", choices=["digits", "yolo"], default="digits")
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        image = Image.open(args.image).convert("RGB")
        detector = (DigitDetector() if args.mode == "digits" else
                    YoloDetector(args.weights, args.device))
        detections = detector.detect(image)
        Report.save(image, detections, args.out, args.mode, args.image.name)
        print(f"{len(detections)} objects detected")
        for d in detections:
            print(d.label, f"{d.confidence:.1%}", d.box)
        print(f"Report: {args.out}/report.html")
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Detection failed: {error}\n")


if __name__ == "__main__":
    main()
