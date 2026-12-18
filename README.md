# NVIDIA Computer Vision: Object Detection and Recognition
FNU RUCHIKA | Module 8A Final Project Part III

Vision Lab demonstrates localization and classification with a small CPU-based
handwritten digit detector. A separate optional YOLO backend supports general
photographs and can select an NVIDIA CUDA device (device 0), when compatible
software and hardware are installed.

## Run
Install Python 3.10+ and open a terminal in this folder.
    python -m pip install -r requirements.txt
    python test_vision.py
    python vision.py samples/multiple.png --out results/my_run
Open results/my_run/report.html in your browser. The report shows the original
image, annotated bounding boxes, labels, confidence scores, and coordinates.
The CLI also prints the results. Input mode defaults to digits. Use bright,
separated handwritten digits on a black background; overlapping objects,
natural photos and arbitrary handwriting are outside the tested scope.

Optional general photographs (not tested here):
    python -m pip install ultralytics
    python vision.py photo.jpg --mode yolo --device cpu --out results/photo
A compatible NVIDIA CUDA/PyTorch installation can use --device 0. The YOLO
weights may download on first run unless a local weights path is supplied with
--weights. No NVIDIA GPU, TensorRT or installed YOLO weights were available in
the testing environment. GPU acceleration and YOLO results are unverified.

## Tests
The classifier uses 1,437 training examples and 360 held-out examples from
scikit-learn's digits dataset, with a deterministic stratified split (seed 42).
Digit features are cropped and resized to 8x8, then logistic regression
estimates the class. Blank columns separate objects; their bright pixels
determine bounding rectangles. Confidence is a model probability estimate.
The three sample scenes use held-out data, and the test asserts labels,
coordinate bounds and score bounds. See results/test_log.txt and the real
browser captures in each sample's results folder. Classification accuracy is
not detection mAP and the three scenes are not general real-world validation.

## References
NVIDIA TensorRT: https://developer.nvidia.com/tensorrt
scikit-learn digits: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
Ultralytics predict: https://docs.ultralytics.com/modes/predict/
# NVIDIA-Computer-Vision
