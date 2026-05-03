"""
Run this script once to download all required pretrained model files.
Usage: python download_models.py
"""

import urllib.request
import os

os.makedirs("models", exist_ok=True)

MODELS = {
    "models/opencv_face_detector.pbtxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.pbtxt"
    ),
    "models/opencv_face_detector_uint8.pb": (
        "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/opencv_face_detector_uint8.pb"
    ),
    "models/age_deploy.prototxt": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_gender_estimation/age_deploy.prototxt"
    ),
    "models/age_net.caffemodel": (
        "https://drive.google.com/uc?export=download&id=1kiusFljZc9QfcIYdU2s7xrtWHTraHwmW"
    ),
    "models/gender_deploy.prototxt": (
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_gender_estimation/gender_deploy.prototxt"
    ),
    "models/gender_net.caffemodel": (
        "https://drive.google.com/uc?export=download&id=1W_moLzMlGiELyPxWiYQJ9KFaXroQ_NFQ"
    ),
}

for path, url in MODELS.items():
    if os.path.exists(path):
        print(f"[SKIP] {path} already exists.")
        continue
    print(f"[DOWNLOADING] {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
        print(f"[DONE] {path}")
    except Exception as e:
        print(f"[ERROR] Could not download {path}: {e}")
        print(f"        Please download manually from: {url}")

print("\nAll models ready. Run: python age_gender_detection.py")
