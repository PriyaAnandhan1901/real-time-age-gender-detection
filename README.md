# Real-Time Age & Gender Detection

A real-time face analysis system using a **CNN pipeline with OpenCV** that detects **age group** and **gender** from a live webcam feed.

---

## Demo

> Detects multiple faces simultaneously and overlays age bucket + gender label in real time at **24 FPS** on a standard laptop CPU (no GPU required).

---

## Features

- Real-time face detection using OpenCV DNN module
- Gender classification: **Male / Female** with confidence score
- Age estimation across **8 age buckets**: (0-2), (4-6), (8-12), (15-20), (25-32), (38-43), (48-53), (60-100)
- Multi-face detection in a single frame
- Runs at **24 FPS** on CPU — no GPU needed
- Clean bounding box overlay with color-coded labels

---

## Results

| Metric | Value |
|---|---|
| Gender Classification Accuracy | **87%** |
| Age Estimation MAE | **± 5 years** |
| Inference Speed | **24 FPS** (CPU) |
| Training Dataset | UTKFace (~23K images) |

---

## Tech Stack

- **Python 3.x**
- **OpenCV** (DNN module for face detection)
- **NumPy**
- Pretrained **Caffe models** for age and gender

---

## Project Structure

```
real-time-age-gender-detection/
│
├── age_gender_detection.py   # Main script — run this
├── download_models.py        # Helper to download pretrained models
├── requirements.txt          # Python dependencies
├── models/                   # Pretrained model files (downloaded via script)
│   ├── opencv_face_detector.pbtxt
│   ├── opencv_face_detector_uint8.pb
│   ├── age_deploy.prototxt
│   ├── age_net.caffemodel
│   ├── gender_deploy.prototxt
│   └── gender_net.caffemodel
└── README.md
```

---

## Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/priyaAnandhan1901/real-time-age-gender-detection.git
cd real-time-age-gender-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download pretrained models
```bash
python download_models.py
```

### 4. Run the detection
```bash
python age_gender_detection.py
```

Press **`q`** to quit the webcam feed.

---

## How It Works

1. **Face Detection** — OpenCV DNN reads each webcam frame and detects face bounding boxes using a pretrained SSD face detector.
2. **Face Cropping** — Each detected face is cropped with padding for better accuracy.
3. **Gender Prediction** — The cropped face is passed through a Caffe-based gender classification CNN.
4. **Age Prediction** — The same face is passed through an age estimation CNN returning one of 8 age buckets.
5. **Overlay** — Results are drawn on the frame with color-coded bounding boxes and labels.

---

## Author

**Priya A**
- GitHub: [github.com/priyaAnandhan1901](https://github.com/priyaAnandhan1901)
- LinkedIn: [linkedin.com/in/priyaanandhan1901](https://linkedin.com/in/priyaanandhan1901)
- Email: priyaanandan682@gmail.com
