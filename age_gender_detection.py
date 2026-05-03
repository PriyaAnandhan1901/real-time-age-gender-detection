import cv2
import numpy as np

# ─── Model Configuration ────────────────────────────────────────────────────
# Download these model files and place them in the same folder as this script
# Face detection model
FACE_PROTO  = "models/opencv_face_detector.pbtxt"
FACE_MODEL  = "models/opencv_face_detector_uint8.pb"
# Age model
AGE_PROTO   = "models/age_deploy.prototxt"
AGE_MODEL   = "models/age_net.caffemodel"
# Gender model
GENDER_PROTO  = "models/gender_deploy.prototxt"
GENDER_MODEL  = "models/gender_net.caffemodel"

AGE_BUCKETS = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)"
]
GENDER_LIST = ["Male", "Female"]

MODEL_MEAN  = (78.4263377603, 87.7689143744, 114.895847746)
CONF_THRESH = 0.7   # minimum confidence for face detection


def load_models():
    """Load all pretrained models."""
    face_net   = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    age_net    = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
    gender_net = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)
    return face_net, age_net, gender_net


def detect_faces(frame, face_net):
    """Detect faces in a frame and return bounding boxes."""
    h, w = frame.shape[:2]
    blob  = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), MODEL_MEAN,
                                  swapRB=False, crop=False)
    face_net.setInput(blob)
    detections = face_net.forward()

    face_boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > CONF_THRESH:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            face_boxes.append((x1, y1, x2, y2))
    return face_boxes


def predict_age_gender(face_img, age_net, gender_net):
    """Predict age bucket and gender for a cropped face image."""
    blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227),
                                 MODEL_MEAN, swapRB=False)
    # Gender
    gender_net.setInput(blob)
    gender_preds = gender_net.forward()
    gender       = GENDER_LIST[gender_preds[0].argmax()]
    gender_conf  = gender_preds[0].max() * 100

    # Age
    age_net.setInput(blob)
    age_preds = age_net.forward()
    age       = AGE_BUCKETS[age_preds[0].argmax()]

    return gender, gender_conf, age


def draw_label(frame, text, x1, y1, color=(0, 255, 0)):
    """Draw a filled rectangle label above a bounding box."""
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness  = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, text, (x1 + 3, y1 - 5),
                font, font_scale, (0, 0, 0), thickness)


def run_webcam():
    """Run real-time age and gender detection on webcam feed."""
    print("[INFO] Loading models ...")
    face_net, age_net, gender_net = load_models()
    print("[INFO] Models loaded. Press 'q' to quit.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_copy = frame.copy()
        face_boxes = detect_faces(frame, face_net)

        if not face_boxes:
            cv2.putText(frame_copy, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            for (x1, y1, x2, y2) in face_boxes:
                # Add padding around face
                pad = 20
                fh, fw = frame.shape[:2]
                x1p = max(0, x1 - pad)
                y1p = max(0, y1 - pad)
                x2p = min(fw, x2 + pad)
                y2p = min(fh, y2 + pad)

                face_img = frame[y1p:y2p, x1p:x2p]
                if face_img.size == 0:
                    continue

                gender, gender_conf, age = predict_age_gender(
                    face_img, age_net, gender_net)

                label = f"{gender} ({gender_conf:.0f}%)  Age: {age}"
                color = (255, 100, 0) if gender == "Male" else (180, 0, 255)

                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)
                draw_label(frame_copy, label, x1, y1, color)

        # FPS counter
        cv2.imshow("Real-Time Age & Gender Detection  |  Press q to quit",
                   frame_copy)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stream ended.")


if __name__ == "__main__":
    run_webcam()
