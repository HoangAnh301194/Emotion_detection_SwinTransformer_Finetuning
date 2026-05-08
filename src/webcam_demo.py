import argparse
import os
import threading
import time
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import swin_t

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 6
EMOTION_NAMES = [
    "Surprise",
    "Fear",
    "Disgust",
    "Happiness",
    "Sadness",
    "Anger",
]
BEST_MODEL = os.path.join(PROJECT_ROOT, "models", "swin_basic6_best.pth")
FINAL_MODEL = os.path.join(PROJECT_ROOT, "models", "swin_basic6.pth")
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "face_detection_yunet_2023mar.onnx",
)
HAAR_CASCADE_PATH = os.path.join(
    cv2.data.haarcascades,
    "haarcascade_frontalface_default.xml",
)
EMOTION_COLORS = [
    (0, 255, 255),
    (128, 0, 128),
    (255, 0, 255),
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
]
CONFIDENCE_THRESHOLD = 0.3
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
face_detector = None
face_detector_type = None

if os.path.exists(BEST_MODEL):
    MODEL_PATH = BEST_MODEL
elif os.path.exists(FINAL_MODEL):
    MODEL_PATH = FINAL_MODEL
else:
    raise FileNotFoundError(
        f"\n{'=' * 60}\n"
        f"  MODEL NOT FOUND!\n"
        f"{'=' * 60}\n"
        f"  Searched:\n"
        f"    1. {BEST_MODEL}\n"
        f"    2. {FINAL_MODEL}\n\n"
        f"  Please download the model from Google Drive:\n"
        f"    Google Drive > EmotionDetect_Transformer > models >\n"
        f"      swin_basic6_best.pth (or swin_basic6.pth)\n\n"
        f"  Then place it in:\n"
        f"    {os.path.join(PROJECT_ROOT, 'models')}\n"
        f"{'=' * 60}"
    )

print(f"Device: {DEVICE}")
print(f"Model path: {MODEL_PATH}")


def build_classifier_head(in_features, use_mlp_head):
    if use_mlp_head:
        return nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(512, NUM_CLASSES),
        )
    return nn.Linear(in_features, NUM_CLASSES)


def normalize_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        state_dict = (
            checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint
        )
    else:
        state_dict = checkpoint
    return {key.replace("module.", ""): value for key, value in state_dict.items()}


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    state_dict = normalize_state_dict(checkpoint)
    use_mlp_head = "head.0.weight" in state_dict

    model = swin_t(weights=None)
    model.head = build_classifier_head(model.head.in_features, use_mlp_head)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    head_name = "mlp" if use_mlp_head else "linear"
    print(f"Model loaded: {MODEL_PATH} ({head_name} head)")
    return model


def download_yunet_model():
    if os.path.exists(YUNET_MODEL_PATH):
        return
    os.makedirs(os.path.dirname(YUNET_MODEL_PATH), exist_ok=True)
    print("Downloading YuNet face detector model...")
    urllib.request.urlretrieve(YUNET_MODEL_URL, YUNET_MODEL_PATH)
    print(f"YuNet model saved to: {YUNET_MODEL_PATH}")


def init_face_detector(detector_type):
    global face_detector, face_detector_type
    if face_detector is not None and face_detector_type == detector_type:
        return face_detector
    if detector_type == "yunet":
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "This OpenCV build does not expose FaceDetectorYN. "
                "Reinstall opencv-python and retry."
            )
        if not os.path.exists(YUNET_MODEL_PATH):
            download_yunet_model()
        face_detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL_PATH,
            "",
            (640, 480),
            score_threshold=0.7,
            nms_threshold=0.3,
            top_k=20,
        )
        face_detector_type = detector_type
        print("Face detector: YuNet")
        return face_detector
    if not os.path.exists(HAAR_CASCADE_PATH):
        raise RuntimeError(
            "OpenCV Haar cascade file not found. Reinstall opencv-python and retry."
        )
    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    if face_detector.empty():
        raise RuntimeError("Failed to load OpenCV Haar cascade.")
    face_detector_type = detector_type
    print("Face detector: Haar Cascade")
    return face_detector


def detect_faces(frame, detector_type):
    detector = init_face_detector(detector_type)
    frame_h, frame_w = frame.shape[:2]
    faces = []
    if detector_type == "yunet":
        detector.setInputSize((frame_w, frame_h))
        _, detections = detector.detect(frame)
        if detections is None:
            return faces
        for det in detections:
            x1, y1, bw, bh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            pad_x = int(bw * 0.2)
            pad_y = int(bh * 0.2)
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            bw = min(frame_w - x1, bw + 2 * pad_x)
            bh = min(frame_h - y1, bh + 2 * pad_y)
            if bw > 30 and bh > 30:
                faces.append((x1, y1, bw, bh))
        return faces
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detections = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )
    for x1, y1, bw, bh in detections:
        pad_x = int(bw * 0.15)
        pad_y = int(bh * 0.15)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        bw = min(frame_w - x1, bw + 2 * pad_x)
        bh = min(frame_h - y1, bh + 2 * pad_y)
        if bw > 30 and bh > 30:
            faces.append((x1, y1, bw, bh))
    return faces


def predict_emotion(model, face_img):
    img_tensor = transform(face_img)
    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_class = np.argmax(probs)
    return pred_class, probs


def draw_results(frame, faces, predictions):
    for (x, y, w, h), (pred_class, probs) in zip(faces, predictions):
        emotion_name = EMOTION_NAMES[pred_class]
        confidence = probs[pred_class]
        color = EMOTION_COLORS[pred_class]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        if confidence > CONFIDENCE_THRESHOLD:
            label = f"{emotion_name}: {confidence:.2%}"
            (text_w, text_h), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                2,
            )
            cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w, y), color, -1)
            cv2.putText(
                frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
        top3_idx = np.argsort(probs)[::-1][:3]
        bar_x = x + w + 10
        bar_y = y
        bar_width = 120
        bar_height = 18
        for idx in top3_idx:
            emotion = EMOTION_NAMES[idx]
            prob = probs[idx]
            bar_color = EMOTION_COLORS[idx]
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + bar_height),
                (50, 50, 50),
                -1,
            )
            fill_width = int(bar_width * prob)
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + fill_width, bar_y + bar_height),
                bar_color,
                -1,
            )
            label_text = f"{emotion[:4]}: {prob:.1%}"
            cv2.putText(
                frame,
                label_text,
                (bar_x + 5, bar_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )
            bar_y += bar_height + 5
    return frame


def draw_legend(frame):
    legend_x = 10
    legend_y = frame.shape[0] - 150
    cv2.putText(
        frame,
        "Emotions:",
        (legend_x, legend_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    for i, (emotion, color) in enumerate(zip(EMOTION_NAMES, EMOTION_COLORS)):
        y = legend_y + i * 20
        cv2.rectangle(frame, (legend_x, y), (legend_x + 15, y + 15), color, -1)
        cv2.putText(
            frame,
            emotion,
            (legend_x + 20, y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Emotion detection webcam demo")
    parser.add_argument("--self-test", action="store_true", help="Load model and detector, then exit")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index")
    parser.add_argument(
        "--detector",
        choices=["yunet", "haar"],
        default="yunet",
        help="Face detector backend",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("EMOTION DETECTION WEBCAM DEMO (Single-label)")
    print("=" * 60)
    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 's' to save screenshot")
    print("  - Press 'h' to toggle help text")
    print(f"  - Face detector: {args.detector}")
    print("=" * 60)
    model = load_model()
    init_face_detector(args.detector)
    if args.self_test:
        print("Self-test passed.")
        return
    cap = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Webcam opened successfully!")
    print("Starting detection (threaded)...")
    lock = threading.Lock()
    cached_faces = []
    cached_predictions = []
    latest_frame = None
    running = True

    def inference_loop():
        nonlocal cached_faces, cached_predictions, latest_frame, running
        while running:
            with lock:
                frame = latest_frame.copy() if latest_frame is not None else None
            if frame is None:
                time.sleep(0.01)
                continue
            faces = detect_faces(frame, args.detector)
            preds = []
            for (x, y, w, h) in faces:
                face_img = frame[y:y + h, x:x + w]
                if face_img.size == 0:
                    continue
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pred_class, probs = predict_emotion(model, face_rgb)
                preds.append((pred_class, probs))
            with lock:
                cached_faces = faces
                cached_predictions = preds
            time.sleep(0.03)

    thread = threading.Thread(target=inference_loop, daemon=True)
    thread.start()
    frame_count = 0
    fps = 0
    prev_time = cv2.getTickCount()
    show_help = True
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break
        frame = cv2.flip(frame, 1)
        with lock:
            latest_frame = frame.copy()
        with lock:
            faces = cached_faces
            predictions = cached_predictions
        if faces and predictions:
            frame = draw_results(frame, faces[:len(predictions)], predictions)
        frame_count += 1
        if frame_count >= 10:
            curr_time = cv2.getTickCount()
            fps = frame_count / ((curr_time - prev_time) / cv2.getTickFrequency())
            prev_time = curr_time
            frame_count = 0
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Faces: {len(faces)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        draw_legend(frame)
        if show_help:
            help_y = 90
            cv2.putText(
                frame,
                "Press 'h' to hide help",
                (10, help_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                "Press 's' to save",
                (10, help_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                frame,
                "Press 'q' to quit",
                (10, help_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        cv2.imshow("Emotion Detection - RAF-DB", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("Quitting...")
            break
        if key == ord("s"):
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")
        if key == ord("h"):
            show_help = not show_help
            print(f"Help text: {'ON' if show_help else 'OFF'}")
    running = False
    thread.join(timeout=2)
    cap.release()
    cv2.destroyAllWindows()
    print("\nWebcam demo closed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
