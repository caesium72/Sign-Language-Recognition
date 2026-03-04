"""
inference.py — Real-Time Webcam Inference
==========================================
Uses MediaPipe Hands for hand detection + ConvNeXt V2
for sign language recognition. Displays predictions with
Bangla Unicode text and confidence bars.

Usage:
    python inference.py
    python inference.py --checkpoint checkpoints/best_model.pth
    python inference.py --camera 0
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False
    print("⚠️  mediapipe not installed. Install: pip install mediapipe")

from config import get_config, CHECKPOINT_DIR
from dataset import load_class_mapping, IMAGENET_MEAN, IMAGENET_STD
from model import get_model
from utils import get_device


# ──────────────────────────────────────────────
# Bangla text rendering with PIL (OpenCV can't render Unicode)
# ──────────────────────────────────────────────
def get_bangla_font(size: int = 40):
    """
    Try to load a font that supports Bangla characters.
    Falls back to default PIL font if none found.
    """
    # Common Bangla font paths on Windows
    font_candidates = [
        # Windows system fonts
        "C:/Windows/Fonts/NirmalaUI.ttf",      # Nirmala UI (supports Bangla)
        "C:/Windows/Fonts/NirmalaUI-Bold.ttf",
        "C:/Windows/Fonts/Vrinda.ttf",          # Vrinda (Bangla)
        "C:/Windows/Fonts/arial.ttf",           # Arial (partial support)
        # Linux
        "/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    ]

    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except Exception:
                continue

    # Fallback: PIL default
    print("⚠️  No Bangla-compatible font found. Text may not render correctly.")
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def put_bangla_text(frame, text, position, font, color=(0, 255, 0)):
    """
    Render Bangla Unicode text on an OpenCV frame using PIL.

    Args:
        frame: OpenCV BGR image (numpy array)
        text: Unicode text string
        position: (x, y) tuple
        font: PIL ImageFont
        color: BGR color tuple
    """
    # Convert BGR → RGB for PIL
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # Convert BGR color to RGB
    rgb_color = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=rgb_color)

    # Convert back to BGR
    result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    np.copyto(frame, result)


# ──────────────────────────────────────────────
# Inference pipeline
# ──────────────────────────────────────────────
class SignLanguageRecognizer:
    """Real-time Bangla sign language recognition from webcam."""

    def __init__(self, checkpoint_path: str = None, camera_id: int = 0, conf_threshold: float = 0.4):
        self.camera_id = camera_id
        self.conf_threshold = conf_threshold
        self.device = get_device()

        # Load model
        if checkpoint_path is None:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No checkpoint found at {checkpoint_path}\n"
                "Train the model first: python train.py"
            )

        print(f"📦 Loading model from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        num_classes = checkpoint.get("num_classes", 46)
        self.class_names = checkpoint.get("class_names", [])

        self.model = get_model(num_classes=num_classes, pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"✅ Model loaded ({num_classes} classes)")

        # Try to load class mapping for idx → Bangla character
        try:
            _, self.idx_to_class = load_class_mapping()
        except FileNotFoundError:
            self.idx_to_class = {i: name for i, name in enumerate(self.class_names)}

        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # MediaPipe Hands
        if HAS_MEDIAPIPE:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5,
            )
            self.mp_draw = mp.solutions.drawing_utils
        else:
            self.hands = None

        # Bangla font
        self.font_large = get_bangla_font(48)
        self.font_small = get_bangla_font(28)

        # Smoothing: keep last N predictions for stability
        self.prediction_history = []
        self.history_size = 5

    def _preprocess_roi(self, roi_bgr: np.ndarray) -> torch.Tensor:
        """Preprocess the hand ROI for model input."""
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(roi_rgb)
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        return tensor

    @torch.no_grad()
    def _predict(self, tensor: torch.Tensor) -> tuple:
        """Run model inference. Returns (class_idx, confidence, top3)."""
        outputs = self.model(tensor)
        probs = F.softmax(outputs, dim=1)[0]

        top3_probs, top3_indices = probs.topk(3)
        top3 = [
            (self.idx_to_class.get(idx.item(), "?"), prob.item())
            for idx, prob in zip(top3_indices, top3_probs)
        ]

        best_idx = top3_indices[0].item()
        best_conf = top3_probs[0].item()
        best_class = self.idx_to_class.get(best_idx, "?")

        return best_class, best_conf, top3

    def _smooth_prediction(self, prediction: str, confidence: float) -> tuple:
        """Apply temporal smoothing over recent predictions."""
        self.prediction_history.append((prediction, confidence))
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)

        # Majority vote weighted by confidence
        from collections import Counter
        votes = Counter()
        for pred, conf in self.prediction_history:
            votes[pred] += conf

        best = votes.most_common(1)[0]
        avg_conf = best[1] / sum(1 for p, _ in self.prediction_history if p == best[0])
        return best[0], avg_conf

    def _draw_confidence_bar(self, frame, x, y, width, confidence, color):
        """Draw a confidence bar on the frame."""
        bar_height = 20
        fill_width = int(width * confidence)
        # Background
        cv2.rectangle(frame, (x, y), (x + width, y + bar_height), (50, 50, 50), -1)
        # Fill
        cv2.rectangle(frame, (x, y), (x + fill_width, y + bar_height), color, -1)
        # Border
        cv2.rectangle(frame, (x, y), (x + width, y + bar_height), (200, 200, 200), 1)
        # Percentage text
        cv2.putText(frame, f"{confidence * 100:.1f}%",
                    (x + width + 5, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def run(self):
        """Start the real-time inference loop."""
        print(f"\n🎥 Opening camera {self.camera_id}...")
        cap = cv2.VideoCapture(self.camera_id)

        if not cap.isOpened():
            print("❌ Could not open camera. Check camera connection.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("=" * 50)
        print("  🤟 BANGLA SIGN LANGUAGE RECOGNITION")
        print("  Press 'q' to quit | Press 's' to screenshot")
        print("=" * 50)

        fps_counter = 0
        fps_start = time.time()
        fps_display = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Camera frame read failed.")
                break

            frame = cv2.flip(frame, 1)  # Mirror for natural hand movements
            h, w = frame.shape[:2]

            # FPS calculation
            fps_counter += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps_display = fps_counter / elapsed
                fps_counter = 0
                fps_start = time.time()

            # Hand detection with MediaPipe
            prediction = None
            if self.hands is not None:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        # Draw hand landmarks
                        self.mp_draw.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                            self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            self.mp_draw.DrawingSpec(color=(0, 200, 255), thickness=2),
                        )

                        # Get bounding box
                        x_coords = [lm.x for lm in hand_landmarks.landmark]
                        y_coords = [lm.y for lm in hand_landmarks.landmark]

                        padding = 0.08  # 8% padding around hand
                        x_min = max(0, int((min(x_coords) - padding) * w))
                        y_min = max(0, int((min(y_coords) - padding) * h))
                        x_max = min(w, int((max(x_coords) + padding) * w))
                        y_max = min(h, int((max(y_coords) + padding) * h))

                        # Extract ROI
                        if x_max - x_min > 30 and y_max - y_min > 30:
                            roi = frame[y_min:y_max, x_min:x_max]
                            tensor = self._preprocess_roi(roi)
                            pred_class, confidence, top3 = self._predict(tensor)

                            # Smooth prediction
                            pred_class, confidence = self._smooth_prediction(pred_class, confidence)

                            if confidence >= self.conf_threshold:
                                prediction = pred_class

                                # Draw bounding box
                                box_color = (0, 255, 0) if confidence > 0.8 else (0, 200, 255)
                                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max),
                                              box_color, 2)

                                # Draw prediction label with Bangla text
                                label_y = max(30, y_min - 15)
                                put_bangla_text(frame, pred_class,
                                                (x_min, label_y - 50),
                                                self.font_large, color=box_color)

                                # Draw confidence bar
                                self._draw_confidence_bar(
                                    frame, x_min, y_max + 5, x_max - x_min,
                                    confidence, box_color
                                )

                                # Draw top-3 predictions panel
                                panel_x = w - 250
                                panel_y = 80
                                cv2.rectangle(frame, (panel_x - 10, panel_y - 10),
                                              (w - 10, panel_y + 90), (30, 30, 30), -1)
                                cv2.rectangle(frame, (panel_x - 10, panel_y - 10),
                                              (w - 10, panel_y + 90), (100, 100, 100), 1)

                                for i, (cls_name, prob) in enumerate(top3):
                                    y_pos = panel_y + i * 28
                                    put_bangla_text(frame, f"{cls_name}: {prob * 100:.1f}%",
                                                    (panel_x, y_pos),
                                                    self.font_small, color=(255, 255, 255))

            # ─── HUD: FPS + Title ─────────────────
            # Title bar
            cv2.rectangle(frame, (0, 0), (w, 55), (30, 30, 30), -1)
            cv2.putText(frame, "Bangla Sign Language Recognition",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)

            # FPS
            cv2.putText(frame, f"FPS: {fps_display:.1f}",
                        (w - 130, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if fps_display > 15 else (0, 0, 255), 2)

            # Instructions
            if prediction is None:
                cv2.putText(frame, "Show a hand sign to the camera",
                            (w // 2 - 200, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)

            # Display
            cv2.imshow("Bangla Sign Language Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_path = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(screenshot_path, frame)
                print(f"📸 Screenshot saved: {screenshot_path}")

        cap.release()
        cv2.destroyAllWindows()
        if self.hands:
            self.hands.close()
        print("\n👋 Inference stopped.")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Bangla Sign Language Recognition")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device ID (default: 0)")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="Minimum confidence threshold (default: 0.4)")
    args = parser.parse_args()

    recognizer = SignLanguageRecognizer(
        checkpoint_path=args.checkpoint,
        camera_id=args.camera,
        conf_threshold=args.threshold,
    )
    recognizer.run()
