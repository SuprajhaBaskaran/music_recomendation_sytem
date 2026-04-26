import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


class EmoNetValenceArousal:
    """
    Real EmoNet wrapper

    Required structure:
    project/
        emonet/
            emonet/
                models/
            pretrained/
                emonet_8.pth
    """

    def __init__(self, n_expression=8, image_size=256,
                 checkpoint_path="emonet/pretrained/emonet_8.pth"):

        self.n_expression = n_expression
        self.image_size = image_size
        self.checkpoint_path = Path(checkpoint_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])

        self.model = None
        self._load_model()

    def _load_model(self):
        repo_path = Path("emonet")

        if not repo_path.exists():
            raise FileNotFoundError("❌ 'emonet' folder not found inside project")

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"❌ Checkpoint not found: {self.checkpoint_path}")

        # 🔥 IMPORTANT: Add BOTH paths
        sys.path.insert(0, str(repo_path.resolve()))
        sys.path.insert(0, str((repo_path / "emonet").resolve()))

        # 🔥 FIXED IMPORT (handles all cases)
        try:
            from emonet.models.emonet import EmoNet
        except Exception:
            try:
                from emonet.models import EmoNet
            except Exception:
                try:
                    from models.emonet import EmoNet
                except Exception:
                    try:
                        from models import EmoNet
                    except Exception as e:
                        raise ImportError("❌ Cannot import EmoNet model") from e

        # Load model
        self.model = EmoNet(n_expression=self.n_expression).to(self.device)

        checkpoint = torch.load(str(self.checkpoint_path), map_location=self.device)

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        # Clean keys
        cleaned = {}
        for k, v in checkpoint.items():
            if k.startswith("module."):
                k = k[7:]
            cleaned[k] = v

        self.model.load_state_dict(cleaned, strict=False)
        self.model.eval()

    def capture_frame(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            raise RuntimeError("❌ Webcam not opening")

        ret, frame = cap.read()
        cap.release()

        if not ret:
            raise RuntimeError("❌ Failed to capture frame")

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def predict_va_from_frame(self, frame_rgb):
        img = Image.fromarray(frame_rgb)
        x = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(x)

        # 🔥 Some versions return tuple instead of dict
        if isinstance(out, dict):
            valence = float(out["valence"].cpu().item())
            arousal = float(out["arousal"].cpu().item())

            if "expression" in out:
                expr_id = int(torch.argmax(out["expression"], dim=1).item())
            else:
                expr_id = -1

        else:
            # fallback if output is tuple
            valence = float(out[0].cpu().item())
            arousal = float(out[1].cpu().item())
            expr_id = -1

        valence = float(np.clip(valence, -1, 1))
        arousal = float(np.clip(arousal, -1, 1))

        classes = {
            0: "Neutral", 1: "Happy", 2: "Sad", 3: "Surprise",
            4: "Fear", 5: "Disgust", 6: "Anger", 7: "Contempt"
        }

        expression = classes.get(expr_id, "Unknown")

        return {
            "valence": valence,
            "arousal": arousal,
            "expression": expression
        }

    def capture_and_predict(self):
        frame = self.capture_frame()
        pred = self.predict_va_from_frame(frame)
        return frame, pred