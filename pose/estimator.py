"""MediaPipe pose estimation (Tasks API, falling back to legacy mp.solutions)."""
import urllib.request
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")


def model_path(variant, model_dir=MODEL_DIR):
    """Local .task model file, downloaded on first use."""
    path = Path(model_dir) / f"pose_landmarker_{variant}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = MODEL_URL.format(v=variant)
        print(f"[pose] downloading {url}")
        urllib.request.urlretrieve(url, path)
    return str(path)


class PoseEstimator:
    def __init__(self, variant="full"):
        import cv2
        import mediapipe as mp
        self.cv2, self.mp = cv2, mp
        self.last_ts = -1
        self.landmarker = self.legacy = None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path(variant)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        except Exception as exc:  # no Tasks API / no network for the model
            if not hasattr(mp, "solutions"):
                raise
            print(f"[pose] Tasks API unavailable ({exc}); using legacy mp.solutions.pose")
            self.legacy = mp.solutions.pose.Pose(
                model_complexity={"lite": 0, "full": 1, "heavy": 2}[variant],
                smooth_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, frame_bgr, t):
        """Returns (world 33x3 m, visibility 33, image xy 33x2 normalised) or None."""
        rgb = self.cv2.cvtColor(frame_bgr, self.cv2.COLOR_BGR2RGB)
        if self.landmarker is not None:
            self.last_ts = max(int(t * 1000), self.last_ts + 1)  # must strictly increase
            res = self.landmarker.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.last_ts)
            if not res.pose_world_landmarks:
                return None
            world, img = res.pose_world_landmarks[0], res.pose_landmarks[0]
        else:
            res = self.legacy.process(rgb)
            if res.pose_world_landmarks is None:
                return None
            world, img = res.pose_world_landmarks.landmark, res.pose_landmarks.landmark
        W = np.array([[p.x, p.y, p.z] for p in world], dtype=float)
        vis = np.array([getattr(p, "visibility", 1.0) or 0.0 for p in img], dtype=float)
        xy = np.array([[p.x, p.y] for p in img], dtype=float)
        return W, vis, xy

    def close(self):
        for m in (self.landmarker, self.legacy):
            if m is not None:
                m.close()
