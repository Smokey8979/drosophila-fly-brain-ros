"""Compound-Eye RGB Vision & Optical-Flow Processor ("Second Eyes").

Processes forward RGB camera frames into Drosophila-inspired optic-lobe features:
  - Downsampled 16x8 ommatidial luminance & HSV color channels
  - Green (appetitive sucrose beacon), Red (aversive shock hazard), and Blue (North landmark) cues
  - Retinomorphic Farneback optical flow -> radial expansion (LC4/T4/T5 looming)
    and wide-field rotational flow (HS/VS LPTC optomotor stabilization)
  - Annotated 240x180 JPEG stream for the Live Lab Fly's-Eye workstation panel
"""

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
    HAVE_CV2 = True
except ImportError:
    cv2 = None
    HAVE_CV2 = False


class CompoundEyeVisionProcessor:
    """Extracts optic-lobe salience, color valence, and optical flow from RGB camera frames."""

    OM_COLS = 16
    OM_ROWS = 8

    def __init__(self, horizontal_fov_rad: float = 1.75):
        self.horizontal_fov_rad = float(horizontal_fov_rad)
        self._lock = threading.RLock()
        self._prev_gray_small: Optional[np.ndarray] = None
        self._last_frame_time: float = 0.0
        self._last_jpeg: Optional[bytes] = None
        self._last_features: Dict[str, Any] = self._empty_features()

    @staticmethod
    def _empty_features() -> Dict[str, Any]:
        return {
            "has_camera": False,
            "timestamp": 0.0,
            "width": 0,
            "height": 0,
            "green_left": 0.0,
            "green_right": 0.0,
            "red_left": 0.0,
            "red_right": 0.0,
            "blue_center": 0.0,
            "orange_left": 0.0,
            "orange_right": 0.0,
            "flow_expansion_left": 0.0,
            "flow_expansion_right": 0.0,
            "flow_rotational": 0.0,
            "green_azimuth_rad": 0.0,
            "red_azimuth_rad": 0.0,
            "ommatidia_loom": [0.0] * 16,
            "dominant_cue": "NONE",
        }

    def decode_ros_image(self, msg: Any) -> Optional[np.ndarray]:
        """Convert a sensor_msgs/msg/Image into a HxWx3 uint8 RGB numpy array."""
        h = int(getattr(msg, "height", 0))
        w = int(getattr(msg, "width", 0))
        encoding = str(getattr(msg, "encoding", "rgb8")).lower()
        raw = getattr(msg, "data", b"")
        if h <= 0 or w <= 0 or not raw:
            return None

        arr = np.frombuffer(raw, dtype=np.uint8)
        if encoding in ("rgb8", "bgr8"):
            expected = h * w * 3
            if arr.size < expected:
                return None
            img = arr[:expected].reshape((h, w, 3))
            if encoding == "bgr8":
                img = img[:, :, ::-1]
            return img.copy()
        if encoding in ("rgba8", "bgra8"):
            expected = h * w * 4
            if arr.size < expected:
                return None
            img = arr[:expected].reshape((h, w, 4))[:, :, :3]
            if encoding == "bgra8":
                img = img[:, :, ::-1]
            return img.copy()
        if encoding == "mono8":
            expected = h * w
            if arr.size < expected:
                return None
            gray = arr[:expected].reshape((h, w))
            return np.stack([gray, gray, gray], axis=-1)
        return None

    def process_rgb_frame(self, rgb_frame: np.ndarray) -> Dict[str, Any]:
        """Compute HSV color salience, optical flow looming, and annotated JPEG overlay."""
        if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] < 3:
            return self.get_latest_features()

        h, w, _ = rgb_frame.shape
        rgb = rgb_frame[:, :, :3].astype(np.uint8, copy=False)
        mid_x = max(1, w // 2)

        # 1. Color Cue Segmentation (HSV if cv2 available, normalized RGB ratio fallback)
        if HAVE_CV2:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            hue = hsv[:, :, 0]
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            vivid = (sat > 70) & (val > 45)
            green_mask = vivid & (hue >= 35) & (hue <= 85)
            red_mask = vivid & ((hue <= 10) | (hue >= 168))
            blue_mask = vivid & (hue >= 95) & (hue <= 130)
            orange_mask = vivid & (hue > 10) & (hue < 30)
            gray_small = cv2.resize(
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                (64, 48),
                interpolation=cv2.INTER_AREA,
            )
        else:
            r = rgb[:, :, 0].astype(np.float32)
            g = rgb[:, :, 1].astype(np.float32)
            b = rgb[:, :, 2].astype(np.float32)
            green_mask = (g > r * 1.35 + 20.0) & (g > b * 1.35 + 20.0)
            red_mask = (r > g * 1.45 + 20.0) & (r > b * 1.45 + 20.0)
            blue_mask = (b > r * 1.35 + 20.0) & (b > g * 1.2 + 15.0)
            orange_mask = (r > b * 1.6 + 20.0) & (g > b * 1.15 + 10.0) & (r > g * 1.15)
            step_y = max(1, h // 48)
            step_x = max(1, w // 64)
            gray_small = rgb[::step_y, ::step_x].mean(axis=2).astype(np.uint8)

        half_area = float(max(1, h * mid_x))
        green_left = min(1.0, float(green_mask[:, :mid_x].sum()) / (half_area * 0.15))
        green_right = min(1.0, float(green_mask[:, mid_x:].sum()) / (half_area * 0.15))
        red_left = min(1.0, float(red_mask[:, :mid_x].sum()) / (half_area * 0.15))
        red_right = min(1.0, float(red_mask[:, mid_x:].sum()) / (half_area * 0.15))
        blue_center = min(1.0, float(blue_mask.sum()) / (float(h * w) * 0.15))
        orange_left = min(1.0, float(orange_mask[:, :mid_x].sum()) / (half_area * 0.25))
        orange_right = min(1.0, float(orange_mask[:, mid_x:].sum()) / (half_area * 0.25))

        green_az = self._compute_mask_azimuth(green_mask)
        red_az = self._compute_mask_azimuth(red_mask)

        # 2. Optical Flow (Farneback if cv2 available, temporal gradient fallback)
        flow_exp_l = 0.0
        flow_exp_r = 0.0
        flow_rot = 0.0
        om_loom = np.zeros(self.OM_COLS, dtype=np.float32)

        with self._lock:
            prev = self._prev_gray_small
            if prev is not None and prev.shape == gray_small.shape:
                if HAVE_CV2:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev, gray_small, None, 0.5, 2, 9, 2, 5, 1.1, 0
                    )
                    fx = flow[:, :, 0]
                else:
                    diff = gray_small.astype(np.float32) - prev.astype(np.float32)
                    grad_x = np.gradient(gray_small.astype(np.float32), axis=1)
                    fx = -diff * np.sign(grad_x) * 0.05

                fh, fw = fx.shape
                fmid = fw // 2
                # Radial horizontal expansion: left image shifts left (-fx), right image shifts right (+fx)
                exp_l_raw = float(np.mean(np.maximum(0.0, -fx[:, :fmid])))
                exp_r_raw = float(np.mean(np.maximum(0.0, fx[:, fmid:])))
                flow_exp_l = min(1.0, exp_l_raw / 2.5)
                flow_exp_r = min(1.0, exp_r_raw / 2.5)
                flow_rot = float(np.clip(np.mean(fx) / 3.0, -1.0, 1.0))

                # 16 azimuthal ommatidia columns (index 0 = rightmost, 15 = leftmost)
                col_w = max(1, fw // self.OM_COLS)
                for col in range(self.OM_COLS):
                    c0 = max(0, fw - (col + 1) * col_w)
                    c1 = max(c0 + 1, fw - col * col_w)
                    slice_fx = fx[:, c0:c1]
                    om_loom[col] = min(1.0, float(np.mean(np.abs(slice_fx))) / 2.5)

            self._prev_gray_small = gray_small
            now = time.time()
            self._last_frame_time = now

            dom = "NONE"
            g_tot = green_left + green_right
            r_tot = red_left + red_right
            if g_tot > 0.08 and g_tot >= r_tot:
                dom = "SUGAR_BEACON"
            elif r_tot > 0.08:
                dom = "HAZARD_BEACON"
            elif orange_left + orange_right > 0.15:
                dom = "OBSTACLE"
            elif blue_center > 0.10:
                dom = "NORTH_LANDMARK"

            features = {
                "has_camera": True,
                "timestamp": round(now, 3),
                "width": w,
                "height": h,
                "green_left": round(green_left, 3),
                "green_right": round(green_right, 3),
                "red_left": round(red_left, 3),
                "red_right": round(red_right, 3),
                "blue_center": round(blue_center, 3),
                "orange_left": round(orange_left, 3),
                "orange_right": round(orange_right, 3),
                "flow_expansion_left": round(flow_exp_l, 3),
                "flow_expansion_right": round(flow_exp_r, 3),
                "flow_rotational": round(flow_rot, 3),
                "green_azimuth_rad": round(green_az, 3),
                "red_azimuth_rad": round(red_az, 3),
                "ommatidia_loom": [round(float(x), 3) for x in om_loom],
                "dominant_cue": dom,
            }
            self._last_features = features
            self._last_jpeg = self._encode_annotated_jpeg(rgb, features)
            return dict(features)

    def _compute_mask_azimuth(self, mask: np.ndarray) -> float:
        """Return target azimuth in radians (+left, -right) from pixel mask centroid."""
        xs = np.nonzero(mask)[1]
        if xs.size < 4:
            return 0.0
        w = float(mask.shape[1])
        mean_x = float(np.mean(xs))
        norm = (w / 2.0 - mean_x) / max(1.0, w / 2.0)  # +1 left, -1 right
        return norm * (self.horizontal_fov_rad / 2.0)

    def _encode_annotated_jpeg(self, rgb: np.ndarray, feat: Dict[str, Any]) -> Optional[bytes]:
        if not HAVE_CV2:
            return None
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        canvas = cv2.resize(bgr, (240, 180), interpolation=cv2.INTER_LINEAR)
        # Subtle optic-lobe hemifield divider & status overlay
        cv2.line(canvas, (120, 0), (120, 180), (90, 110, 130), 1)
        if feat["green_left"] + feat["green_right"] > 0.05:
            cx = int(120 - (feat["green_azimuth_rad"] / max(0.1, self.horizontal_fov_rad / 2.0)) * 100)
            cx = max(10, min(230, cx))
            cv2.circle(canvas, (cx, 90), 8, (80, 230, 120), 2)
        if feat["red_left"] + feat["red_right"] > 0.05:
            rx = int(120 - (feat["red_azimuth_rad"] / max(0.1, self.horizontal_fov_rad / 2.0)) * 100)
            rx = max(10, min(230, rx))
            cv2.drawMarker(canvas, (rx, 90), (80, 80, 250), cv2.MARKER_CROSS, 12, 2)
        cv2.putText(
            canvas,
            f"EYE {feat['dominant_cue']} FLOW:{feat['flow_rotational']:+.2f}",
            (6, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return buf.tobytes() if ok else None

    def get_latest_features(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_features)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._last_jpeg
