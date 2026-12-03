"""
Simulated Internal State, Affect, and Self-Monitoring Subsystem.

Provides explicit, thread-safe observable computational variables for the Drosophila robot:
  - sensory_surprise: Discrepancy between predicted and observed sensor measurements.
  - environmental_vigilance: Looming approach urgency and spatial threat level.
  - confidence_uncertainty: Unambiguity of navigational paths and motor decisions.
  - computational_fatigue: Cumulative synaptic event and spiking activity load proxy.
  - valence_affect: Task-progress and comfort index (-1.0 to +1.0).
"""

import math
import threading
from typing import Any, Dict, Optional
import numpy as np


class InternalStateManager:
    """Thread-safe manager for computational self-monitoring and simulated affect variables."""

    def __init__(self, dt: float = 0.10, safe_distance: float = 1.80):
        self._lock = threading.RLock()
        self.dt = max(1e-4, float(dt))
        self.safe_distance = max(0.1, float(safe_distance))

        # Computational State Variables
        self.sensory_surprise: float = 0.0
        self.environmental_vigilance: float = 0.0
        self.confidence: float = 1.0
        self.uncertainty: float = 0.0
        self.computational_fatigue: float = 0.0
        self.valence_affect: float = 0.50

        # Memory Match State
        self.matched_episode_id: Optional[str] = None
        self.memory_match_similarity: float = 0.0
        self.memory_lesson: str = "No historical match active."

        # Internal Prediction State
        self._has_prior_sample: bool = False
        self.last_front_dist: float = 10.0
        self.last_front_vel: float = 0.0

    def step(
        self,
        d_front: float,
        d_left: float,
        d_right: float,
        active_spike_count: int,
        safety_status: str,
        episodic_memory: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Update all internal state metrics based on latest sensor and brain observations."""
        with self._lock:
            # Conservative fail-safe sanitization for invalid sensor values
            if not isinstance(d_front, (int, float)) or not math.isfinite(d_front) or d_front < 0.0:
                d_front = 0.0
            if not isinstance(d_left, (int, float)) or not math.isfinite(d_left) or d_left < 0.0:
                d_left = 0.0
            if not isinstance(d_right, (int, float)) or not math.isfinite(d_right) or d_right < 0.0:
                d_right = 0.0

            d_min = min(float(d_front), float(d_left), float(d_right))

            # 1. Sensory Surprise (Prediction Error; skipped on initial anchor sample)
            if not self._has_prior_sample:
                self._has_prior_sample = True
                self.last_front_dist = float(d_front)
                self.last_front_vel = 0.0
                current_vel = 0.0
                raw_surprise = 0.0
            else:
                pred_front = max(0.01, self.last_front_dist + self.last_front_vel * self.dt)
                err = abs(float(d_front) - pred_front)
                raw_surprise = float(math.tanh(err / 0.50))
                raw_vel = (float(d_front) - self.last_front_dist) / self.dt
                current_vel = float(max(-5.0, min(5.0, raw_vel)))
                self.last_front_dist = float(d_front)
                self.last_front_vel = current_vel

            if raw_surprise > self.sensory_surprise:
                self.sensory_surprise = raw_surprise
            else:
                self.sensory_surprise = float(self.sensory_surprise * 0.75 + raw_surprise * 0.25)

            # 2. Environmental Vigilance
            prox_threat = max(0.0, (self.safe_distance - d_min) / self.safe_distance)
            loom_threat = max(0.0, -current_vel) * 0.35 if d_front < 2.0 else 0.0
            raw_vigilance = min(1.0, prox_threat + loom_threat)
            if raw_vigilance > self.environmental_vigilance:
                self.environmental_vigilance = raw_vigilance
            else:
                self.environmental_vigilance = float(self.environmental_vigilance * 0.85 + raw_vigilance * 0.15)

            # 3. Confidence & Uncertainty
            if d_front < 1.50:
                asym = abs(d_left - d_right) / max(0.1, max(d_left, d_right))
                self.uncertainty = float(math.exp(-asym * 2.0) * (1.50 - d_front) / 1.50)
                self.uncertainty = min(1.0, max(0.0, self.uncertainty))
            else:
                self.uncertainty = float(self.uncertainty * 0.70)
            self.confidence = float(1.0 - self.uncertainty)

            # 4. Computational Fatigue Proxy (scales smoothly for whole-brain spike counts)
            spike_load = min(1.0, max(0.0, float(active_spike_count)) / 400.0)
            self.computational_fatigue = float(np.clip(
                self.computational_fatigue * 0.98 + spike_load * 0.02, 0.0, 1.0
            ))

            # 5. Valence Affect Proxy (-1.0 to +1.0)
            if safety_status == "NOMINAL":
                target_valence = 0.70 if d_min > 2.0 else 0.30
            elif safety_status == "SAFETY_SLOWDOWN":
                target_valence = -0.20
            elif safety_status == "SAFETY_AVOIDANCE":
                target_valence = -0.40
            elif safety_status == "SAFETY_BLOCKED":
                target_valence = -0.80
            elif safety_status == "SAFETY_OVERRIDE_OBSTACLE":
                target_valence = -1.00
            else:
                target_valence = 0.0

            self.valence_affect = float(np.clip(
                self.valence_affect * 0.80 + target_valence * 0.20, -1.0, 1.0
            ))

            # 6. Episodic Memory Pattern Matching
            if episodic_memory is not None and d_min <= 2.0:
                matched_ep, sim = episodic_memory.find_matching_episode(d_front, d_left, d_right)
                if matched_ep is not None and sim >= 0.40:
                    self.matched_episode_id = matched_ep["episode_id"]
                    self.memory_match_similarity = sim
                    self.memory_lesson = matched_ep.get("lesson", "Prior encounter recalled.")
                    if matched_ep.get("outcome") in ("HARD_STOP_OVERRIDE", "SAFETY_BLOCKED"):
                        self.environmental_vigilance = min(1.0, self.environmental_vigilance + 0.20)
                else:
                    self.matched_episode_id = None
                    self.memory_match_similarity = 0.0
                    self.memory_lesson = "No historical match for current clearances."
            else:
                self.matched_episode_id = None
                self.memory_match_similarity = 0.0
                self.memory_lesson = "Nominal open terrain."

            return self.get_state_dict()

    def get_state_dict(self) -> Dict[str, Any]:
        """Compile complete internal state for telemetry and UI visualization."""
        with self._lock:
            return {
                "sensory_surprise": round(self.sensory_surprise, 3),
                "environmental_vigilance": round(self.environmental_vigilance, 3),
                "confidence": round(self.confidence, 3),
                "uncertainty": round(self.uncertainty, 3),
                "computational_fatigue": round(self.computational_fatigue, 3),
                "valence_affect": round(self.valence_affect, 3),
                "valence": round(self.valence_affect, 3),
                "vigilance": round(self.environmental_vigilance, 3),
                "energy": round(max(0.0, 1.0 - self.computational_fatigue), 3),
                "arousal": round(self.environmental_vigilance, 3),
                "matched_episode_id": self.matched_episode_id,
                "memory_match_similarity": round(self.memory_match_similarity, 2),
                "memory_lesson": self.memory_lesson,
            }

    def process_feedback(self, reward: float):
        """Apply external reinforcement feedback to internal affect."""
        with self._lock:
            r = float(np.clip(reward, -2.0, 2.0))
            if r > 0:
                self.valence_affect = float(np.clip(self.valence_affect + 0.15 * r, -1.0, 1.0))
                self.confidence = float(min(1.0, self.confidence + 0.10 * r))
                self.uncertainty = float(max(0.0, self.uncertainty - 0.10 * r))
            elif r < 0:
                self.valence_affect = float(np.clip(self.valence_affect - 0.20 * abs(r), -1.0, 1.0))
                self.environmental_vigilance = float(min(1.0, self.environmental_vigilance + 0.15 * abs(r)))
                self.uncertainty = float(min(1.0, self.uncertainty + 0.15 * abs(r)))
                self.confidence = float(max(0.0, 1.0 - self.uncertainty))

    def sleep_reset(self):
        """During sleep, fatigue clears and emotional arousal returns to baseline."""
        with self._lock:
            self.computational_fatigue = 0.0
            self.environmental_vigilance = 0.0
            self.sensory_surprise = 0.0
            self.confidence = 1.0
            self.uncertainty = 0.0
            self.valence_affect = 0.50
            self._has_prior_sample = False
            self.last_front_dist = 10.0
            self.last_front_vel = 0.0
            self.matched_episode_id = None
            self.memory_match_similarity = 0.0
            self.memory_lesson = "Restored from sleep."

    def to_dict(self) -> Dict[str, Any]:
        """Serialize internal state for checkpointing."""
        with self._lock:
            out = self.get_state_dict()
            out["last_front_dist"] = round(self.last_front_dist, 3)
            out["last_front_vel"] = round(self.last_front_vel, 3)
            return out

    def load_dict(self, data: Dict[str, Any]):
        """Restore internal state from checkpoint."""
        with self._lock:
            self.sensory_surprise = float(data.get("sensory_surprise", 0.0))
            self.environmental_vigilance = float(data.get("environmental_vigilance", 0.0))
            self.confidence = float(data.get("confidence", 1.0))
            self.uncertainty = float(data.get("uncertainty", 0.0))
            self.computational_fatigue = float(data.get("computational_fatigue", 0.0))
            self.valence_affect = float(data.get("valence_affect", 0.50))
            self._has_prior_sample = False
            self.last_front_dist = float(data.get("last_front_dist", 10.0))
            self.last_front_vel = float(data.get("last_front_vel", 0.0))
            self.matched_episode_id = data.get("matched_episode_id")
            self.memory_match_similarity = float(data.get("memory_match_similarity", 0.0))
            self.memory_lesson = str(data.get("memory_lesson", "Restored from checkpoint."))
