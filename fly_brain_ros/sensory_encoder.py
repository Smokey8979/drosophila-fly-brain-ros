"""
Sensory Input Encoder for the Fruit-Fly Brain.

Converts physical distance measurements, 2D LiDAR sector ranges, proprioceptive
kinematics, and gustatory/olfactory reinforcement into biological Poisson arrival
rates for identified Drosophila sensory populations:
  - LC4 visual projection neurons (left and right looming/obstacle detectors, up to 104 IDs)
  - P9 descending driver interneurons (forward locomotion drive)
  - JO mechanosensory receptors (antennal wind & proprioceptive velocity encoding)
  - Sugar / Bitter GRNs and Or56a olfactory receptors (reward & hazard valence)
"""

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from fly_brain_ros.neuron_metadata import (
        APPETITIVE_PAM_PATHWAY,
        AVERSIVE_PPL1_PATHWAY,
        BITTER_GRNS_ALL,
        JO_MECHANOSENSORY_ALL,
        LC4_ALL_LEFT_EXTRA,
        LC4_ALL_RIGHT_EXTRA,
        LC4_LEFT as LC4_IDS_LEFT,
        LC4_RIGHT as LC4_IDS_RIGHT,
        OR56A_AVERSIVE,
        P9_LEFT,
        P9_RIGHT,
        SUGAR_GRNS_ALL,
        VISUAL_APPROACH_PREMOTOR_LEFT,
        VISUAL_APPROACH_PREMOTOR_RIGHT,
        VISUAL_MOTION_UPSTREAM_LEFT,
        VISUAL_MOTION_UPSTREAM_RIGHT,
    )
except ImportError:
    from neuron_metadata import (  # type: ignore
        APPETITIVE_PAM_PATHWAY,
        AVERSIVE_PPL1_PATHWAY,
        BITTER_GRNS_ALL,
        JO_MECHANOSENSORY_ALL,
        LC4_ALL_LEFT_EXTRA,
        LC4_ALL_RIGHT_EXTRA,
        LC4_LEFT as LC4_IDS_LEFT,
        LC4_RIGHT as LC4_IDS_RIGHT,
        OR56A_AVERSIVE,
        P9_LEFT,
        P9_RIGHT,
        SUGAR_GRNS_ALL,
        VISUAL_APPROACH_PREMOTOR_LEFT,
        VISUAL_APPROACH_PREMOTOR_RIGHT,
        VISUAL_MOTION_UPSTREAM_LEFT,
        VISUAL_MOTION_UPSTREAM_RIGHT,
    )


def np_clip(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def is_valid_range(val: Any) -> bool:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fval) and fval >= 0.0


class SensoryEncoder:
    """Encodes robot perceptual state into biological Poisson stimulation rates."""

    def __init__(self, safe_dist: float = 1.2, crit_dist: float = 0.35,
                 max_loom_rate: float = 200.0, nominal_fwd_rate: float = 100.0):
        if float(safe_dist) <= float(crit_dist):
            raise ValueError(f"safe_dist ({safe_dist}) must be strictly greater than crit_dist ({crit_dist})")
        self.safe_dist = float(safe_dist)
        self.crit_dist = float(crit_dist)
        self.max_loom_rate = float(max_loom_rate)
        self.nominal_fwd_rate = float(nominal_fwd_rate)

    def encode_distances(
        self,
        d_left: float,
        d_right: float,
        d_front: Optional[float] = None,
        include_extended: bool = False,
    ) -> Dict[int, float]:
        """Calculate Poisson arrival rates (Hz) for sensory neuron IDs."""
        rates: Dict[int, float] = {}
        span = self.safe_dist - self.crit_dist

        # 1. Left Loom Detection (triggers right steering downstream)
        if d_left < self.safe_dist:
            norm_loom_left = (self.safe_dist - max(d_left, self.crit_dist)) / span
            rate_left = float(np_clip(norm_loom_left * self.max_loom_rate, 0.0, self.max_loom_rate))
        else:
            rate_left = 0.0

        for nid in LC4_IDS_LEFT:
            rates[nid] = rate_left

        # 2. Right Loom Detection (triggers left steering downstream)
        if d_right < self.safe_dist:
            norm_loom_right = (self.safe_dist - max(d_right, self.crit_dist)) / span
            rate_right = float(np_clip(norm_loom_right * self.max_loom_rate, 0.0, self.max_loom_rate))
        else:
            rate_right = 0.0

        for nid in LC4_IDS_RIGHT:
            rates[nid] = rate_right

        if include_extended:
            for nid in LC4_ALL_LEFT_EXTRA:
                rates[nid] = rate_left
            for nid in LC4_ALL_RIGHT_EXTRA:
                rates[nid] = rate_right

        # 3. Forward Locomotion Drive (attenuated when front is blocked)
        front_dist = d_front if d_front is not None else min(d_left, d_right)
        if front_dist > self.crit_dist:
            fwd_factor = float(np_clip((front_dist - self.crit_dist) / span, 0.0, 1.0))
            fwd_rate = self.nominal_fwd_rate * fwd_factor
        else:
            fwd_rate = 0.0

        rates[P9_LEFT] = fwd_rate
        rates[P9_RIGHT] = fwd_rate
        return rates

    def encode_multimodal(
        self,
        d_left: float,
        d_right: float,
        d_front: Optional[float] = None,
        linear_vel: float = 0.0,
        angular_vel: float = 0.0,
        reward_pulse: float = 0.0,
        visual_features: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, float]:
        """Encodes vision (LiDAR + Camera RGB/Optical-Flow), locomotion P9, JO, and taste/olfaction."""
        rates = self.encode_distances(d_left, d_right, d_front, include_extended=True)

        # Proprioceptive & airspeed drive to Johnston's Organ mechanosensory neurons
        motion_intensity = min(1.0, abs(linear_vel) / 0.4 + abs(angular_vel) / 1.2)
        jo_rate = 25.0 + 95.0 * motion_intensity
        for nid in JO_MECHANOSENSORY_ALL:
            rates[nid] = jo_rate

        # Camera "Second Eyes" fusion (optical flow + color cue valence)
        vf = visual_features or {}
        flow_l = float(vf.get("flow_expansion_left", 0.0))
        flow_r = float(vf.get("flow_expansion_right", 0.0))
        green_l = float(vf.get("green_left", 0.0))
        green_r = float(vf.get("green_right", 0.0))
        red_l = float(vf.get("red_left", 0.0))
        red_r = float(vf.get("red_right", 0.0))

        vis_loom_l = min(1.0, flow_l * 0.8 + red_l * 0.7) * self.max_loom_rate
        vis_loom_r = min(1.0, flow_r * 0.8 + red_r * 0.7) * self.max_loom_rate
        for nid in VISUAL_MOTION_UPSTREAM_LEFT:
            rates[nid] = max(rates.get(nid, 0.0), vis_loom_l)
        for nid in VISUAL_MOTION_UPSTREAM_RIGHT:
            rates[nid] = max(rates.get(nid, 0.0), vis_loom_r)
        if vis_loom_l > 0.0:
            for nid in LC4_IDS_LEFT:
                rates[nid] = min(self.max_loom_rate * 1.25, rates.get(nid, 0.0) + vis_loom_l * 0.5)
        if vis_loom_r > 0.0:
            for nid in LC4_IDS_RIGHT:
                rates[nid] = min(self.max_loom_rate * 1.25, rates.get(nid, 0.0) + vis_loom_r * 0.5)

        premotor_l = min(140.0, green_l * 110.0 + red_r * 90.0)
        premotor_r = min(140.0, green_r * 110.0 + red_l * 90.0)
        for nid in VISUAL_APPROACH_PREMOTOR_LEFT:
            rates[nid] = premotor_l
        for nid in VISUAL_APPROACH_PREMOTOR_RIGHT:
            rates[nid] = premotor_r

        # Taste / Olfactory + Visual Beacon anticipatory valence modulation
        visual_sugar = min(1.0, green_l + green_r) * 0.65
        visual_bitter = min(1.0, red_l + red_r) * 0.65
        sugar_rate = max(
            160.0 * min(1.0, reward_pulse) if reward_pulse > 0.05 else 0.0,
            130.0 * visual_sugar,
        )
        bitter_rate = max(
            180.0 * min(1.0, abs(reward_pulse)) if reward_pulse < -0.05 else 0.0,
            140.0 * visual_bitter,
        )
        front_d = d_front if d_front is not None else min(d_left, d_right)
        if front_d <= self.crit_dist:
            bitter_rate = max(bitter_rate, 140.0)

        for nid in SUGAR_GRNS_ALL:
            rates[nid] = sugar_rate
        for nid in APPETITIVE_PAM_PATHWAY:
            rates[nid] = sugar_rate * 0.85
        for nid in BITTER_GRNS_ALL:
            rates[nid] = bitter_rate
        for nid in AVERSIVE_PPL1_PATHWAY:
            rates[nid] = bitter_rate * 0.85
        for nid in OR56A_AVERSIVE:
            rates[nid] = bitter_rate * 0.8

        return rates

    @staticmethod
    def extract_sector_distances(
        scan_ranges: Iterable[float],
        angle_min: float,
        angle_increment: float,
        range_min: float = 0.10,
        range_max: float = 15.0,
    ) -> Tuple[float, float, float]:
        """Extract (d_left, d_right, d_front) from forward-hemisphere LaserScan rays."""
        if not scan_ranges:
            return 0.0, 0.0, 0.0

        left_ranges: List[float] = []
        right_ranges: List[float] = []
        front_ranges: List[float] = []
        forward_hemi_valid = 0

        for i, r in enumerate(scan_ranges):
            try:
                rv = float(r)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(rv) or rv < 0.0:
                continue

            angle = float(angle_min) + i * float(angle_increment)
            # Only inspect rays inside the forward navigation hemisphere [-90 deg, +90 deg]
            if angle < -1.5708 or angle > 1.5708:
                continue

            forward_hemi_valid += 1
            eff_r = max(0.01, rv) if rv < range_min else min(rv, float(range_max))

            if -0.2618 <= angle <= 0.2618:
                front_ranges.append(eff_r)
            elif 0.2618 < angle <= 1.5708:
                left_ranges.append(eff_r)
            elif -1.5708 <= angle < -0.2618:
                right_ranges.append(eff_r)

        if forward_hemi_valid == 0:
            return 0.0, 0.0, 0.0

        d_l = min(left_ranges) if left_ranges else float(range_max)
        d_r = min(right_ranges) if right_ranges else float(range_max)
        d_f = min(front_ranges) if front_ranges else min(d_l, d_r)
        return d_l, d_r, d_f

    def encode_laserscan(self, scan_ranges, angle_min: float, angle_increment: float,
                         range_min: float = 0.10, range_max: float = 15.0) -> Dict[int, float]:
        """Process 2D LiDAR range array into biological sensory Poisson rates."""
        d_l, d_r, d_f = self.extract_sector_distances(
            scan_ranges, angle_min, angle_increment, range_min=range_min, range_max=range_max
        )
        return self.encode_distances(d_l, d_r, d_f)
