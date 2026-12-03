"""
Neural Output Decoder for 4-Wheel Differential/Skid-Steer Robot.

Monitors biological descending neuron populations and decodes spike activity
into linear/angular velocity commands (cmd_vel) and independent left/right
wheel pair velocities.
"""

from typing import Any, Dict

try:
    from fly_brain_ros.neuron_metadata import (
        DNA01_LEFT,
        DNA01_RIGHT,
        DNA02_LEFT,
        DNA02_RIGHT,
        GIANT_FIBER_1,
        GIANT_FIBER_2,
        MDN_1,
        MDN_2,
        MDN_3,
        MDN_4,
        P9_ODN1_LEFT,
        P9_ODN1_RIGHT,
    )
except ImportError:
    from neuron_metadata import (  # type: ignore
        DNA01_LEFT,
        DNA01_RIGHT,
        DNA02_LEFT,
        DNA02_RIGHT,
        GIANT_FIBER_1,
        GIANT_FIBER_2,
        MDN_1,
        MDN_2,
        MDN_3,
        MDN_4,
        P9_ODN1_LEFT,
        P9_ODN1_RIGHT,
    )


def np_clip(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


class MotorDecoder:
    """Decodes spike events from descending motor neurons into 4-wheel vehicle commands."""

    def __init__(
        self,
        kv: float = 0.015,
        kw: float = 0.025,
        krev: float = 0.02,
        max_v: float = 0.4,
        max_w: float = 1.0,
        wheel_separation: float = 0.36,
        wheel_radius: float = 0.085,
    ):
        if float(wheel_radius) <= 0.0:
            raise ValueError(f"wheel_radius must be positive, got {wheel_radius}")
        self.kv = float(kv)
        self.kw = float(kw)
        self.krev = float(krev)
        self.max_v = float(max_v)
        self.max_w = float(max_w)
        self.b = float(wheel_separation)
        self.r = float(wheel_radius)

        self.monitored_ids = [
            P9_ODN1_LEFT,
            P9_ODN1_RIGHT,
            DNA01_LEFT,
            DNA02_LEFT,
            DNA01_RIGHT,
            DNA02_RIGHT,
            MDN_1,
            MDN_2,
            MDN_3,
            MDN_4,
            GIANT_FIBER_1,
            GIANT_FIBER_2,
        ]

    def decode_spikes(self, spike_counts_by_id: Dict[int, Any], window_sec: float = 0.1) -> Dict[str, Any]:
        """Decode spike counts across window_sec into chassis velocities and wheel speeds."""
        if float(window_sec) <= 0.0:
            raise ValueError(f"window_sec must be strictly positive, got {window_sec}")
        win = float(window_sec)

        r_fwd_l = float(spike_counts_by_id.get(P9_ODN1_LEFT, 0.0)) / win
        r_fwd_r = float(spike_counts_by_id.get(P9_ODN1_RIGHT, 0.0)) / win

        # Preserves steering polarity contract verified by unit tests:
        # Left DNa activity drives right turn (-wz); Right DNa drives left turn (+wz).
        r_steer_r = (
            float(spike_counts_by_id.get(DNA01_LEFT, 0.0))
            + float(spike_counts_by_id.get(DNA02_LEFT, 0.0))
        ) / win
        r_steer_l = (
            float(spike_counts_by_id.get(DNA01_RIGHT, 0.0))
            + float(spike_counts_by_id.get(DNA02_RIGHT, 0.0))
        ) / win

        r_rev = (
            float(spike_counts_by_id.get(MDN_1, 0.0))
            + float(spike_counts_by_id.get(MDN_2, 0.0))
            + float(spike_counts_by_id.get(MDN_3, 0.0))
            + float(spike_counts_by_id.get(MDN_4, 0.0))
        ) / win

        r_escape = (
            float(spike_counts_by_id.get(GIANT_FIBER_1, 0.0))
            + float(spike_counts_by_id.get(GIANT_FIBER_2, 0.0))
        ) / win

        raw_v_fwd = self.kv * (r_fwd_l + r_fwd_r)
        raw_v_rev = self.krev * (r_rev + 0.5 * r_escape)
        v_x = float(np_clip(raw_v_fwd - raw_v_rev, -self.max_v * 0.5, self.max_v))

        raw_w = self.kw * (r_steer_l - r_steer_r)
        omega_z = float(np_clip(raw_w, -self.max_w, self.max_w))

        v_left = v_x - (omega_z * self.b / 2.0)
        v_right = v_x + (omega_z * self.b / 2.0)

        omega_left = v_left / self.r
        omega_right = v_right / self.r

        return {
            "linear_x": v_x,
            "angular_z": omega_z,
            "v_left_wheels": v_left,
            "v_right_wheels": v_right,
            "omega_left_wheels": omega_left,
            "omega_right_wheels": omega_right,
            "rates": {
                "fwd_left": r_fwd_l,
                "fwd_right": r_fwd_r,
                "steer_left": r_steer_l,
                "steer_right": r_steer_r,
                "reverse": r_rev,
                "escape": r_escape,
            },
        }
