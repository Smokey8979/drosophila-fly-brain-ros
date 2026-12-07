"""
Adaptive Learning & Persistent Episodic Memory Subsystem for the Drosophila Robot.

Provides an associative, bounded, thread-safe learning layer alongside the 138k connectome:
  - ConnectomeLearner: Adapts proactive clearance thresholds and directional biases
    without corrupting safety invariants.
  - EpisodicMemory: Stores structured, verifiable episodic records of obstacle encounters,
    clearances, actions, outcomes, and derived empirical lessons.
"""

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class EpisodicMemory:
    """Bounded, thread-safe episodic memory store for significant behavioral experiences."""

    def __init__(self, max_episodes: int = 150):
        self.max_episodes = int(max_episodes)
        self._lock = threading.RLock()
        self.episodes: List[Dict[str, Any]] = []
        self._current_episode: Optional[Dict[str, Any]] = None
        self._seq_counter: int = 0

    def _next_episode_id(self) -> str:
        with self._lock:
            self._seq_counter += 1
            return f"ep_{int(time.time() * 1000) % 10000000:07d}_{self._seq_counter:04d}"

    def start_episode(self, trigger: str, d_front: float, d_left: float, d_right: float) -> str:
        """Initiate tracking of a significant navigational episode."""
        with self._lock:
            ep_id = self._next_episode_id()
            self._current_episode = {
                "episode_id": ep_id,
                "timestamp": round(time.time(), 3),
                "trigger": trigger,
                "initial_clearances": {
                    "front": round(float(d_front), 2),
                    "left": round(float(d_left), 2),
                    "right": round(float(d_right), 2),
                },
                "min_clearance_reached": round(min(d_front, d_left, d_right), 2),
                "safety_transitions": ["NOMINAL"],
                "actions_taken": [],
                "chosen_direction": 0,  # +1 Left, -1 Right, 0 Straight
                "outcome": "UNRESOLVED",
                "reward": 0.0,
                "parameter_updates": {},
                "lesson": "",
            }
            return ep_id

    def update_current(self, d_front: float, d_left: float, d_right: float,
                       safety_status: str, action: str, direction: int = 0):
        """Update active episode with ongoing measurements and transitions."""
        with self._lock:
            if self._current_episode is None:
                return

            d_min = min(d_front, d_left, d_right)
            if d_min < self._current_episode["min_clearance_reached"]:
                self._current_episode["min_clearance_reached"] = round(float(d_min), 2)

            if (not self._current_episode["safety_transitions"]
                    or self._current_episode["safety_transitions"][-1] != safety_status):
                self._current_episode["safety_transitions"].append(safety_status)

            if action and (not self._current_episode["actions_taken"]
                           or self._current_episode["actions_taken"][-1] != action):
                self._current_episode["actions_taken"].append(action)

            if direction != 0:
                self._current_episode["chosen_direction"] = direction

    def record_standalone_event(
        self,
        trigger: str,
        outcome: str,
        reward: float,
        parameter_updates: Dict[str, float],
        lesson: str,
        d_front: float = 2.0,
        d_left: float = 2.0,
        d_right: float = 2.0,
    ) -> Dict[str, Any]:
        """Commit an immediate feedback episode without clobbering active navigation state."""
        with self._lock:
            ep_id = self._next_episode_id()
            ep = {
                "episode_id": ep_id,
                "timestamp": round(time.time(), 3),
                "trigger": trigger,
                "initial_clearances": {
                    "front": round(float(d_front), 2),
                    "left": round(float(d_left), 2),
                    "right": round(float(d_right), 2),
                },
                "min_clearance_reached": round(min(d_front, d_left, d_right), 2),
                "safety_transitions": [trigger],
                "actions_taken": [outcome],
                "chosen_direction": 0,
                "outcome": outcome,
                "reward": round(float(reward), 3),
                "parameter_updates": dict(parameter_updates),
                "lesson": lesson,
            }
            self.episodes.append(ep)
            if len(self.episodes) > self.max_episodes:
                self.episodes.pop(0)
            return ep

    def end_episode(self, outcome: str, reward: float, parameter_updates: Dict[str, float],
                    lesson: str = "") -> Optional[Dict[str, Any]]:
        """Conclude active episode, assign outcome and store to bounded memory buffer."""
        with self._lock:
            if self._current_episode is None:
                return None

            ep = self._current_episode
            ep["outcome"] = outcome
            ep["reward"] = round(float(reward), 3)
            ep["parameter_updates"] = dict(parameter_updates)

            if not lesson:
                dir_str = "left" if ep["chosen_direction"] > 0 else ("right" if ep["chosen_direction"] < 0 else "forward")
                init_f = ep["initial_clearances"]["front"]
                min_c = ep["min_clearance_reached"]
                if outcome == "PASS_SUCCESS":
                    lesson = (
                        f"Approached front obstacle ({init_f}m); executed {dir_str} avoidance; "
                        f"cleared successfully with minimum clearance {min_c}m."
                    )
                elif outcome == "HARD_STOP_OVERRIDE":
                    lesson = (
                        f"Approached front obstacle ({init_f}m); clearance collapsed to {min_c}m "
                        f"triggering emergency hard stop. Requires earlier steering initiation."
                    )
                elif outcome == "SAFETY_BLOCKED":
                    lesson = (
                        f"Front obstructed ({init_f}m) with restricted side clearances "
                        f"(min {min_c}m). Both passage sides inadequate."
                    )
                else:
                    lesson = f"Navigational encounter finished with outcome: {outcome}."

            ep["lesson"] = lesson
            self.episodes.append(ep)
            if len(self.episodes) > self.max_episodes:
                self.episodes.pop(0)

            self._current_episode = None
            return ep

    def find_matching_episode(self, d_front: float, d_left: float, d_right: float,
                              dist_threshold: float = 0.50) -> Tuple[Optional[Dict[str, Any]], float]:
        """Find the most similar historical encounter based on normalized clearance features."""
        with self._lock:
            if not self.episodes:
                return None, 0.0

            best_ep = None
            best_dist = float("inf")
            query = np.array([d_front, d_left, d_right], dtype=np.float32)

            for ep in reversed(self.episodes[-30:]):
                c = ep.get("initial_clearances", {})
                f, l, r = c.get("front", 5.0), c.get("left", 5.0), c.get("right", 5.0)
                target = np.array([f, l, r], dtype=np.float32)
                dist = float(np.linalg.norm(query - target))
                if dist < best_dist:
                    best_dist = dist
                    best_ep = ep

            if best_ep is not None and best_dist < dist_threshold:
                sim = max(0.0, 1.0 - (best_dist / dist_threshold))
                return dict(best_ep), round(sim, 2)

            return None, 0.0

    def consolidate(self) -> Dict[str, Any]:
        """Extract recurrent patterns and statistical metrics across stored episodes."""
        with self._lock:
            if not self.episodes:
                return {
                    "total_episodes": 0,
                    "success_rate": 0.0,
                    "left_success_count": 0,
                    "right_success_count": 0,
                    "mean_clearance": 0.0,
                    "summary": "No episodic memories recorded yet.",
                }

            n = len(self.episodes)
            successes = [ep for ep in self.episodes if ep.get("outcome") == "PASS_SUCCESS"]
            hard_stops = [ep for ep in self.episodes if ep.get("outcome") == "HARD_STOP_OVERRIDE"]
            blocked = [ep for ep in self.episodes if ep.get("outcome") == "SAFETY_BLOCKED"]

            left_succ = sum(1 for ep in successes if ep.get("chosen_direction", 0) > 0)
            right_succ = sum(1 for ep in successes if ep.get("chosen_direction", 0) < 0)

            min_clearances = [ep.get("min_clearance_reached", 0.0) for ep in self.episodes]
            mean_clearance = float(np.mean(min_clearances)) if min_clearances else 0.0

            summary = (
                f"Consolidated {n} episodes: {len(successes)} successful passes "
                f"({len(successes)/n*100:.1f}%), {len(hard_stops)} hard stops, {len(blocked)} blocked corridors. "
                f"Directional pass ratio: Left={left_succ}, Right={right_succ}. "
                f"Average minimum clearance: {mean_clearance:.2f}m."
            )

            return {
                "total_episodes": n,
                "success_rate": round(len(successes) / n, 3),
                "left_success_count": left_succ,
                "right_success_count": right_succ,
                "hard_stop_count": len(hard_stops),
                "blocked_count": len(blocked),
                "mean_clearance": round(mean_clearance, 2),
                "summary": summary,
            }

    def to_dict(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(ep) for ep in self.episodes]

    def load_dict(self, episodes_list: List[Dict[str, Any]]):
        with self._lock:
            self.episodes = [dict(ep) for ep in episodes_list[-self.max_episodes:]]
            self._current_episode = None


class ConnectomeLearner:
    """Bounded, Thread-Safe Adaptive Navigation Policy & Reinforcement Subsystem."""

    def __init__(
        self,
        eta_steer: float = 0.04,
        eta_dir: float = 0.06,
        max_delta_steer: float = 0.50,
        max_dir_bias: float = 0.30,
    ):
        self._lock = threading.RLock()
        self.eta_steer = float(eta_steer)
        self.eta_dir = float(eta_dir)
        self.max_delta_steer = float(max_delta_steer)
        self.max_dir_bias = float(max_dir_bias)

        # Learned Policy Parameters (Persisted)
        self.delta_steer_dist: float = 0.0
        self.w_dir_bias: float = 0.0
        self.speed_factor: float = 1.0

        # Accounting & Statistics
        self.total_learning_steps: int = 0
        self.cumulative_reward: float = 0.0
        self.age_cycles: int = 0
        self.sleep_consolidation_cycles: int = 0
        self.last_update_delta: Dict[str, float] = {}
        self.last_reward_pulse: float = 0.0

        # Episode Tracker
        self.episodic_memory = EpisodicMemory()
        self.in_encounter: bool = False
        self._in_critical_latch: bool = False
        self._clean_pass_streak: int = 0

    def get_developmental_stage(self) -> str:
        """Compute maturation stage from lifetime experience and sleep consolidations."""
        with self._lock:
            if self.sleep_consolidation_cycles >= 3 or self.total_learning_steps >= 40:
                return "MATURE"
            if self.total_learning_steps >= 10 or self.sleep_consolidation_cycles >= 1:
                return "CONDITIONED"
            if self.age_cycles >= 30 or self.total_learning_steps >= 2:
                return "EXPLORATORY"
            return "NAIVE"

    def get_developmental_eta(self) -> float:
        """Juvenile flies exhibit higher plasticity that stabilizes as circuits mature."""
        stage = self.get_developmental_stage()
        return {
            "NAIVE": 0.035,
            "EXPLORATORY": 0.030,
            "CONDITIONED": 0.022,
            "MATURE": 0.015,
        }.get(stage, 0.025)

    def tick_age(self, steps: int = 1):
        with self._lock:
            self.age_cycles += int(max(0, steps))

    def consolidate_during_sleep(self, brain_engine: Optional[Any] = None) -> Dict[str, Any]:
        """Replay salient episodes and run synaptic homeostasis during ASLEEP consolidation."""
        with self._lock:
            summary = self.episodic_memory.consolidate()
            self.sleep_consolidation_cycles += 1
            if brain_engine is not None and hasattr(brain_engine, "apply_three_factor_plasticity"):
                # Net valence replay + Synaptic Homeostasis (SHY) renormalization
                recent = self.episodic_memory.episodes[-15:]
                net_rew = sum(float(ep.get("reward", 0.0)) for ep in recent)
                replay_da = float(np.clip(net_rew / max(1, len(recent)), -1.5, 1.5))
                brain_engine.apply_three_factor_plasticity(
                    dopamine_signal=replay_da,
                    eta=self.get_developmental_eta() * 0.5,
                    decay=0.005,
                )
            summary["sleep_consolidation_cycles"] = self.sleep_consolidation_cycles
            summary["developmental_stage"] = self.get_developmental_stage()
            return summary

    def reset_learning(self, weights_only: bool = False):
        """Reset learned parameters to pristine factory baseline."""
        with self._lock:
            self.delta_steer_dist = 0.0
            self.w_dir_bias = 0.0
            self.speed_factor = 1.0
            self.last_update_delta = {}
            self.last_reward_pulse = 0.0
            self._clean_pass_streak = 0
            if not weights_only:
                self.total_learning_steps = 0
                self.cumulative_reward = 0.0
                self.age_cycles = 0
                self.sleep_consolidation_cycles = 0
                self.episodic_memory = EpisodicMemory()
                self.in_encounter = False
                self._in_critical_latch = False

    def get_effective_steer_threshold(self, base_steer_dist: float = 1.50) -> float:
        """Returns proactive steering threshold including learned clearance margin."""
        with self._lock:
            return base_steer_dist + self.delta_steer_dist

    def modulate_command(
        self,
        raw_vx: float,
        raw_wz: float,
        d_front: float,
        d_left: float,
        d_right: float,
    ) -> Tuple[float, float]:
        """Apply learned policy parameters to connectome motor output."""
        with self._lock:
            min_d = min(d_front, d_left, d_right)
            adapted_vx = raw_vx * self.speed_factor if min_d < 1.50 else raw_vx
            if abs(raw_wz) > 0.01:
                adapted_wz = raw_wz + self.w_dir_bias * abs(raw_wz)
            else:
                adapted_wz = raw_wz
            return adapted_vx, adapted_wz

    def step(
        self,
        d_front: float,
        d_left: float,
        d_right: float,
        safety_status: str,
        active_direction: int,
    ) -> Dict[str, Any]:
        """Perform one learning step, evaluate outcomes, and update policy parameters."""
        with self._lock:
            d_min = min(d_front, d_left, d_right)
            step_reward = 0.0
            updates: Dict[str, float] = {}
            self.last_reward_pulse *= 0.85

            # Clear critical latch once robot recovers away from critical zone
            if safety_status not in ("SAFETY_OVERRIDE_OBSTACLE", "SAFETY_BLOCKED") and d_min > 0.35:
                self._in_critical_latch = False

            # 1. Detect encounter start / track active encounter
            if not self.in_encounter and not self._in_critical_latch and d_min <= 1.80:
                self.in_encounter = True
                trigger = "SUDDEN_PROXIMITY" if safety_status == "SAFETY_OVERRIDE_OBSTACLE" else "OBSTACLE_APPROACH"
                self.episodic_memory.start_episode(trigger, d_front, d_left, d_right)

            if self.in_encounter:
                action_desc = "STEER_LEFT" if active_direction > 0 else ("STEER_RIGHT" if active_direction < 0 else "FORWARD")
                self.episodic_memory.update_current(
                    d_front, d_left, d_right, safety_status, action_desc, active_direction
                )

            # 2. Reward / Penalty Computation
            if safety_status == "NOMINAL":
                step_reward += 0.02
            elif safety_status == "SAFETY_SLOWDOWN":
                step_reward -= 0.05
            elif safety_status == "SAFETY_AVOIDANCE":
                step_reward -= 0.08
            elif safety_status == "SAFETY_BLOCKED":
                step_reward -= 0.50
            elif safety_status == "SAFETY_OVERRIDE_OBSTACLE":
                step_reward -= 1.00

            # 3. Parameter Update on Near-Collision or Trap (Aversive Learning)
            if safety_status in ("SAFETY_OVERRIDE_OBSTACLE", "SAFETY_BLOCKED"):
                self._clean_pass_streak = 0
                old_steer = self.delta_steer_dist
                self.delta_steer_dist = min(self.max_delta_steer, self.delta_steer_dist + self.eta_steer)
                ds = round(self.delta_steer_dist - old_steer, 4)
                if abs(ds) > 1e-6:
                    updates["delta_steer_dist"] = ds

                old_sp = self.speed_factor
                self.speed_factor = max(0.60, self.speed_factor - 0.05)
                dsp = round(self.speed_factor - old_sp, 4)
                if abs(dsp) > 1e-6:
                    updates["speed_factor"] = dsp

                if active_direction != 0:
                    old_dir = self.w_dir_bias
                    self.w_dir_bias = float(np.clip(
                        self.w_dir_bias - self.eta_dir * active_direction,
                        -self.max_dir_bias, self.max_dir_bias
                    ))
                    ddb = round(self.w_dir_bias - old_dir, 4)
                    if abs(ddb) > 1e-6:
                        updates["w_dir_bias"] = ddb

            # 4. Detect Encounter Conclusion & Reward Positive Passage
            if self.in_encounter and d_min > 2.0 and safety_status == "NOMINAL":
                min_c = 2.0
                if self.episodic_memory._current_episode:
                    min_c = self.episodic_memory._current_episode.get("min_clearance_reached", 2.0)
                self.in_encounter = False

                if min_c <= 0.50:
                    self._clean_pass_streak = 0
                    near_miss_margin = round(self.eta_steer * 0.5 * ((0.50 - min_c) / 0.25), 4)
                    old_steer = self.delta_steer_dist
                    self.delta_steer_dist = min(self.max_delta_steer, self.delta_steer_dist + near_miss_margin)
                    ds = round(self.delta_steer_dist - old_steer, 4)
                    if abs(ds) > 1e-6:
                        updates["delta_steer_dist"] = ds
                    clear_reward = 0.50
                    step_reward += clear_reward
                    self.episodic_memory.end_episode(
                        "PASS_SUCCESS", clear_reward, updates,
                        lesson=f"Cleared obstacle with close near-miss (min clearance {min_c}m <= 0.50m). Proactively expanded steering margin."
                    )
                else:
                    self._clean_pass_streak += 1
                    clear_reward = 1.50
                    step_reward += clear_reward

                    if active_direction != 0:
                        old_dir = self.w_dir_bias
                        self.w_dir_bias = float(np.clip(
                            self.w_dir_bias + (self.eta_dir * 0.5) * active_direction,
                            -self.max_dir_bias, self.max_dir_bias
                        ))
                        ddb = round(self.w_dir_bias - old_dir, 4)
                        if abs(ddb) > 1e-6:
                            updates["w_dir_bias"] = ddb

                    # Gentle homeostatic relaxation toward baseline after repeated clean passes
                    if self._clean_pass_streak >= 5:
                        old_sp = self.speed_factor
                        self.speed_factor = min(1.0, round(self.speed_factor + 0.02, 4))
                        dsp = round(self.speed_factor - old_sp, 4)
                        if abs(dsp) > 1e-6:
                            updates["speed_factor"] = dsp

                    self.episodic_memory.end_episode("PASS_SUCCESS", clear_reward, updates)
            elif self.in_encounter and safety_status == "SAFETY_OVERRIDE_OBSTACLE":
                self.in_encounter = False
                self._in_critical_latch = True
                self.episodic_memory.end_episode("HARD_STOP_OVERRIDE", -1.0, updates)
            elif self.in_encounter and safety_status == "SAFETY_BLOCKED":
                self.in_encounter = False
                self._in_critical_latch = True
                self.episodic_memory.end_episode("SAFETY_BLOCKED", -0.5, updates)

            self.cumulative_reward += step_reward
            if updates:
                self.total_learning_steps += 1
                self.last_update_delta = updates

            return {
                "step_reward": round(step_reward, 3),
                "cumulative_reward": round(self.cumulative_reward, 3),
                "delta_steer_dist": round(self.delta_steer_dist, 3),
                "effective_steer_threshold": round(self.get_effective_steer_threshold(), 3),
                "w_dir_bias": round(self.w_dir_bias, 3),
                "speed_factor": round(self.speed_factor, 2),
                "updates": updates,
                "in_encounter": self.in_encounter,
            }

    def apply_feedback(self, reward: float, note: str = "") -> Dict[str, Any]:
        """Apply explicit signed reinforcement feedback without disturbing ongoing encounters."""
        if isinstance(reward, bool) or not isinstance(reward, (int, float)) or math.isnan(reward) or math.isinf(reward):
            raise ValueError(f"Invalid reward value: {reward}. Must be a finite number.")

        with self._lock:
            clipped_reward = float(np.clip(reward, -2.0, 2.0))
            self.cumulative_reward += clipped_reward
            self.last_reward_pulse = float(np.clip(clipped_reward / 2.0, -1.0, 1.0))
            updates: Dict[str, float] = {}

            if clipped_reward > 0:
                old_sp = self.speed_factor
                self.speed_factor = min(1.0, round(self.speed_factor + 0.03 * clipped_reward, 4))
                if abs(self.speed_factor - old_sp) > 1e-4:
                    updates["speed_factor"] = round(self.speed_factor - old_sp, 4)
                outcome = "MANUAL_REWARD"
                lesson = note or f"Manual reward ({clipped_reward:+.2f}). Reinforcing efficient traversal."
            elif clipped_reward < 0:
                old_steer = self.delta_steer_dist
                steer_inc = round(self.eta_steer * abs(clipped_reward), 4)
                self.delta_steer_dist = min(self.max_delta_steer, round(self.delta_steer_dist + steer_inc, 4))
                if abs(self.delta_steer_dist - old_steer) > 1e-4:
                    updates["delta_steer_dist"] = round(self.delta_steer_dist - old_steer, 4)

                old_sp = self.speed_factor
                self.speed_factor = max(0.60, round(self.speed_factor - 0.04 * abs(clipped_reward), 4))
                if abs(self.speed_factor - old_sp) > 1e-4:
                    updates["speed_factor"] = round(self.speed_factor - old_sp, 4)
                outcome = "MANUAL_PUNISH"
                lesson = note or f"Manual punishment ({clipped_reward:+.2f}). Proactively expanded steering margin."
            else:
                outcome = "NEUTRAL_FEEDBACK"
                lesson = note or "Neutral feedback (0.00). No parameter adjustments."

            self.total_learning_steps += 1
            self.last_update_delta = updates

            ep = self.episodic_memory.record_standalone_event(
                trigger="MANUAL_FEEDBACK",
                outcome=outcome,
                reward=clipped_reward,
                parameter_updates=updates,
                lesson=lesson,
            )

            return {
                "status": "APPLIED",
                "reward": round(clipped_reward, 3),
                "cumulative_reward": round(self.cumulative_reward, 3),
                "delta_steer_dist": round(self.delta_steer_dist, 4),
                "effective_steer_threshold": round(self.get_effective_steer_threshold(), 4),
                "speed_factor": round(self.speed_factor, 4),
                "w_dir_bias": round(self.w_dir_bias, 4),
                "total_learning_steps": self.total_learning_steps,
                "updates": updates,
                "lesson": lesson,
                "episode_id": ep["episode_id"],
            }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize complete learning state and episodic memory safely."""
        with self._lock:
            return {
                "delta_steer_dist": self.delta_steer_dist,
                "w_dir_bias": self.w_dir_bias,
                "speed_factor": self.speed_factor,
                "total_learning_steps": self.total_learning_steps,
                "cumulative_reward": self.cumulative_reward,
                "age_cycles": self.age_cycles,
                "sleep_consolidation_cycles": self.sleep_consolidation_cycles,
                "developmental_stage": self.get_developmental_stage(),
                "last_update_delta": dict(self.last_update_delta),
                "episodes": self.episodic_memory.to_dict(),
            }

    def load_dict(self, data: Dict[str, Any]):
        """Restore learned parameters and episodic memory safely."""
        with self._lock:
            self.delta_steer_dist = float(data.get("delta_steer_dist", 0.0))
            self.w_dir_bias = float(data.get("w_dir_bias", 0.0))
            self.speed_factor = float(data.get("speed_factor", 1.0))
            self.total_learning_steps = int(data.get("total_learning_steps", 0))
            self.cumulative_reward = float(data.get("cumulative_reward", 0.0))
            self.age_cycles = int(data.get("age_cycles", 0))
            self.sleep_consolidation_cycles = int(data.get("sleep_consolidation_cycles", 0))
            self.last_update_delta = dict(data.get("last_update_delta", {}))
            if "episodes" in data:
                self.episodic_memory.load_dict(data["episodes"])
