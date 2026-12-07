"""Companion Web Server & Live Neuro-Robotics Laboratory Dashboard.

Provides a modular workstation interface at http://127.0.0.1:5000:
  - Window 1: Live Robot Arena (LiDAR rays, dynamic Gazebo obstacles, trajectory trail, kinematics)
  - Window 2: Scientific 3D Connectome Viewer & Neuron Inspector (138,639-neuron WebGL point cloud,
              anatomical neuropils, real-time spike highlights, exact 64-bit FlyWire inspection)
  - Window 3: Synchronized Sensory -> Brain -> Motor Timeline (rolling real-time strip chart)
  - Window 4: Adaptive Learning & Reinforcement Console (manual Reward/Punish, steer adaptation,
              directional bias, clutter speed factor, episodic memory history, teleop controls)
  - Window 5: Simulated Internal State, Affect & Self-Monitoring (Surprise, Vigilance, Confidence,
              Uncertainty, Fatigue, Valence index)
  - Window 6: Sleep / Wake Lifecycle Console (safe zero-motion halt, atomic checkpointing,
              cryptographic manifest verification)
"""

import argparse
import atexit
import copy
import json
import logging
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from flask import Flask, Response, jsonify, render_template, request

# Configure system paths for repository and package
current_file = Path(__file__).resolve()
if current_file.parents[1].name == "fly_brain_ros":
    workspace_root = current_file.parents[2]
    pkg_root = current_file.parents[1]
else:
    workspace_root = current_file.parents[1]
    pkg_root = workspace_root / "fly_brain_ros"

for _p in (str(workspace_root), str(pkg_root), str(pkg_root / "fly_brain_ros")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from virtual_world.arena import FlyArena
from virtual_world.closed_loop_agent import EmbodiedFlyAgent
from live_lab.interactive_experiments import InteractiveExperimentRunner  # noqa: F401

_logger = logging.getLogger("live_lab.web_server")

# Import ROS 2 & Lifecycle Supervisor
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, LaserScan
    from std_msgs.msg import String
    HAVE_ROS2 = True
except ImportError:
    HAVE_ROS2 = False

try:
    from fly_brain_ros.lifecycle_supervisor import SimulationLifecycleSupervisor
    from fly_brain_ros.neuron_metadata import (
        BIOLOGICAL_METADATA,
        EXTENDED_METADATA,
        get_neuron_info,
        resolve_neuron_name_or_alias,
    )
    from fly_brain_ros.checkpoint_config import (
        DEFAULT_CANONICAL_PATH,
        get_canonical_checkpoint_path,
        validate_checkpoint_file,
    )
    from fly_brain_ros.connectome_spatial_layout import NEUROPILS, generate_spatial_atlas
    from fly_brain_ros.learning_subsystem import ConnectomeLearner, EpisodicMemory  # noqa: F401
    from fly_brain_ros.internal_state import InternalStateManager
    from fly_brain_ros.vision_processor import CompoundEyeVisionProcessor
except ImportError:
    try:
        from lifecycle_supervisor import SimulationLifecycleSupervisor
        from neuron_metadata import (
            BIOLOGICAL_METADATA,
            EXTENDED_METADATA,
            get_neuron_info,
            resolve_neuron_name_or_alias,
        )
        from checkpoint_config import (
            DEFAULT_CANONICAL_PATH,
            get_canonical_checkpoint_path,
            validate_checkpoint_file,
        )
        from connectome_spatial_layout import NEUROPILS, generate_spatial_atlas
        from learning_subsystem import ConnectomeLearner, EpisodicMemory  # noqa: F401
        from internal_state import InternalStateManager
    except ImportError:
        SimulationLifecycleSupervisor = None
        BIOLOGICAL_METADATA = {}
        EXTENDED_METADATA = {}

        def get_neuron_info(fid, idx=None):
            return {
                "flywire_id": str(fid),
                "name": f"Neuron_{fid}",
                "functional_group": "Connectome Interneuron",
                "role": "LIF integration",
            }

        def resolve_neuron_name_or_alias(name):
            return None

        DEFAULT_CANONICAL_PATH = os.environ.get(
            "FLY_BRAIN_CHECKPOINT_PATH",
            str(Path(__file__).resolve().parents[1] / "checkpoints" / "fly_brain_checkpoint.json"),
        )

        def get_canonical_checkpoint_path(p=None):
            return p or DEFAULT_CANONICAL_PATH

        def validate_checkpoint_file(p):
            return os.path.exists(p), "OK" if os.path.exists(p) else "Not found", {}

        def generate_spatial_atlas():
            return np.zeros((138639, 4), dtype=np.float32), []

        NEUROPILS = {}
        ConnectomeLearner = None
        InternalStateManager = None
        CompoundEyeVisionProcessor = None

TOTAL_CONNECTOME_NEURONS = 138639
NEURON_CACHE_TTL_SEC = 0.4
NEURON_CACHE_MAX_ENTRIES = 256

_live_lab_dir = Path(__file__).resolve().parent
static_dir = str(_live_lab_dir / "static")
template_dir = str(_live_lab_dir / "templates")
os.makedirs(static_dir, exist_ok=True)
os.makedirs(template_dir, exist_ok=True)

app = Flask(
    __name__,
    static_folder=static_dir,
    template_folder=template_dir,
    static_url_path="/static",
)

# Cached 3D spatial geometry
cached_spatial_atlas: Optional[np.ndarray] = None
cached_key_neurons: Optional[List[Dict[str, Any]]] = None


def _get_json_body() -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    """Parse optional JSON request body safely without leaking Flask HTML errors."""
    if not request.data:
        return {}, None
    data = request.get_json(force=True, silent=True)
    if data is None or not isinstance(data, dict):
        return None, (jsonify({"status": "error", "message": "Invalid JSON payload"}), 400)
    return data, None


# ---------------------------------------------------------------------------
# ROS 2 Live Simulation Bridge Node
# ---------------------------------------------------------------------------
if HAVE_ROS2:
    class LiveROSDashboardBridge(Node):
        """ROS 2 Node bridging live Gazebo Fortress and Fly Brain Node to web dashboard."""

        def __init__(self):
            super().__init__("live_lab_dashboard_bridge")
            self.lock = threading.Lock()
            self.last_msg_time = 0.0

            # Kinematic and ground truth poses
            self.robot_x = 0.0
            self.robot_y = -6.0
            self.robot_theta = 1.5708
            self.robot_v = 0.0
            self.robot_omega = 0.0
            self.v_left_wheels = 0.0
            self.v_right_wheels = 0.0
            self.trail: List[List[float]] = []

            # Dynamic LiDAR rays and obstacle points
            self.rays: List[Dict[str, Any]] = []
            self.dynamic_obstacle_points: List[List[float]] = []
            self.sector_distances = {"left": 10.0, "right": 10.0, "front": 10.0, "min": 10.0}
            self.last_scan_time = 0.0
            self.scan_metadata: Dict[str, Any] = {}

            # Enriched Telemetry
            self.telemetry: Dict[str, Any] = {
                "status": "INITIALIZING",
                "raw_linear_x": 0.0,
                "raw_angular_z": 0.0,
                "modulated_linear_x": 0.0,
                "modulated_angular_z": 0.0,
                "filtered_linear_x": 0.0,
                "filtered_angular_z": 0.0,
                "linear_x": 0.0,
                "angular_z": 0.0,
                "avoidance_direction": 0,
                "clear_consecutive_cycles": 0,
                "motor_rates": {},
                "network_activity": {},
                "total_neurons": TOTAL_CONNECTOME_NEURONS,
                "is_healthy": True,
                "is_asleep": False,
                "lifecycle_state": "AWAKE",
                "step_duration_sec": 0.0,
                "simulated_step_sec": 0.0,
                "published_cmd_count": 0,
                "scan_received_count": 0,
                "internal_state": {},
                "learning": {},
                "episodic_memory_recent": [],
                "consolidation": {},
                "subnetwork": {},
                "timeline": [],
            }

            # Bounded TTL Neuron Query Cache: key -> (timestamp, data_dict)
            self.neuron_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
            self.vision = CompoundEyeVisionProcessor() if CompoundEyeVisionProcessor else None
            self.last_camera_time = 0.0

            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )

            self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
            self.create_subscription(Image, "/camera/image_raw", self._on_camera, sensor_qos)
            self.create_subscription(Odometry, "/odom", self._on_odom, 10)
            self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
            self.create_subscription(String, "/fly_brain/telemetry", self._on_telemetry, 10)
            self.create_subscription(String, "/fly_brain/neuron_details", self._on_neuron_details, 10)

            self.teleop_cmd_pub = self.create_publisher(Twist, "/fly_brain/teleop_cmd", 10)
            self.control_mode_pub = self.create_publisher(String, "/fly_brain/control_mode", 10)
            self.lifecycle_pub = self.create_publisher(String, "/fly_brain/lifecycle_control", 10)
            self.query_neuron_pub = self.create_publisher(String, "/fly_brain/query_neuron", 10)
            self.learning_feedback_pub = self.create_publisher(String, "/fly_brain/learning_feedback", 10)

        def _on_camera(self, msg: Image):
            if self.vision is None:
                return
            rgb = self.vision.decode_ros_image(msg)
            if rgb is not None:
                self.vision.process_rgb_frame(rgb)
                with self.lock:
                    self.last_camera_time = time.time()

        def _get_cached_neuron(self, key: str, max_age_sec: float = NEURON_CACHE_TTL_SEC) -> Optional[Dict[str, Any]]:
            """Return fresh cached neuron entry if within TTL (must hold self.lock)."""
            entry = self.neuron_cache.get(key)
            if not entry:
                return None
            if isinstance(entry, dict):
                return copy.deepcopy(entry)
            ts, data = entry
            if (time.time() - ts) > max_age_sec:
                return None
            return copy.deepcopy(data)

        def _store_cached_neuron(self, keys: List[str], data: Dict[str, Any]):
            """Store neuron payload under normalized keys with bounded size (must hold self.lock)."""
            now = time.time()
            while len(self.neuron_cache) >= NEURON_CACHE_MAX_ENTRIES:
                oldest_key = next(iter(self.neuron_cache))
                self.neuron_cache.pop(oldest_key, None)
            for k in keys:
                if k:
                    self.neuron_cache[k] = (now, data)

        def _on_odom(self, msg: Odometry):
            with self.lock:
                self.last_msg_time = time.time()
                p = msg.pose.pose.position
                o = msg.pose.pose.orientation
                self.robot_x = float(p.x)
                self.robot_y = float(p.y)

                siny_cosp = 2.0 * (o.w * o.z + o.x * o.y)
                cosy_cosp = 1.0 - 2.0 * (o.y * o.y + o.z * o.z)
                self.robot_theta = math.atan2(siny_cosp, cosy_cosp)
                self.robot_v = float(msg.twist.twist.linear.x)
                self.robot_omega = float(msg.twist.twist.angular.z)

                if not self.trail or (math.hypot(p.x - self.trail[-1][0], p.y - self.trail[-1][1]) > 0.05):
                    self.trail.append([round(p.x, 3), round(p.y, 3)])
                    if len(self.trail) > 300:
                        self.trail.pop(0)

        def _on_scan(self, msg: LaserScan):
            with self.lock:
                now = time.time()
                self.last_msg_time = now
                self.last_scan_time = now
                ranges = msg.ranges
                if not ranges:
                    return

                rays: List[Dict[str, Any]] = []
                dynamic_points: List[List[float]] = []

                angle_min = float(msg.angle_min)
                angle_inc = float(msg.angle_increment)
                r_max = float(getattr(msg, "range_max", 15.0))
                r_min = float(getattr(msg, "range_min", 0.10))

                sensor_offset_x = 0.10
                sensor_x = self.robot_x + sensor_offset_x * math.cos(self.robot_theta)
                sensor_y = self.robot_y + sensor_offset_x * math.sin(self.robot_theta)

                subsample = max(1, len(ranges) // 180)
                for i in range(0, len(ranges), subsample):
                    r = ranges[i]
                    if math.isnan(r) or math.isinf(r) or r < r_min:
                        continue

                    is_hit = bool(r < r_max * 0.98)
                    hit_dist = min(r, r_max)
                    beam_angle = angle_min + i * angle_inc
                    world_angle = self.robot_theta + beam_angle
                    rx = sensor_x + hit_dist * math.cos(world_angle)
                    ry = sensor_y + hit_dist * math.sin(world_angle)

                    rays.append({
                        "angle": round(world_angle, 3),
                        "beam_angle": round(beam_angle, 3),
                        "dist": round(hit_dist, 2),
                        "rx": round(rx, 2),
                        "ry": round(ry, 2),
                        "sx": round(sensor_x, 2),
                        "sy": round(sensor_y, 2),
                        "hit": is_hit,
                    })

                    if is_hit:
                        dynamic_points.append([round(rx, 2), round(ry, 2)])

                self.rays = rays
                self.dynamic_obstacle_points = dynamic_points
                self.scan_metadata = {
                    "timestamp": now,
                    "total_samples": len(ranges),
                    "valid_hits_count": len(dynamic_points),
                    "range_min": r_min,
                    "range_max": r_max,
                    "angle_min": angle_min,
                    "angle_max": float(msg.angle_max),
                    "angle_increment": angle_inc,
                    "sensor_offset_x": sensor_offset_x,
                }

        def _on_cmd_vel(self, msg: Twist):
            with self.lock:
                self.last_msg_time = time.time()
                vx = float(msg.linear.x)
                wz = float(msg.angular.z)
                b = 0.36
                self.v_left_wheels = vx - (wz * b / 2.0)
                self.v_right_wheels = vx + (wz * b / 2.0)

        def _on_telemetry(self, msg: String):
            node_lc = None
            with self.lock:
                self.last_msg_time = time.time()
                try:
                    data = json.loads(msg.data)
                    self.telemetry = data
                    if "sector_distances" in data:
                        self.sector_distances = data["sector_distances"]
                    node_lc = data.get("lifecycle_state", "AWAKE")
                except Exception as exc:
                    _logger.warning("Failed to decode /fly_brain/telemetry JSON: %s", exc)
                    return

            if lifecycle_supervisor is not None and node_lc is not None:
                with lifecycle_supervisor.lock:
                    if node_lc == "AWAKE" and lifecycle_supervisor.current_state in (
                        lifecycle_supervisor.STATE_SLEEPING,
                        lifecycle_supervisor.STATE_RESTORING,
                    ):
                        lifecycle_supervisor._record_transition(
                            lifecycle_supervisor.STATE_AWAKE,
                            "Active connectome telemetry confirmed AWAKE from fly_brain_node.",
                        )
                    elif node_lc == "ASLEEP" and lifecycle_supervisor.current_state != lifecycle_supervisor.STATE_SLEEPING:
                        lifecycle_supervisor._record_transition(
                            lifecycle_supervisor.STATE_SLEEPING,
                            "Node confirmed ASLEEP state.",
                        )

        def _on_neuron_details(self, msg: String):
            with self.lock:
                try:
                    data = json.loads(msg.data)
                    fid = str(data.get("flywire_id", "")).strip()
                    name = str(data.get("name", "")).strip().lower()
                    idx = str(data.get("local_index", "")).strip()
                    query = str(data.get("query", "")).strip()
                    if fid:
                        data["flywire_id"] = fid
                    self._store_cached_neuron([fid, name, idx, query], data)
                except Exception as exc:
                    _logger.warning("Failed to parse /fly_brain/neuron_details payload: %s", exc)

        def publish_teleop_cmd(self, linear_x: float, angular_z: float):
            try:
                msg = Twist()
                msg.linear.x = float(linear_x)
                msg.angular.z = float(angular_z)
                self.teleop_cmd_pub.publish(msg)
            except Exception as exc:
                _logger.warning("publish_teleop_cmd failed: %s", exc)

        def set_control_mode(self, mode_str: str):
            try:
                msg = String()
                msg.data = mode_str
                self.control_mode_pub.publish(msg)
            except Exception as exc:
                _logger.warning("set_control_mode failed: %s", exc)

        def send_lifecycle_command(self, cmd_str: str):
            try:
                msg = String()
                msg.data = cmd_str
                self.lifecycle_pub.publish(msg)
            except Exception as exc:
                _logger.warning("send_lifecycle_command failed: %s", exc)

        def query_neuron(self, identifier: str):
            try:
                msg = String()
                msg.data = str(identifier)
                self.query_neuron_pub.publish(msg)
            except Exception as exc:
                _logger.warning("query_neuron failed: %s", exc)

        def publish_learning_feedback(self, reward: float, note: str = ""):
            try:
                msg = String()
                msg.data = json.dumps({"reward": float(reward), "note": str(note)})
                self.learning_feedback_pub.publish(msg)
            except Exception as exc:
                _logger.warning("publish_learning_feedback failed: %s", exc)


ros_bridge: Optional[Any] = None
_ros_thread: Optional[threading.Thread] = None
_stop_ros_spin = threading.Event()

if HAVE_ROS2:
    try:
        if not rclpy.ok():
            rclpy.init(args=None)
        ros_bridge = LiveROSDashboardBridge()

        def _ros_spin_worker():
            while not _stop_ros_spin.is_set():
                try:
                    if rclpy.ok():
                        rclpy.spin_once(ros_bridge, timeout_sec=0.1)
                    else:
                        break
                except Exception as exc:
                    _logger.debug("ROS spin exited: %s", exc)
                    break

        _ros_thread = threading.Thread(target=_ros_spin_worker, daemon=True)
        _ros_thread.start()
    except Exception as e:
        print(f"[web_server] Notice: ROS 2 bridge fallback: {e}")


def _cleanup_ros():
    _stop_ros_spin.set()
    global _ros_thread
    if _ros_thread is not None and _ros_thread.is_alive():
        try:
            _ros_thread.join(timeout=1.0)
        except Exception:
            pass
    if HAVE_ROS2:
        try:
            if ros_bridge is not None:
                ros_bridge.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


atexit.register(_cleanup_ros)

# Lifecycle supervisor instance
lifecycle_supervisor: Optional[SimulationLifecycleSupervisor] = None
if SimulationLifecycleSupervisor is not None:
    canonical_cp = get_canonical_checkpoint_path()
    lifecycle_supervisor = SimulationLifecycleSupervisor(
        checkpoint_path=canonical_cp,
        ros_bridge_node=ros_bridge,
        initial_state=SimulationLifecycleSupervisor.STATE_AWAKE,
    )

# Authoritative 20m x 20m Learning Lab Arena Geometry (matching learning_lab_arena.world)
ARENA_BOUNDS = {
    "width": 20.0,
    "height": 20.0,
    "min_x": -10.0,
    "max_x": 10.0,
    "min_y": -10.0,
    "max_y": 10.0,
    "walls": [
        {"name": "north", "x1": -10.0, "y1": 10.0, "x2": 10.0, "y2": 10.0, "thickness": 0.2},
        {"name": "south", "x1": -10.0, "y1": -10.0, "x2": 10.0, "y2": -10.0, "thickness": 0.2},
        {"name": "east", "x1": 10.0, "y1": -10.0, "x2": 10.0, "y2": 10.0, "thickness": 0.2},
        {"name": "west", "x1": -10.0, "y1": -10.0, "x2": -10.0, "y2": 10.0, "thickness": 0.2},
    ],
    "fixed_obstacles": [
        {"name": "center_pillar", "type": "cylinder", "x": 0.0, "y": 0.0, "radius": 1.2},
        {"name": "left_pillar", "type": "cylinder", "x": -3.5, "y": -2.0, "radius": 0.8},
        {"name": "right_pillar", "type": "cylinder", "x": 3.5, "y": -2.0, "radius": 0.8},
    ],
    "zones": [
        {"name": "sucrose_reward", "type": "circle", "x": 5.5, "y": 5.5, "radius": 1.8, "color": "rgba(0, 230, 118, 0.22)", "border": "#00e676"},
        {"name": "shock_hazard", "type": "circle", "x": -5.5, "y": 5.5, "radius": 1.8, "color": "rgba(255, 51, 75, 0.22)", "border": "#ff334b"},
    ],
}


# ---------------------------------------------------------------------------
# Standalone Simulation Engine (When ROS / Gazebo is not running)
# ---------------------------------------------------------------------------
class LiveSimulationBackend:
    """Thread-safe embodied fallback simulation for standalone dashboard exploration."""

    def __init__(self, seed: int = 42):
        self.lock = threading.Lock()
        self.arena = FlyArena(width=80.0, height=80.0, dt=0.02, seed=seed)
        self.arena.clear_entities()
        self.arena.add_odor("Odor_Reward", x=22.0, y=22.0, peak=2.0, sigma=24.0)
        self.arena.add_food(x=22.0, y=22.0, radius=7.2, reward=1.0, odor_id="Odor_Reward")
        self.arena.add_hazard(x=-22.0, y=22.0, radius=7.2, penalty=1.0)
        self.arena.add_obstacle(x=0.0, y=0.0, radius=4.8)
        self.arena.add_obstacle(x=-14.0, y=-8.0, radius=3.2)
        self.arena.add_obstacle(x=14.0, y=-8.0, radius=3.2)

        self.agent = EmbodiedFlyAgent(arena=self.arena, seed=seed)
        self.agent.reset(x=0.0, y=-24.0, theta=math.pi / 2.0)

        self.learner = ConnectomeLearner() if ConnectomeLearner else None
        self.internal_state = InternalStateManager() if InternalStateManager else None

        self.is_teaching = False
        self.is_autonomous = True
        self.teacher_v = 0.0
        self.teacher_omega = 0.0
        self.fps = 10.0
        self.step_count = 0
        self.is_asleep = False

        # World-meter state aligned with Gazebo ARENA_BOUNDS [-10, +10]
        self.x = 0.0
        self.y = -6.0
        self.theta = math.pi / 2.0
        self.v = 0.0
        self.omega = 0.0
        self.sector_distances = {"left": 10.0, "right": 10.0, "front": 10.0, "min": 10.0}
        self.rays: List[Dict[str, Any]] = []
        self.obstacle_points: List[List[float]] = []
        self.trail: deque = deque(maxlen=250)
        self.motor_rates: Dict[str, float] = {}
        self.subnetwork: Dict[str, Any] = {}
        self.last_step_time = 0.0

        self._bg_stop = threading.Event()
        self._bg_thread: Optional[threading.Thread] = None

    def start_background_loop(self, hz: float = 10.0):
        """Start daemon loop that advances standalone simulation when ROS is offline."""
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._bg_stop.clear()
        period = max(0.02, 1.0 / hz)

        def _worker():
            while not self._bg_stop.is_set():
                is_ros_live = HAVE_ROS2 and (ros_bridge is not None) and (time.time() - ros_bridge.last_msg_time < 3.0)
                if not is_ros_live:
                    try:
                        self.step()
                    except Exception as exc:
                        _logger.warning("Standalone simulation step error: %s", exc)
                self._bg_stop.wait(period)

        self._bg_thread = threading.Thread(target=_worker, daemon=True)
        self._bg_thread.start()

    def stop_background_loop(self):
        self._bg_stop.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=1.0)

    def step(self):
        """Advance standalone agent by one control step under thread lock."""
        global lifecycle_supervisor
        lc_status = lifecycle_supervisor.get_status() if lifecycle_supervisor else {}
        asleep = bool(self.is_asleep or lc_status.get("lifecycle_state") in ("SLEEPING", "ASLEEP"))

        with self.lock:
            if asleep:
                self.v = 0.0
                self.omega = 0.0
                return

            if self.is_teaching:
                spikes = {
                    "DNp09": max(0.0, self.teacher_v * 120.0),
                    "DNa01_left": 20.0 + max(0.0, self.teacher_omega * 18.0),
                    "DNa01_right": 20.0 + max(0.0, -self.teacher_omega * 18.0),
                    "DNa02_left": 10.0,
                    "DNa02_right": 10.0,
                    "PER": 0.0,
                }
                next_obs, _, _, info = self.arena.step(spikes)
                self.agent.last_obs = next_obs
            else:
                next_obs, _, _, info = self.agent.step()

            self.step_count += 1
            self.last_step_time = time.time()

            # Convert arena coordinates (80x80 cm) to gazebo arena meters (20x20 m -> 4 cm = 1 m)
            self.x = round(float(info["x"]) / 4.0, 3)
            self.y = round(float(info["y"]) / 4.0, 3)
            self.theta = round(float(info["theta"]), 3)
            self.v = round(float(info["v"]) / 20.0, 3)
            self.omega = round(float(info["omega"]), 3)

            if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 0.05:
                self.trail.append([self.x, self.y])

            distances_m = [float(d) / 4.0 for d in next_obs["vision"]["distances"]]
            angles = self.arena.sensors.eyes.angles
            half_n = len(distances_m) // 2
            d_right = round(min(distances_m[:half_n]) if half_n > 0 else 10.0, 2)
            d_left = round(min(distances_m[half_n:]) if half_n > 0 else 10.0, 2)
            mid_lo = max(0, half_n - 2)
            mid_hi = min(len(distances_m), half_n + 2)
            d_front = round(min(distances_m[mid_lo:mid_hi]) if mid_hi > mid_lo else 10.0, 2)
            d_min = min(d_left, d_right, d_front)
            self.sector_distances = {"left": d_left, "right": d_right, "front": d_front, "min": d_min}

            sx = self.x + 0.10 * math.cos(self.theta)
            sy = self.y + 0.10 * math.sin(self.theta)
            rays = []
            hits = []
            max_r = float(self.arena.sensors.eyes.max_range) / 4.0
            for dist_m, rel_ang in zip(distances_m, angles):
                w_ang = self.theta + float(rel_ang)
                rx = sx + dist_m * math.cos(w_ang)
                ry = sy + dist_m * math.sin(w_ang)
                is_hit = dist_m < (max_r * 0.95)
                rays.append({
                    "angle": round(w_ang, 3),
                    "beam_angle": round(float(rel_ang), 3),
                    "dist": round(dist_m, 2),
                    "rx": round(rx, 2),
                    "ry": round(ry, 2),
                    "sx": round(sx, 2),
                    "sy": round(sy, 2),
                    "hit": is_hit,
                })
                if is_hit:
                    hits.append([round(rx, 2), round(ry, 2)])
            self.rays = rays
            self.obstacle_points = hits

            lc4_l = float(self.agent.visual_circuit.lc4_left_rate)
            lc4_r = float(self.agent.visual_circuit.lc4_right_rate)
            self.motor_rates = {
                "fwd_left": round(self.v * 20.0, 2),
                "fwd_right": round(self.v * 20.0, 2),
                "turn_left": round(max(0.0, self.omega * 10.0), 2),
                "turn_right": round(max(0.0, -self.omega * 10.0), 2),
                "lc4_left": round(lc4_l, 2),
                "lc4_right": round(lc4_r, 2),
            }

            if self.internal_state is not None:
                self.internal_state.step(
                    d_front=d_front,
                    d_left=d_left,
                    d_right=d_right,
                    active_spike_count=int(24 + lc4_l + lc4_r),
                    safety_status="NOMINAL",
                    episodic_memory=self.learner.episodic_memory if self.learner else None,
                )

            # Build grounded active_nodes using real local indices from key connectome groups
            active_nodes = []
            for fid_key in (600, 601, 2000, 2001, 2002, 50000, 75000, 100000, 120000):
                active_nodes.append({"local_index": fid_key, "name": f"N_{fid_key}", "voltage": -48.5})

            self.subnetwork = {
                "active_nodes": active_nodes,
                "total_spikes": int(len(active_nodes) + round(lc4_l + lc4_r)),
                "neuropil_spikes": {
                    "1": int(12 + round(lc4_l)),
                    "2": int(12 + round(lc4_r)),
                    "3": int(18 + abs(round(self.omega * 10))),
                    "4": 14,
                    "5": 8,
                    "6": int(20 + round(self.v * 30)),
                    "7": 45,
                },
            }

    def get_state(self) -> Dict[str, Any]:
        """Compile complete thread-safe telemetry state snapshot for client visualization."""
        global ros_bridge, lifecycle_supervisor
        is_ros = HAVE_ROS2 and (ros_bridge is not None) and (time.time() - ros_bridge.last_msg_time < 3.0)

        # 1. Live ROS 2 / Gazebo Telemetry (deep-copied under lock)
        if is_ros:
            with ros_bridge.lock:
                tel = copy.deepcopy(ros_bridge.telemetry)
                sector_dist = dict(ros_bridge.sector_distances)
                rays_copy = [dict(r) for r in ros_bridge.rays]
                obs_copy = [list(pt) for pt in ros_bridge.dynamic_obstacle_points]
                trail_copy = [list(pt) for pt in ros_bridge.trail]
                rx = round(ros_bridge.robot_x, 2)
                ry = round(ros_bridge.robot_y, 2)
                rth = round(ros_bridge.robot_theta, 3)
                rv = round(ros_bridge.robot_v, 2)
                rw = round(ros_bridge.robot_omega, 3)
                vl = round(ros_bridge.v_left_wheels, 2)
                vr = round(ros_bridge.v_right_wheels, 2)
                last_scan_ts = ros_bridge.last_scan_time
                scan_meta = dict(ros_bridge.scan_metadata)

            status = tel.get("status", "NOMINAL")
            raw_vx = tel.get("raw_linear_x", 0.0)
            raw_wz = tel.get("raw_angular_z", 0.0)
            safe_vx = tel.get("linear_x", rv)
            safe_wz = tel.get("angular_z", rw)
            is_asleep = bool(tel.get("is_asleep", False) or tel.get("lifecycle_state") == "ASLEEP")

            scan_age = round(time.time() - last_scan_ts, 2) if last_scan_ts > 0 else 999.0
            lidar_fresh = bool(scan_age < 1.5 and last_scan_ts > 0)
            lidar_payload = {
                "timestamp": last_scan_ts,
                "fresh": lidar_fresh,
                "age_sec": scan_age,
                "total_rays": len(rays_copy),
                "valid_hits": len(obs_copy),
                "sensor_offset_x": 0.10,
                "range_min": scan_meta.get("range_min", 0.10),
                "range_max": scan_meta.get("range_max", 15.0),
                "angle_min": scan_meta.get("angle_min", -2.356),
                "angle_max": scan_meta.get("angle_max", 2.356),
            }

            with self.lock:
                fallback_internal = self.internal_state.get_state_dict() if self.internal_state else {
                    "sensory_surprise": 0.0, "environmental_vigilance": 0.0, "confidence": 1.0,
                    "uncertainty": 0.0, "computational_fatigue": 0.0, "valence_affect": 0.50,
                    "valence": 0.50, "vigilance": 0.0, "energy": 1.0, "arousal": 0.0,
                    "memory_lesson": "Nominal terrain.",
                }
                fallback_learning = self.learner.to_dict() if self.learner else {
                    "speed_factor": 1.0, "steer_dist": 1.5, "delta_steer_dist": 0.0, "weights": {},
                }

            return {
                "is_ros": True,
                "step": tel.get("published_cmd_count", 0),
                "fps": 10.0,
                "mode": "ROS 2 Gazebo Live Connectome",
                "status": "ASLEEP" if is_asleep else status,
                "motion_state": tel.get("motion_state", "ASLEEP" if is_asleep else ("MOVING" if abs(safe_vx) > 0.001 else "AWAKE_NO_MOTOR_OUTPUT")),
                "is_asleep": is_asleep,
                "lifecycle_state": tel.get("lifecycle_state", "AWAKE"),
                "x": rx,
                "y": ry,
                "theta": rth,
                "v": 0.0 if is_asleep else rv,
                "omega": 0.0 if is_asleep else rw,
                "wheel_left": 0.0 if is_asleep else vl,
                "wheel_right": 0.0 if is_asleep else vr,
                "raw_vx": 0.0 if is_asleep else round(raw_vx, 3),
                "raw_wz": 0.0 if is_asleep else round(raw_wz, 3),
                "modulated_vx": 0.0 if is_asleep else round(tel.get("modulated_linear_x", raw_vx), 3),
                "modulated_wz": 0.0 if is_asleep else round(tel.get("modulated_angular_z", raw_wz), 3),
                "filtered_vx": 0.0 if is_asleep else round(tel.get("filtered_linear_x", 0.0), 3),
                "filtered_wz": 0.0 if is_asleep else round(tel.get("filtered_angular_z", 0.0), 3),
                "safe_vx": 0.0 if is_asleep else round(safe_vx, 3),
                "safe_wz": 0.0 if is_asleep else round(safe_wz, 3),
                "avoidance_direction": tel.get("avoidance_direction", 0),
                "clear_consecutive_cycles": tel.get("clear_consecutive_cycles", 0),
                "sector_distances": sector_dist,
                "motor_rates": tel.get("motor_rates", {}),
                "network_activity": tel.get("network_activity", {}),
                "step_duration_sec": tel.get("step_duration_sec", 0.0),
                "simulated_step_sec": tel.get("simulated_step_sec", 0.0),
                "total_neurons": tel.get("total_neurons", TOTAL_CONNECTOME_NEURONS),
                "is_healthy": tel.get("is_healthy", True),
                "rays": rays_copy,
                "obstacle_points": obs_copy,
                "trail": trail_copy,
                "control_mode": tel.get("control_mode", "NEURAL"),
                "active_source": tel.get("active_source", "NEURAL"),
                "is_teaching": (tel.get("control_mode") == "TELEOP"),
                "is_autonomous": (tel.get("control_mode") != "TELEOP"),
                "internal_state": tel.get("internal_state") or fallback_internal,
                "learning": tel.get("learning") or fallback_learning,
                "episodic_memory_recent": tel.get("episodic_memory_recent", []),
                "consolidation": tel.get("consolidation", {}),
                "subnetwork": tel.get("subnetwork", {}),
                "timeline": tel.get("timeline", []),
                "lifecycle": lifecycle_supervisor.get_status() if lifecycle_supervisor else {},
                "lidar": lidar_payload,
                "arena_bounds": ARENA_BOUNDS,
                "optic_lobe": tel.get("optic_lobe") or (ros_bridge.vision.get_latest_features() if ros_bridge.vision else {}),
                "plasticity_dev": tel.get("plasticity_dev", {}),
            }

        # 2. Standalone / Sleeping Mode State (deep-copied under lock)
        lc_status = lifecycle_supervisor.get_status() if lifecycle_supervisor else {"lifecycle_state": "STANDALONE"}
        with self.lock:
            is_asleep = bool(lc_status.get("lifecycle_state") in ("SLEEPING", "ASLEEP") or self.is_asleep)
            learning_dict = self.learner.to_dict() if self.learner else {}
            internal_dict = self.internal_state.get_state_dict() if self.internal_state else {
                "sensory_surprise": 0.0,
                "environmental_vigilance": 0.0,
                "confidence": 1.0,
                "uncertainty": 0.0,
                "computational_fatigue": 0.0,
                "valence_affect": 0.50,
                "valence": 0.50,
                "vigilance": 0.0,
                "energy": 1.0,
                "arousal": 0.0,
                "memory_lesson": "Drosophila in persistent sleep state. Awaiting wake request.",
            }
            ep_recent = list(self.learner.episodic_memory.episodes[-10:]) if self.learner else []
            v_val = 0.0 if is_asleep else self.v
            w_val = 0.0 if is_asleep else self.omega
            b = 0.36
            vl = round(v_val - w_val * b / 2.0, 2)
            vr = round(v_val + w_val * b / 2.0, 2)
            rays_copy = [dict(r) for r in self.rays]
            obs_copy = [list(pt) for pt in self.obstacle_points]
            trail_copy = [list(pt) for pt in self.trail]
            sector_dist = dict(self.sector_distances)
            motor_rates = dict(self.motor_rates)
            subnetwork = copy.deepcopy(self.subnetwork)
            x_val = self.x
            y_val = self.y
            th_val = self.theta
            step_cnt = self.step_count
            is_teach = self.is_teaching
            is_auto = self.is_autonomous
            last_step = self.last_step_time

        scan_age = round(time.time() - last_step, 2) if last_step > 0 else 999.0
        lidar_fresh = bool(last_step > 0 and scan_age < 1.5 and not is_asleep)

        # Standalone optic lobe & plasticity telemetry from embodied virtual_world circuits
        with self.lock:
            epg_rates = [round(float(x), 3) for x in getattr(self.agent.compass, "epg_rates", np.zeros(16))]
            int_heading = round(float(getattr(self.agent.compass, "internal_heading", th_val)), 3)
            vis_hist = self.agent.history[-1] if len(self.agent.history) > 0 else {}
            w_app = self.agent.mb_circuit.w_kc_to_mbon_app
            w_av = self.agent.mb_circuit.w_kc_to_mbon_av
            ratio_gains = np.clip((w_app / np.maximum(1e-4, w_av)), 0.25, 2.5)
            w_hist, _ = np.histogram(ratio_gains, bins=np.linspace(0.25, 2.5, 17))
            standalone_optic = {
                "has_camera": False,
                "dominant_cue": "LIDAR_PANORAMA",
                "lc4_left": round(float(vis_hist.get("lc4_left", 0.0)), 2),
                "lc4_right": round(float(vis_hist.get("lc4_right", 0.0)), 2),
                "flow_rotational": round(float(w_val) * 0.25, 3),
                "ommatidia_loom": [round(min(1.0, float(r["dist"] < 2.0)), 2) for r in rays_copy[:16]] if rays_copy else [0.0] * 16,
                "compass": {"internal_heading": int_heading, "epg_rates": epg_rates},
            }
            standalone_plasticity = {
                "num_plastic_synapses": int(len(w_app)),
                "mean_gain": round(float(np.mean(ratio_gains)), 4),
                "mean_delta_pct": round((float(np.mean(ratio_gains)) - 1.0) * 100.0, 2),
                "potentiated_count": int(np.sum(ratio_gains > 1.02)),
                "depressed_count": int(np.sum(ratio_gains < 0.98)),
                "weight_histogram": [int(x) for x in w_hist],
                "mb_mean_w_app": round(float(np.mean(w_app)), 4),
                "mb_mean_w_av": round(float(np.mean(w_av)), 4),
                "developmental_stage": self.learner.get_developmental_stage() if self.learner else "NAIVE",
                "age_cycles": int(self.learner.age_cycles) if self.learner else int(step_cnt),
                "sleep_consolidation_cycles": int(self.learner.sleep_consolidation_cycles) if self.learner else 0,
            }

        return {
            "is_ros": False,
            "step": step_cnt,
            "fps": 10.0,
            "mode": f"Lifecycle: {lc_status.get('lifecycle_state', 'STANDALONE')}",
            "status": "ASLEEP" if is_asleep else "STANDALONE",
            "motion_state": "ASLEEP" if is_asleep else ("MOVING" if abs(v_val) > 0.001 or abs(w_val) > 0.001 else "AWAKE_NO_MOTOR_OUTPUT"),
            "is_asleep": is_asleep,
            "lifecycle_state": "ASLEEP" if is_asleep else "AWAKE",
            "x": x_val,
            "y": y_val,
            "theta": th_val,
            "v": v_val,
            "omega": w_val,
            "wheel_left": vl,
            "wheel_right": vr,
            "raw_vx": v_val,
            "raw_wz": w_val,
            "modulated_vx": v_val,
            "modulated_wz": w_val,
            "filtered_vx": v_val,
            "filtered_wz": w_val,
            "safe_vx": v_val,
            "safe_wz": w_val,
            "avoidance_direction": 0,
            "clear_consecutive_cycles": 0,
            "sector_distances": sector_dist,
            "motor_rates": motor_rates,
            "network_activity": {"active_spike_count": subnetwork.get("total_spikes", 0), "neuropil_spikes": subnetwork.get("neuropil_spikes", {})},
            "total_neurons": TOTAL_CONNECTOME_NEURONS,
            "is_healthy": True,
            "rays": rays_copy,
            "obstacle_points": obs_copy,
            "trail": trail_copy,
            "control_mode": "SLEEP" if is_asleep else ("TELEOP" if is_teach else "NEURAL"),
            "active_source": "SLEEP_GATE" if is_asleep else ("TELEOP" if is_teach else "STANDALONE"),
            "is_teaching": is_teach,
            "is_autonomous": is_auto,
            "internal_state": internal_dict,
            "learning": learning_dict,
            "episodic_memory_recent": ep_recent,
            "consolidation": {},
            "subnetwork": subnetwork,
            "timeline": [],
            "lifecycle": lc_status,
            "lidar": {
                "timestamp": last_step,
                "fresh": lidar_fresh,
                "age_sec": scan_age,
                "total_rays": len(rays_copy),
                "valid_hits": len(obs_copy),
                "sensor_offset_x": 0.10,
                "range_min": 0.10,
                "range_max": 15.0,
                "angle_min": -2.356,
                "angle_max": 2.356,
            },
            "arena_bounds": ARENA_BOUNDS,
            "optic_lobe": standalone_optic,
            "plasticity_dev": standalone_plasticity,
        }


sim = LiveSimulationBackend()


# ---------------------------------------------------------------------------
# Backend REST Endpoints
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify(sim.get_state())


@app.route("/api/camera/fly_eye.jpg", methods=["GET"])
def api_camera_fly_eye():
    """Serve latest annotated compound-eye JPEG frame from Gazebo RGB camera."""
    global ros_bridge
    if HAVE_ROS2 and ros_bridge is not None and ros_bridge.vision is not None:
        jpeg = ros_bridge.vision.get_latest_jpeg()
        if jpeg:
            return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})
    return Response(status=204)


@app.route("/api/command", methods=["POST"])
def api_command():
    data, err_resp = _get_json_body()
    if err_resp:
        return err_resp
    cmd = data.get("command")

    global ros_bridge, sim
    is_ros = HAVE_ROS2 and (ros_bridge is not None) and (time.time() - ros_bridge.last_msg_time < 3.0)

    if is_ros:
        ros_bridge.set_control_mode("TELEOP")
        if cmd == "forward":
            ros_bridge.publish_teleop_cmd(0.30, 0.0)
        elif cmd == "backward":
            ros_bridge.publish_teleop_cmd(-0.20, 0.0)
        elif cmd == "left":
            ros_bridge.publish_teleop_cmd(0.0, 0.80)
        elif cmd == "right":
            ros_bridge.publish_teleop_cmd(0.0, -0.80)
        elif cmd == "stop":
            ros_bridge.publish_teleop_cmd(0.0, 0.0)
        return jsonify({"status": "ok", "mode": "TELEOP", "command": cmd})

    with sim.lock:
        sim.is_teaching = True
        sim.is_autonomous = False
        if cmd == "forward":
            sim.teacher_v, sim.teacher_omega = 0.30, 0.0
        elif cmd == "backward":
            sim.teacher_v, sim.teacher_omega = -0.20, 0.0
        elif cmd == "left":
            sim.teacher_v, sim.teacher_omega = 0.10, 0.80
        elif cmd == "right":
            sim.teacher_v, sim.teacher_omega = 0.10, -0.80
        elif cmd == "stop":
            sim.teacher_v, sim.teacher_omega = 0.0, 0.0
    return jsonify({"status": "ok", "mode": "STANDALONE", "command": cmd})


@app.route("/api/control", methods=["POST"])
def api_control():
    data, err_resp = _get_json_body()
    if err_resp:
        return err_resp
    mode = data.get("state")

    global ros_bridge, sim
    if HAVE_ROS2 and ros_bridge is not None:
        if mode == "teach":
            ros_bridge.set_control_mode("TELEOP")
        else:
            ros_bridge.set_control_mode("NEURAL")

    with sim.lock:
        if mode == "teach":
            sim.is_teaching = True
            sim.is_autonomous = False
        elif mode == "pause":
            sim.teacher_v = 0.0
            sim.teacher_omega = 0.0
        else:
            sim.is_teaching = False
            sim.is_autonomous = True
            sim.teacher_v = 0.0
            sim.teacher_omega = 0.0

    return jsonify({"status": "ok", "mode": mode})


@app.route("/api/lifecycle/sleep", methods=["POST"])
def api_lifecycle_sleep():
    global lifecycle_supervisor, ros_bridge, sim
    if HAVE_ROS2 and ros_bridge is not None:
        ros_bridge.publish_teleop_cmd(0.0, 0.0)
        ros_bridge.send_lifecycle_command("SLEEP")

    with sim.lock:
        sim.is_asleep = True
        sim.v = 0.0
        sim.omega = 0.0

    if lifecycle_supervisor:
        res = lifecycle_supervisor.request_sleep()
        return jsonify(res)
    return jsonify({"lifecycle_state": "SLEEPING", "status": "ASLEEP"})


@app.route("/api/lifecycle/wake", methods=["POST"])
def api_lifecycle_wake():
    global lifecycle_supervisor, ros_bridge, sim
    if HAVE_ROS2 and ros_bridge is not None:
        ros_bridge.send_lifecycle_command("WAKE")

    with sim.lock:
        sim.is_asleep = False

    if lifecycle_supervisor:
        res = lifecycle_supervisor.request_wake(headless=True)
        return jsonify(res)
    return jsonify({"lifecycle_state": "AWAKE", "status": "AWAKE"})


@app.route("/api/lifecycle/status", methods=["GET"])
def api_lifecycle_status():
    global lifecycle_supervisor
    if lifecycle_supervisor:
        return jsonify(lifecycle_supervisor.get_status())
    canonical_cp = get_canonical_checkpoint_path()
    return jsonify({
        "lifecycle_state": "STANDALONE",
        "checkpoint_path": canonical_cp,
        "checkpoint_exists": os.path.exists(canonical_cp),
    })


@app.route("/api/learning/feedback", methods=["POST"])
def api_learning_feedback():
    data, err_resp = _get_json_body()
    if err_resp:
        return err_resp
    try:
        reward = float(data.get("reward", 0.0))
        if not math.isfinite(reward):
            raise ValueError("Non-finite reward")
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Reward must be a valid number"}), 400

    if reward < -2.0 or reward > 2.0:
        return jsonify({"status": "error", "message": f"Reward {reward} outside safe bounds [-2.0, +2.0]"}), 400

    note = str(data.get("note", ""))[:200]
    global ros_bridge, sim
    is_ros = HAVE_ROS2 and (ros_bridge is not None) and (time.time() - ros_bridge.last_msg_time < 3.0)

    if is_ros:
        ros_bridge.publish_learning_feedback(reward, note)
        with ros_bridge.lock:
            cur_learn = copy.deepcopy(ros_bridge.telemetry.get("learning", {}))
        return jsonify({
            "status": "APPLIED",
            "reward": round(reward, 3),
            "note": note,
            "source": "ROS2",
            "learning": cur_learn,
        })

    with sim.lock:
        if sim.learner is not None:
            res = sim.learner.apply_feedback(reward, note)
            if sim.internal_state:
                sim.internal_state.process_feedback(reward)
            res["source"] = "STANDALONE"
            return jsonify(res)
        return jsonify({"status": "APPLIED", "reward": reward, "source": "STANDALONE_MINIMAL"})


@app.route("/api/learning/reward", methods=["POST"])
def api_learning_reward():
    data, err_resp = _get_json_body()
    if err_resp:
        return err_resp
    try:
        mag = float(data.get("magnitude", 1.0))
        if not math.isfinite(mag):
            raise ValueError("Non-finite magnitude")
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Magnitude must be a valid number"}), 400
    mag = max(0.01, min(2.0, mag))
    note = str(data.get("note", "Manual appetitive reward"))[:200]
    return _apply_feedback_internal(mag, note)


@app.route("/api/learning/punish", methods=["POST"])
def api_learning_punish():
    data, err_resp = _get_json_body()
    if err_resp:
        return err_resp
    try:
        mag = float(data.get("magnitude", 1.0))
        if not math.isfinite(mag):
            raise ValueError("Non-finite magnitude")
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Magnitude must be a valid number"}), 400
    mag = max(0.01, min(2.0, mag))
    note = str(data.get("note", "Manual aversive punishment"))[:200]
    return _apply_feedback_internal(-mag, note)


def _apply_feedback_internal(reward: float, note: str):
    global ros_bridge, sim
    is_ros = HAVE_ROS2 and (ros_bridge is not None) and (time.time() - ros_bridge.last_msg_time < 3.0)
    if is_ros:
        ros_bridge.publish_learning_feedback(reward, note)
        with ros_bridge.lock:
            cur_learn = copy.deepcopy(ros_bridge.telemetry.get("learning", {}))
        return jsonify({"status": "APPLIED", "reward": reward, "note": note, "learning": cur_learn})

    with sim.lock:
        if sim.learner:
            res = sim.learner.apply_feedback(reward, note)
            if sim.internal_state:
                sim.internal_state.process_feedback(reward)
            return jsonify(res)
        return jsonify({"status": "APPLIED", "reward": reward, "note": note})


@app.route("/api/learning/reset", methods=["POST"])
def api_learning_reset():
    global ros_bridge, sim
    if HAVE_ROS2 and ros_bridge is not None:
        ros_bridge.send_lifecycle_command("RESET_LEARNING")
    with sim.lock:
        if sim.learner:
            sim.learner.reset_learning()
    return jsonify({"status": "ok", "message": "Learned parameters reset to baseline."})


@app.route("/api/memory/consolidate", methods=["POST"])
def api_memory_consolidate():
    global ros_bridge, sim
    if HAVE_ROS2 and ros_bridge is not None:
        ros_bridge.send_lifecycle_command("CONSOLIDATE")
    with sim.lock:
        if sim.learner:
            sim.learner.episodic_memory.consolidate()
    return jsonify({"status": "ok", "message": "Episodic memory consolidation commanded."})


@app.route("/api/connectome/spatial_layout", methods=["GET"])
def api_connectome_spatial_layout():
    """Returns biological landmark neurons and neuropil region metadata."""
    global cached_spatial_atlas, cached_key_neurons
    if cached_spatial_atlas is None:
        coords, key_neurons = generate_spatial_atlas()
        cached_spatial_atlas = coords
        cached_key_neurons = key_neurons

    neuropils_list = (
        [{"id": nid, "name": info["name"], "code": info["code"], "color": info["color"]} for nid, info in NEUROPILS.items()]
        if isinstance(NEUROPILS, dict)
        else NEUROPILS
    )

    return jsonify({
        "total_neurons": len(cached_spatial_atlas),
        "neuropils": neuropils_list,
        "key_neurons": cached_key_neurons,
        "dataset": "Drosophila Melanogaster Connectome v783 (Shiu et al. 2024 / FlyWire MaleCNS)",
        "spatial_projection": {
            "type": "Topologically Partitioned by Anatomical Neuropil",
            "bounding_box": {
                "x_range": [-160.0, 160.0],
                "y_range": [-110.0, 110.0],
                "z_range": [-90.0, 90.0],
            },
        },
    })


@app.route("/api/connectome/spatial_coords_bin", methods=["GET"])
def api_connectome_spatial_coords_bin():
    """Streams compact Float32 binary buffer for fast WebGL BufferGeometry rendering."""
    global cached_spatial_atlas
    candidates: List[Path] = []
    env_bin = os.environ.get("FLY_BRAIN_SPATIAL_COORDS_BIN", "").strip()
    if env_bin:
        try:
            env_path = Path(env_bin).resolve()
            if env_path.suffix == ".bin" and env_path.is_file():
                candidates.append(env_path)
        except OSError:
            pass

    candidates.extend([
        Path(__file__).resolve().parents[1] / "data" / "connectome_spatial_coords.bin",
        Path(__file__).resolve().parents[2] / "fly-brain" / "data" / "connectome_spatial_coords.bin",
        Path(__file__).resolve().parents[2] / "data" / "connectome_spatial_coords.bin",
        Path.cwd() / "data" / "connectome_spatial_coords.bin",
        Path.cwd() / "fly-brain" / "data" / "connectome_spatial_coords.bin",
        Path("/home/om/Desktop/robo_fly/fly-brain/data/connectome_spatial_coords.bin"),
    ])

    for cand in candidates:
        if cand.is_file():
            with open(cand, "rb") as f:
                data = f.read()
            return Response(data, mimetype="application/octet-stream")

    if cached_spatial_atlas is None:
        coords, _ = generate_spatial_atlas()
        cached_spatial_atlas = coords
    return Response(cached_spatial_atlas.tobytes(), mimetype="application/octet-stream")


def _lookup_cached_or_live_neuron(ident_str: str) -> Optional[Dict[str, Any]]:
    """Checks TTL-bounded ROS cache and queries live fly_brain_node if connected."""
    global ros_bridge
    if not (HAVE_ROS2 and ros_bridge is not None):
        return None

    resolved = resolve_neuron_name_or_alias(ident_str)
    with ros_bridge.lock:
        cached = ros_bridge._get_cached_neuron(ident_str)
        if not cached and resolved is not None:
            cached = ros_bridge._get_cached_neuron(str(resolved))
        if cached:
            cached["flywire_id"] = str(cached.get("flywire_id", ident_str))
            return cached

    is_ros_live = (time.time() - ros_bridge.last_msg_time < 3.0)
    if is_ros_live:
        ros_bridge.query_neuron(ident_str)
        for _ in range(8):
            time.sleep(0.05)
            with ros_bridge.lock:
                cached = ros_bridge._get_cached_neuron(ident_str)
                if not cached and resolved is not None:
                    cached = ros_bridge._get_cached_neuron(str(resolved))
                if cached:
                    cached["flywire_id"] = str(cached.get("flywire_id", ident_str))
                    return cached
    return None


@app.route("/api/neuron/<identifier>", methods=["GET"])
def api_neuron(identifier):
    ident_str = str(identifier).strip()

    live_data = _lookup_cached_or_live_neuron(ident_str)
    if live_data is not None:
        return jsonify(live_data)

    val = None
    is_numeric = False
    try:
        val = int(ident_str)
        is_numeric = True
    except ValueError:
        val = resolve_neuron_name_or_alias(ident_str)

    if val is not None and (
        val in BIOLOGICAL_METADATA
        or str(val) in BIOLOGICAL_METADATA
        or val in EXTENDED_METADATA
        or (0 <= val < TOTAL_CONNECTOME_NEURONS)
    ):
        info = get_neuron_info(val) if val >= 10**9 else get_neuron_info(val, local_index=val)
        if "flywire_id" in info:
            info["flywire_id"] = str(info["flywire_id"])
        return jsonify(info)

    if is_numeric:
        if val is not None and (val >= 10**9 or len(ident_str) >= 10):
            return jsonify({
                "error": f"FlyWire ID '{ident_str}' not found in the 138,639-neuron connectome dataset or biological metadata.",
                "query": ident_str,
            }), 404
        return jsonify({
            "error": f"Connectome local matrix index {val} is out of bounds (valid range: 0 to {TOTAL_CONNECTOME_NEURONS - 1}).",
            "query": ident_str,
        }), 404

    return jsonify({
        "error": f"Neuron '{ident_str}' is neither a recognized biological neuron name/alias, nor a valid local index (0..{TOTAL_CONNECTOME_NEURONS - 1}), nor an authenticated FlyWire ID.",
        "query": ident_str,
    }), 404


@app.route("/api/neuron/<identifier>/synapses", methods=["GET"])
def api_neuron_synapses(identifier):
    ident_str = str(identifier).strip()

    live_data = _lookup_cached_or_live_neuron(ident_str)
    if live_data and ("top_presynaptic_inputs" in live_data or "presynaptic" in live_data):
        pre = live_data.get("top_presynaptic_inputs", live_data.get("presynaptic", []))
        post = live_data.get("top_postsynaptic_targets", live_data.get("postsynaptic", []))
        return jsonify({
            "flywire_id": str(live_data.get("flywire_id", ident_str)),
            "name": live_data.get("name", "Unknown"),
            "presynaptic": pre,
            "postsynaptic": post,
            "total_presynaptic_count": live_data.get("total_presynaptic_count", len(pre)),
            "total_postsynaptic_count": live_data.get("total_postsynaptic_count", len(post)),
        })

    val = None
    try:
        val = int(ident_str)
    except ValueError:
        val = resolve_neuron_name_or_alias(ident_str)

    if val is not None and (
        val in BIOLOGICAL_METADATA
        or str(val) in BIOLOGICAL_METADATA
        or val in EXTENDED_METADATA
        or (0 <= val < TOTAL_CONNECTOME_NEURONS)
    ):
        meta = get_neuron_info(val) if val >= 10**9 else get_neuron_info(val, local_index=val)
        pre = meta.get("top_presynaptic_inputs", [])
        post = meta.get("top_postsynaptic_targets", [])
        return jsonify({
            "flywire_id": str(meta.get("flywire_id", val)),
            "name": meta.get("name", "Unknown"),
            "presynaptic": pre,
            "postsynaptic": post,
            "total_presynaptic_count": meta.get("total_presynaptic_count", len(pre)),
            "total_postsynaptic_count": meta.get("total_postsynaptic_count", len(post)),
        })

    return jsonify({"error": f"Neuron {ident_str} not found", "query": ident_str}), 404


@app.route("/api/ros_telemetry", methods=["GET"])
def api_ros_telemetry():
    global ros_bridge
    if HAVE_ROS2 and ros_bridge is not None:
        with ros_bridge.lock:
            return jsonify(copy.deepcopy(ros_bridge.telemetry))
    return jsonify({"status": "OFFLINE", "is_healthy": False})


def start_server(host: str = "0.0.0.0", port: int = 5000, manage_sim: bool = False, headless: bool = True):
    global lifecycle_supervisor, sim
    sim.start_background_loop(hz=10.0)
    if manage_sim and lifecycle_supervisor is not None:
        print("[web_server] Initializing and launching managed simulation stack...")
        lifecycle_supervisor.start_simulation(headless=headless)

    def _sig_handler(sig, frame):
        print("\n[web_server] Clean signal shutdown received. Terminating child simulation stack...")
        sim.stop_background_loop()
        if lifecycle_supervisor is not None:
            lifecycle_supervisor.terminate_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    print("\n=======================================================")
    print(" DROSOPHILA CONNECTOME ROBOTICS LABORATORY — WEB SERVER")
    print(" Access live interactive dashboard at:")
    print(f"   http://127.0.0.1:{port}")
    print("=======================================================\n")
    app.run(host=host, port=port, debug=False, use_reloader=False)


def main():
    parser = argparse.ArgumentParser(description="Drosophila Connectome Web Dashboard")
    parser.add_argument("--host", default="0.0.0.0", help="Binding host address")
    parser.add_argument("--port", type=int, default=5000, help="Port to listen on")
    parser.add_argument("--manage-sim", action="store_true", help="Supervise and launch simulation child process group")
    parser.add_argument("--headless", action="store_true", default=True, help="Run Gazebo simulator headless")
    args = parser.parse_args()
    start_server(host=args.host, port=args.port, manage_sim=args.manage_sim, headless=args.headless)


if __name__ == "__main__":
    main()
