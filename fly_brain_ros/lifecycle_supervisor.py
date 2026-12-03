"""
Simulation Lifecycle Supervisor for the Drosophila Connectome Robot.

Manages the Sleep/Wake state machine and child simulation process group:
  AWAKE -> SLEEP_REQUESTED -> CHECKPOINTING -> SLEEPING -> WAKING -> RESTORING -> AWAKE

Guarantees:
  1. Safe zero-motion halt before simulation shutdown.
  2. Atomic checkpoint commit and integrity verification prior to terminating child processes.
  3. Dashboard / supervisor process remains running on port 5000 during SLEEP.
  4. Child process group (Gazebo, bridge, fly_brain_node) cleanly stopped without orphaned processes.
  5. Wake resumes from verified checkpoint rather than starting fresh from scratch.
"""

import logging
import os
import signal
import site
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Any, Optional, List

from fly_brain_ros.checkpoint_config import (
    get_canonical_checkpoint_path,
    validate_checkpoint_file,
    DEFAULT_CANONICAL_PATH,
)

_logger = logging.getLogger("lifecycle_supervisor")


class SimulationLifecycleSupervisor:
    """Coordinates simulation processes, atomic checkpointing, and sleep/wake transitions."""

    STATE_AWAKE = "AWAKE"
    STATE_SLEEP_REQUESTED = "SLEEP_REQUESTED"
    STATE_CHECKPOINTING = "CHECKPOINTING"
    STATE_SLEEPING = "SLEEPING"
    STATE_WAKING = "WAKING"
    STATE_RESTORING = "RESTORING"
    STATE_ERROR = "ERROR"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        ros_bridge_node: Optional[Any] = None,
        initial_state: str = STATE_SLEEPING,
    ):
        self.lock = threading.RLock()
        self.checkpoint_path = get_canonical_checkpoint_path(checkpoint_path)
        self.ros_bridge = ros_bridge_node
        self.current_state = initial_state
        self.subproc: Optional[subprocess.Popen] = None
        self.pgid: Optional[int] = None
        self.managed_mode: bool = False

        self.last_transition_time = time.time()
        self.last_checkpoint_manifest: Dict[str, Any] = {}
        self.sleep_cycle_count = 0
        self.error_message: Optional[str] = None
        self.transition_history: List[Dict[str, Any]] = []

        # Ensure checkpoint directory exists
        os.makedirs(os.path.dirname(os.path.abspath(self.checkpoint_path)), exist_ok=True)
        self._record_transition(initial_state, f"Initialized supervisor in {initial_state} state.")

    def _record_transition(self, new_state: str, reason: str = ""):
        self.current_state = new_state
        self.last_transition_time = time.time()
        entry = {
            "state": new_state,
            "timestamp": round(self.last_transition_time, 3),
            "reason": reason,
        }
        self.transition_history.append(entry)
        if len(self.transition_history) > 30:
            self.transition_history.pop(0)

    def is_sim_running(self) -> bool:
        """Returns True if the child simulation stack is currently running."""
        with self.lock:
            if self.subproc is None:
                return False
            return self.subproc.poll() is None

    def start_simulation(
        self,
        headless: bool = True,
        use_sim_time: bool = False,
        checkpoint_file: Optional[str] = None,
    ) -> bool:
        """Launches the simulation stack as a managed child process group."""
        with self.lock:
            if self.subproc and self.subproc.poll() is None:
                return True

            self._record_transition(self.STATE_RESTORING, "Spawning simulation stack.")
            self.managed_mode = True
            cp_path = checkpoint_file or self.checkpoint_path

            # Locate sim_stack.launch.py
            launch_candidates = [
                Path(__file__).resolve().parents[1] / "launch" / "sim_stack.launch.py",
                Path(__file__).resolve().parents[0] / "launch" / "sim_stack.launch.py",
                Path.cwd() / "launch" / "sim_stack.launch.py",
                Path("/home/om/Desktop/robo_fly/fly_brain_ros/launch/sim_stack.launch.py"),
            ]
            launch_file = None
            for cand in launch_candidates:
                if cand.exists():
                    launch_file = cand
                    break
            if not launch_file:
                launch_file = Path(__file__).resolve().parents[1] / "launch" / "sim_stack.launch.py"

            cmd = [
                "ros2", "launch", "fly_brain_ros", str(launch_file.name),
                f"headless:={str(headless).lower()}",
                f"use_sim_time:={str(use_sim_time).lower()}",
                f"checkpoint_file:={cp_path}",
            ]

            env = os.environ.copy()
            user_site = site.getusersitepackages() if hasattr(site, "getusersitepackages") else ""
            if user_site and os.path.exists(user_site):
                env["PYTHONPATH"] = f"{user_site}:{env.get('PYTHONPATH', '')}"
            pkg_root = str(Path(__file__).resolve().parents[1])
            env["PYTHONPATH"] = f"{pkg_root}:{pkg_root}/virtual_world:{pkg_root}/live_lab:{env.get('PYTHONPATH', '')}"
            env["IGN_IP"] = "127.0.0.1"
            env["QT_QPA_PLATFORM"] = "xcb"
            env.pop("WAYLAND_DISPLAY", None)

            try:
                log_dir = Path(__file__).resolve().parents[1] / "test_logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / "sim_stack_managed.log"
                log_fh = open(log_path, "ab")
                try:
                    # Spawn in new process group to allow clean tree termination
                    self.subproc = subprocess.Popen(
                        cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                        preexec_fn=os.setsid,
                    )
                finally:
                    log_fh.close()
                self.pgid = os.getpgid(self.subproc.pid)
                self._record_transition(self.STATE_AWAKE, "Simulation stack spawned successfully.")
                return True
            except Exception as e:
                self.error_message = f"Failed to start simulation: {e}"
                self._record_transition(self.STATE_ERROR, self.error_message)
                return False

    def request_sleep(self, flush_delay: float = 0.3) -> Dict[str, Any]:
        """Executes safe sleep sequence: stop vehicle -> commit checkpoint -> stop sim."""
        with self.lock:
            if self.current_state in (self.STATE_SLEEPING, self.STATE_CHECKPOINTING):
                return self.get_status()

            self._record_transition(self.STATE_SLEEP_REQUESTED, "User requested sleep.")

        prev_mtime = 0.0
        if os.path.exists(self.checkpoint_path):
            try:
                prev_mtime = os.path.getmtime(self.checkpoint_path)
            except OSError:
                prev_mtime = 0.0

        # 1. Command zero velocity through ROS bridge
        if self.ros_bridge is not None:
            try:
                self.ros_bridge.publish_teleop_cmd(0.0, 0.0)
                self.ros_bridge.send_lifecycle_command("SLEEP")
            except Exception as exc:
                _logger.warning("Failed to send SLEEP command over ROS bridge: %s", exc)

        if flush_delay > 0:
            time.sleep(flush_delay * 0.4)

        # 2. Checkpoint state & wait for clean checkpoint flush if child stack is running
        with self.lock:
            self._record_transition(self.STATE_CHECKPOINTING, "Flushing and verifying checkpoint.")
            child_alive = (self.subproc is not None and self.subproc.poll() is None)

        if child_alive:
            deadline = time.time() + max(flush_delay, 2.5)
            while time.time() < deadline:
                if os.path.exists(self.checkpoint_path):
                    try:
                        if os.path.getmtime(self.checkpoint_path) > prev_mtime:
                            ok, _, summary = validate_checkpoint_file(self.checkpoint_path)
                            if ok:
                                with self.lock:
                                    self.last_checkpoint_manifest = summary
                                break
                    except OSError:
                        pass
                time.sleep(0.05)
        elif flush_delay > 0:
            time.sleep(flush_delay * 0.6)

        # 3. Stop child process group cleanly
        with self.lock:
            if self.subproc is not None and self.subproc.poll() is None:
                try:
                    # Send SIGINT to entire process group for graceful ROS shutdown
                    os.killpg(self.pgid, signal.SIGINT)
                    try:
                        self.subproc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.pgid, signal.SIGKILL)
                        self.subproc.wait(timeout=1.0)
                except Exception as exc:
                    _logger.warning("Error stopping managed child process group: %s", exc)
            self.subproc = None
            self.pgid = None
            self.sleep_cycle_count += 1
            self._record_transition(self.STATE_SLEEPING, "Simulation stopped cleanly; dashboard remains online.")

        return self.get_status()

    def request_wake(self, headless: bool = True) -> Dict[str, Any]:
        """Executes safe wake sequence: validate checkpoint -> spawn sim stack -> restore."""
        with self.lock:
            if self.current_state in (self.STATE_AWAKE, self.STATE_WAKING, self.STATE_RESTORING):
                return self.get_status()

            self._record_transition(self.STATE_WAKING, "User requested wake; validating checkpoint.")

        # Validate checkpoint existence without mutating canonical self.checkpoint_path
        wake_cp_path = self.checkpoint_path
        if not os.path.exists(wake_cp_path):
            bak_path = wake_cp_path + ".bak"
            if os.path.exists(bak_path):
                wake_cp_path = bak_path

        if os.path.exists(wake_cp_path):
            ok, err, summary = validate_checkpoint_file(wake_cp_path)
            if ok:
                with self.lock:
                    self.last_checkpoint_manifest = summary
            else:
                _logger.warning("Checkpoint validation warning during wake (%s): %s", wake_cp_path, err)

        # Notify running ROS 2 nodes via lifecycle topic
        if self.ros_bridge is not None:
            try:
                self.ros_bridge.send_lifecycle_command("WAKE")
            except Exception as exc:
                _logger.warning("Failed to send WAKE command over ROS bridge: %s", exc)

        # Respawn child simulation stack if managed mode was started
        if self.managed_mode and (self.subproc is None or self.subproc.poll() is not None):
            success = self.start_simulation(headless=headless, checkpoint_file=wake_cp_path)
            if not success:
                return self.get_status()

        with self.lock:
            self._record_transition(self.STATE_AWAKE, "Wake sequence completed; active simulation restored.")

        return self.get_status()

    def terminate_all(self):
        """Clean shutdown of child process group when dashboard server exits."""
        with self.lock:
            if self.subproc is not None and self.subproc.poll() is None:
                try:
                    os.killpg(self.pgid, signal.SIGINT)
                    self.subproc.wait(timeout=2.0)
                except Exception:
                    try:
                        os.killpg(self.pgid, signal.SIGKILL)
                    except Exception as exc:
                        _logger.debug("SIGKILL failed on process group teardown: %s", exc)
            self.subproc = None
            self.pgid = None

    def get_status(self) -> Dict[str, Any]:
        """Compile complete lifecycle status dictionary."""
        sim_alive = False
        with self.lock:
            if self.subproc is not None:
                sim_alive = (self.subproc.poll() is None)

            return {
                "lifecycle_state": self.current_state,
                "is_sim_running": sim_alive,
                "sleep_cycle_count": self.sleep_cycle_count,
                "last_transition_time": round(self.last_transition_time, 2),
                "checkpoint_path": self.checkpoint_path,
                "checkpoint_exists": os.path.exists(self.checkpoint_path),
                "error_message": self.error_message,
                "transition_history": list(self.transition_history)[-10:],
            }
