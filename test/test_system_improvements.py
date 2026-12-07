"""Regression and Verification Tests for System-Wide Improvements.

Covers:
  - Whole-brain distributed arousal initialization and multi-neuropil recruitment
  - Pickle-free NPZ tensor checkpointing & active_rates string-key restoration
  - SensoryEncoder rear-ray filtering and multimodal population excitation
  - ConnectomeLearner standalone feedback non-clobbering & monotonic episode IDs
  - SimulationLifecycleSupervisor managed wake respawn & canonical path preservation
  - MockFourWheelChassis & Virtual World bug fixes
  - Web dashboard modular assets, API validation, XSS safety, and standalone simulation step
"""

import base64
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

pkg_root = Path(__file__).resolve().parents[1]
if str(pkg_root) not in sys.path:
    sys.path.insert(0, str(pkg_root))

from fly_brain_ros.brain_engine import FlyBrainEngine
from fly_brain_ros.sensory_encoder import SensoryEncoder
from fly_brain_ros.neuron_metadata import (
    APPETITIVE_PAM_PATHWAY,
    BIOLOGICAL_METADATA,
    LC4_ALL_LEFT_EXTRA,
    JO_MECHANOSENSORY_ALL,
    SUGAR_GRNS_ALL,
    VISUAL_APPROACH_PREMOTOR_LEFT,
    VISUAL_MOTION_UPSTREAM_RIGHT,
    P9_LEFT,
    DNA01_LEFT,
    MDN_1,
)
from fly_brain_ros.vision_processor import CompoundEyeVisionProcessor
from fly_brain_ros.learning_subsystem import ConnectomeLearner
from fly_brain_ros.lifecycle_supervisor import SimulationLifecycleSupervisor
from fly_brain_ros.mock_chassis import MockFourWheelChassis
from virtual_world.actuators import MotorActuator
from virtual_world.sensors import CompoundEyeSensor
from virtual_world.arena import Obstacle


def _resolve_connectome_data():
    candidates = [
        pkg_root / "data",
        pkg_root.parent / "fly-brain" / "data",
        Path("/home/om/Desktop/robo_fly/fly-brain/data"),
    ]
    for d in candidates:
        if (d / "2025_Completeness_783.csv").exists():
            return d / "2025_Completeness_783.csv", d / "2025_Connectivity_783.parquet", d
    raise FileNotFoundError("Connectome dataset directory not found")


class TestWholeBrainActivation(unittest.TestCase):
    """Validates whole-brain initialization, multi-neuropil activity, and safe checkpoints."""

    @classmethod
    def setUpClass(cls):
        comp, conn, cache = _resolve_connectome_data()
        cls.engine = FlyBrainEngine(comp, conn, cache_dir=cache, dt_ms=0.1, device="cpu")
        cls.engine.initialize(
            exc_flywire_ids=[P9_LEFT] + list(LC4_ALL_LEFT_EXTRA)[:4],
            enable_arousal=True,
            arousal_pool_size=3000,
            arousal_rate_hz=42.0,
        )

    def test_01_distributed_arousal_activates_all_neuropils(self):
        """Whole-brain arousal engages thousands of interneurons across brain regions."""
        for _ in range(10):
            self.engine.step(num_steps=15)

        non_resting = int((self.engine.v != -52.0).sum().item())
        self.assertGreater(
            non_resting,
            15000,
            f"Expected wide whole-brain membrane recruitment, got only {non_resting} non-resting neurons",
        )
        stats = self.engine.last_step_stats
        self.assertGreater(stats.get("cycle_total_spikes", 0), 50)
        self.assertGreater(stats.get("cycle_unique_active_neurons", 0), 20)

        # Verify multiple neuropil regions show recorded activity
        np_spikes = self.engine.last_neuropil_spikes
        active_regions = sum(1 for v in np_spikes.values() if v > 0)
        self.assertGreaterEqual(active_regions, 4, f"Sparse regional recruitment: {np_spikes}")

        # Verify output motor neurons are NOT artificially driven by background arousal
        arousal_set = set(self.engine._arousal_indices)
        for motor_fid in (P9_LEFT, DNA01_LEFT, MDN_1):
            local_idx = self.engine.flyid2i.get(motor_fid)
            if local_idx is not None:
                self.assertNotIn(local_idx, arousal_set)

    def test_02_pickle_free_checkpoint_and_active_rates_roundtrip(self):
        """Checkpoint state uses NPZ without pickle and cleanly restores active_rates & clears stale ones."""
        self.engine.set_rates_by_id({P9_LEFT: 180.0})
        self.engine.step(num_steps=5)
        saved_state = self.engine.save_dynamic_state()

        self.assertIn("tensors_npz_b64", saved_state)
        raw_bytes = base64.b64decode(saved_state["tensors_npz_b64"])
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as arc:
            self.assertIn("v", arc)
            self.assertIn("conductance", arc)
            self.assertIn("delay_buffer", arc)

        # Inject transient rate on another neuron (MDN_1) before restore
        self.engine.set_rates_by_id({P9_LEFT: 5.0, MDN_1: 220.0})
        mdn_idx = self.engine.flyid2i[MDN_1]
        p9_idx = self.engine.flyid2i[P9_LEFT]
        self.assertGreater(float(self.engine.rates[0, mdn_idx].item()), 100.0)

        # Restore state; stringify keys as JSON roundtrip does
        json_like_state = dict(saved_state)
        json_like_state["active_rates"] = {str(k): v for k, v in saved_state["active_rates"].items()}
        self.engine.restore_dynamic_state(json_like_state)

        self.assertAlmostEqual(float(self.engine.rates[0, p9_idx].item()), 180.0, delta=0.5)
        self.assertAlmostEqual(float(self.engine.rates[0, mdn_idx].item()), 0.0, delta=0.5)


class TestSensorimotorAndVirtualWorld(unittest.TestCase):
    """Validates sensory, learning, mock chassis, and virtual world fixes."""

    def test_01_biological_metadata_count_invariant(self):
        int_keys = [k for k in BIOLOGICAL_METADATA if isinstance(k, int)]
        self.assertEqual(len(int_keys), 69)

    def test_02_extract_sector_distances_ignores_rear_blind_spot(self):
        encoder = SensoryEncoder()
        num_rays = 360
        angle_min = -math.pi
        angle_inc = (2.0 * math.pi) / num_rays
        ranges = [6.0] * num_rays
        # Place close obstacle strictly behind robot (around -pi and +pi)
        ranges[0] = 0.25
        ranges[-1] = 0.25

        d_l, d_r, d_f = encoder.extract_sector_distances(ranges, angle_min, angle_inc)
        self.assertGreater(d_l, 5.0)
        self.assertGreater(d_r, 5.0)
        self.assertGreater(d_f, 5.0)

    def test_03_encode_multimodal_excites_extended_populations(self):
        encoder = SensoryEncoder()
        rates = encoder.encode_multimodal(
            d_left=0.45,
            d_right=2.0,
            d_front=2.0,
            linear_vel=0.30,
            angular_vel=0.20,
            reward_pulse=1.0,
        )
        self.assertGreater(rates[LC4_ALL_LEFT_EXTRA[0]], 20.0)
        self.assertGreater(rates[JO_MECHANOSENSORY_ALL[0]], 20.0)
        self.assertGreater(rates[SUGAR_GRNS_ALL[0]], 50.0)

    def test_04_learner_feedback_preserves_active_episode(self):
        learner = ConnectomeLearner()
        ep_id = learner.episodic_memory.start_episode("OBSTACLE_ENCOUNTER", 1.2, 0.9, 1.5)
        learner.apply_feedback(reward=+1.0, note="Concurrent teacher reward")
        self.assertIsNotNone(learner.episodic_memory._current_episode)
        self.assertEqual(learner.episodic_memory._current_episode["episode_id"], ep_id)
        self.assertGreaterEqual(len(learner.episodic_memory.episodes), 1)
        self.assertEqual(learner.episodic_memory.episodes[-1]["outcome"], "MANUAL_REWARD")

    def test_05_mock_chassis_angle_max_and_inside_obstacle(self):
        chassis = MockFourWheelChassis(x=2.0, y=0.2)  # Inside first obstacle center
        scan = chassis.generate_laserscan(num_rays=180, fov_rad=math.pi)
        expected_max = scan["angle_min"] + 179 * scan["angle_increment"]
        self.assertAlmostEqual(scan["angle_max"], expected_max, places=6)
        self.assertTrue(all(abs(r - 0.1) < 1e-6 for r in scan["ranges"]))

    def test_06_virtual_world_motor_actuator_halts_when_silent(self):
        act = MotorActuator()
        for _ in range(30):
            v, _, _ = act.decode_action({}, dt=0.05)
        self.assertAlmostEqual(v, 0.0, places=3)

    def test_07_virtual_world_eye_sensor_detects_inside_obstacle(self):
        eye = CompoundEyeSensor()
        obs = [Obstacle(0.0, 0.0, radius=4.0)]
        out = eye.raycast(0.0, 0.0, 0.0, (-40.0, 40.0, -40.0, 40.0), obs)
        self.assertTrue(np.allclose(out["distances"], 0.0))


class TestLifecycleAndWebPanel(unittest.TestCase):
    """Validates lifecycle wake respawn and refactored web panel / API."""

    def test_01_lifecycle_supervisor_wake_respawns_managed_sim(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cp_path = os.path.join(tmpdir, "cp.json")
            bak_path = cp_path + ".bak"
            with open(bak_path, "w") as f:
                f.write("{}")

            sup = SimulationLifecycleSupervisor(checkpoint_path=cp_path)
            sup.managed_mode = True
            sup.current_state = SimulationLifecycleSupervisor.STATE_SLEEPING
            sup.subproc = None

            with mock.patch.object(sup, "start_simulation", return_value=True) as mock_start:
                st = sup.request_wake(headless=True)
                mock_start.assert_called_once()
                self.assertEqual(mock_start.call_args.kwargs["checkpoint_file"], bak_path)
                self.assertEqual(sup.checkpoint_path, cp_path)
                self.assertEqual(st["lifecycle_state"], "AWAKE")

    def test_02_web_dashboard_assets_and_validation(self):
        from live_lab import web_server

        client = web_server.app.test_client()

        # Verify modular dashboard template and static assets load cleanly
        resp_home = client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        html = resp_home.get_data(as_text=True)
        self.assertIn("/static/dashboard.css", html)
        self.assertIn("/static/dashboard.js", html)
        self.assertIn("/static/three.min.js", html)
        self.assertIn("Lifecycle &amp; Checkpoints", html)

        resp_js = client.get("/static/dashboard.js")
        self.assertEqual(resp_js.status_code, 200)
        js_txt = resp_js.get_data(as_text=True)
        self.assertIn("excludedZones", js_txt)
        self.assertIn("excludedObs", js_txt)
        self.assertNotIn("Math.random()", js_txt)

        # Verify strict 400 validation on malformed JSON & invalid reward magnitudes
        bad_json = client.post("/api/learning/feedback", data="{bad", content_type="application/json")
        self.assertEqual(bad_json.status_code, 400)
        bad_mag = client.post("/api/learning/reward", json={"magnitude": "abc"})
        self.assertEqual(bad_mag.status_code, 400)
        nan_mag = client.post("/api/learning/punish", json={"magnitude": float("nan")})
        self.assertEqual(nan_mag.status_code, 400)

        # Verify valid local index inspection offline
        resp_idx = client.get("/api/neuron/500")
        self.assertEqual(resp_idx.status_code, 200)
        self.assertEqual(resp_idx.get_json()["local_index"], 500)

        # Verify standalone simulation step produces real kinematics & active_nodes
        was_asleep = web_server.sim.is_asleep
        web_server.sim.is_asleep = False
        try:
            web_server.sim.step()
            st_resp = client.get("/api/state")
            self.assertEqual(st_resp.status_code, 200)
            st = st_resp.get_json()
            self.assertGreater(len(st["rays"]), 0)
            self.assertGreater(len(st["subnetwork"].get("active_nodes", [])), 0)
            self.assertEqual(len(st["subnetwork"].get("neuropil_spikes", {})), 7)
        finally:
            web_server.sim.is_asleep = was_asleep


class TestSecondEyesAndSynapticGrowth(unittest.TestCase):
    """Validates RGB camera vision, optical flow, 3-factor STDP, growth, and W7/W8."""

    def test_01_vision_processor_hsv_and_optical_flow(self):
        proc = CompoundEyeVisionProcessor()
        f1 = np.zeros((120, 160, 3), dtype=np.uint8)
        f1[20:100, 15:55, 1] = 230  # Bright green beacon on left hemifield
        feat1 = proc.process_rgb_frame(f1)
        self.assertTrue(feat1["has_camera"])
        self.assertGreater(feat1["green_left"], 0.3)
        self.assertGreater(feat1["green_azimuth_rad"], 0.2)
        self.assertEqual(feat1["dominant_cue"], "SUGAR_BEACON")

        f2 = np.zeros((120, 160, 3), dtype=np.uint8)
        f2[20:100, 5:45, 1] = 230   # Beacon shifts leftwards (expansion/motion)
        feat2 = proc.process_rgb_frame(f2)
        self.assertEqual(len(feat2["ommatidia_loom"]), 16)
        jpeg = proc.get_latest_jpeg()
        if jpeg is not None:
            self.assertTrue(jpeg.startswith(b"\xff\xd8"))

    def test_02_sensory_encoder_fuses_camera_features(self):
        encoder = SensoryEncoder()
        rates = encoder.encode_multimodal(
            d_left=2.5,
            d_right=2.5,
            d_front=2.5,
            visual_features={"green_left": 0.9, "flow_expansion_right": 0.8},
        )
        self.assertGreater(rates[APPETITIVE_PAM_PATHWAY[0]], 40.0)
        self.assertGreater(rates[VISUAL_APPROACH_PREMOTOR_LEFT[0]], 50.0)
        self.assertGreater(rates[VISUAL_MOTION_UPSTREAM_RIGHT[0]], 50.0)

    def test_03_brain_engine_real_3factor_stdp_and_checkpoint_roundtrip(self):
        comp, conn, cache = _resolve_connectome_data()
        eng = FlyBrainEngine(comp, conn, cache_dir=cache, dt_ms=0.1, device="cpu")
        eng.initialize(
            exc_flywire_ids=list(SUGAR_GRNS_ALL) + list(APPETITIVE_PAM_PATHWAY) + list(LC4_ALL_LEFT_EXTRA[:4]),
            enable_arousal=True,
        )
        eng.set_rates_by_id({nid: 250.0 for nid in (SUGAR_GRNS_ALL + APPETITIVE_PAM_PATHWAY)})
        for _ in range(5):
            eng.step(num_steps=20)
            stats = eng.apply_three_factor_plasticity(dopamine_signal=1.5, eta=0.06, decay=0.0)
        self.assertGreater(stats["num_plastic_synapses"], 200)
        self.assertGreater(stats["potentiated_count"] + stats["depressed_count"], 0)
        saved = eng.save_dynamic_state()

        # Reset weights back to baseline and verify checkpoint restores diverged synaptic gains
        eng.outgoing_weights.values()[eng._plastic_out_pos] = eng._plastic_w0.clone()
        eng.weights.values()[eng._plastic_in_pos] = eng._plastic_w0.clone()
        eng.restore_dynamic_state(saved)
        restored_stats = eng.get_plasticity_stats()
        self.assertAlmostEqual(restored_stats["mean_gain"], stats["mean_gain"], places=2)

    def test_04_learner_developmental_maturation_and_sleep_replay(self):
        learner = ConnectomeLearner()
        self.assertEqual(learner.get_developmental_stage(), "NAIVE")
        learner.tick_age(35)
        self.assertEqual(learner.get_developmental_stage(), "EXPLORATORY")
        learner.apply_feedback(1.0, "Found green beacon")
        learner.consolidate_during_sleep()
        self.assertEqual(learner.get_developmental_stage(), "CONDITIONED")
        learner.consolidate_during_sleep()
        learner.consolidate_during_sleep()
        self.assertEqual(learner.get_developmental_stage(), "MATURE")

        blob = learner.to_dict()
        reloaded = ConnectomeLearner()
        reloaded.load_dict(blob)
        self.assertEqual(reloaded.age_cycles, 35)
        self.assertEqual(reloaded.sleep_consolidation_cycles, 3)
        self.assertEqual(reloaded.get_developmental_stage(), "MATURE")

    def test_05_web_dashboard_serves_w7_w8_and_camera_endpoint(self):
        from live_lab import web_server

        client = web_server.app.test_client()
        html = client.get("/").get_data(as_text=True)
        self.assertIn("Fly&rsquo;s-Eye Vision", html)
        self.assertIn("Synaptic Plasticity &amp; Growth", html)

        st = client.get("/api/state").get_json()
        self.assertIn("optic_lobe", st)
        self.assertIn("plasticity_dev", st)
        self.assertIn("developmental_stage", st["plasticity_dev"])

        cam_resp = client.get("/api/camera/fly_eye.jpg")
        self.assertIn(cam_resp.status_code, (200, 204))

    def test_06_real_world_neighborhood_world_exists_and_valid_sdf(self):
        world_path = pkg_root / "worlds" / "real_world_neighborhood.world"
        self.assertTrue(world_path.exists())
        txt = world_path.read_text(encoding="utf-8")
        self.assertIn('<sdf version="1.8">', txt)
        self.assertIn("9.80665", txt)
        self.assertIn("House 1", txt)
        self.assertIn("road_north_south", txt)
        self.assertIn("pedestrian_crossing", txt)


if __name__ == "__main__":
    unittest.main()
