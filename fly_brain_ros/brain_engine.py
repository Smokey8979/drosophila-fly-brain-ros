"""
Persistent PyTorch LIF Brain Engine for the Drosophila Connectome.

Maintains the 138,639-neuron state in memory across control cycles, allowing
incremental stepping without recompilation or reinitialization. Includes:
  - Hybrid adaptive sparse propagation (event-driven CSR slices + sparse mm fallback)
  - Whole-brain distributed neuropil arousal & multi-modal sensory stimulation
  - Safe zero-pickle NumPy checkpoint serialization & weight caching
  - Thread-safe state inspection and cycle-level active subnetwork telemetry
"""

import base64
import io
import os
import pickle
import threading
import time as _time_module
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

pkg_dir = Path(__file__).resolve().parent
if str(pkg_dir) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(pkg_dir))

try:
    from fly_brain_ros.neuron_metadata import (
        APPETITIVE_PAM_PATHWAY,
        AVERSIVE_PPL1_PATHWAY,
        BIOLOGICAL_METADATA,
        BITTER_GRNS_ALL,
        DNA01_LEFT,
        DNA01_RIGHT,
        DNA02_LEFT,
        DNA02_RIGHT,
        LC4_ALL_LEFT,
        LC4_ALL_RIGHT,
        MDN_1,
        MDN_2,
        P9_ODN1_LEFT,
        P9_ODN1_RIGHT,
        SUGAR_GRNS_ALL,
        VISUAL_APPROACH_PREMOTOR_LEFT,
        VISUAL_APPROACH_PREMOTOR_RIGHT,
        get_neuron_info,
        query_neuron_connections,
        resolve_neuron_name_or_alias,
    )
    from fly_brain_ros.connectome_spatial_layout import (
        NEUROPILS,
        load_spatial_neuropil_ids,
    )
except ImportError:
    from neuron_metadata import (  # type: ignore
        BIOLOGICAL_METADATA,
        DNA01_LEFT,
        DNA01_RIGHT,
        DNA02_LEFT,
        DNA02_RIGHT,
        MDN_1,
        MDN_2,
        P9_ODN1_LEFT,
        P9_ODN1_RIGHT,
        get_neuron_info,
        query_neuron_connections,
        resolve_neuron_name_or_alias,
    )
    from connectome_spatial_layout import (  # type: ignore
        NEUROPILS,
        load_spatial_neuropil_ids,
    )


class PoissonSpikeGenerator(nn.Module):
    """Generates Poisson-distributed spikes from input firing rates (Hz)."""

    def __init__(self, dt_ms: float, scale: float = 250.0, device: str = "cpu"):
        super().__init__()
        self.prob_scale = float(dt_ms) / 1000.0
        self.scale = float(scale)
        self.device = device

    def forward(self, rates: torch.Tensor, generator=None, active_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Generate clamped Bernoulli spikes, optionally sampling active inputs only."""
        if active_indices is None:
            probs = torch.clamp(rates * self.prob_scale, 0.0, 1.0)
            return torch.bernoulli(probs, generator=generator) * self.scale

        spikes = torch.zeros_like(rates)
        if active_indices.numel() == 0:
            return spikes

        active_rates = rates.index_select(1, active_indices)
        probs = torch.clamp(active_rates * self.prob_scale, 0.0, 1.0)
        active_spikes = torch.bernoulli(probs, generator=generator) * self.scale
        spikes.index_copy_(1, active_indices, active_spikes)
        return spikes


class AlphaSynapse(nn.Module):
    """Conductance dynamics with exponential decay and synaptic transmission delay."""

    def __init__(self, batch_size: int, num_neurons: int, dt_ms: float,
                 tau_syn: float = 5.0, delay_ms: float = 1.8, device: str = "cpu"):
        super().__init__()
        safe_tau = max(1e-4, float(tau_syn))
        self.time_factor = min(1.0, max(0.0, float(dt_ms) / safe_tau))
        self.steps_delay = max(1, int(round(delay_ms / dt_ms)))
        self.size = num_neurons
        self.batch = batch_size
        self.device = device
        self.delay_head = 0

    def state_init(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.delay_head = 0
        conductance = torch.zeros(self.batch, self.size, device=self.device)
        # Keep steps_delay + 1 ring slots (19 at dt=0.1ms, delay=1.8ms)
        delay_buffer = torch.zeros(self.batch, self.steps_delay + 1, self.size, device=self.device)
        return conductance, delay_buffer

    def forward(self, input_current: torch.Tensor, conductance: torch.Tensor,
                delay_buffer: torch.Tensor, refrac_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance synaptic delay using a fixed-allocation circular ring buffer."""
        delayed_input = delay_buffer[:, self.delay_head, :]
        conductance_new = conductance * (1.0 - self.time_factor) + delayed_input * refrac_mask

        # Overwrite consumed slot in-place instead of shifting full tensor
        delay_buffer[:, self.delay_head, :] = input_current
        self.delay_head = (self.delay_head + 1) % delay_buffer.shape[1]
        return conductance_new, delay_buffer


class LIFNeuron(nn.Module):
    """Leaky Integrate-and-Fire neuron integration with hard reset and refractory freeze."""

    def __init__(self, batch_size: int, num_neurons: int, dt_ms: float,
                 v_0: float = -52.0, v_rst: float = -52.0, v_th: float = -45.0,
                 tau_mem: float = 20.0, device: str = "cpu"):
        super().__init__()
        self.size = num_neurons
        self.dt = float(dt_ms)
        self.v_0 = float(v_0)
        self.v_rst = float(v_rst)
        self.v_th = float(v_th)
        self.time_factor = min(1.0, max(0.0, self.dt / max(1e-4, float(tau_mem))))
        self.device = device
        self.batch = batch_size

    def state_init(self) -> Tuple[torch.Tensor, torch.Tensor]:
        v = torch.full((self.batch, self.size), self.v_0, device=self.device)
        spikes = torch.zeros(self.batch, self.size, device=self.device)
        return spikes, v

    def forward(self, conductance: torch.Tensor, voltage_stim: torch.Tensor,
                v: torch.Tensor, refrac_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if refrac_mask is not None:
            dv = voltage_stim + self.time_factor * (conductance - (v - self.v_0))
            v = v + dv * refrac_mask
        else:
            v = v + voltage_stim
            v = v + self.time_factor * (conductance - (v - self.v_0))
        spikes = (v > self.v_th).float()
        v = torch.where(spikes > 0, torch.full_like(v, self.v_rst), v)
        return spikes, v


class AlphaLIF(nn.Module):
    """Composite neuron layer managing synaptic conductance, LIF, and refractory clock."""

    def __init__(self, batch_size: int, num_neurons: int, dt_ms: float,
                 exc_indices: Optional[List[int]] = None, t_rfc_ms: float = 2.2, device: str = "cpu"):
        super().__init__()
        self.size = num_neurons
        self.synapse = AlphaSynapse(batch_size, num_neurons, dt_ms, device=device)
        self.neuron = LIFNeuron(batch_size, num_neurons, dt_ms, device=device)
        self.base_refrac = int(round(t_rfc_ms / dt_ms))

        self.refrac_steps = torch.full((num_neurons,), self.base_refrac, dtype=torch.long, device=device)
        if exc_indices:
            self.refrac_steps[exc_indices] = 0

    def state_init(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        conductance, delay_buffer = self.synapse.state_init()
        spikes, v = self.neuron.state_init()
        refrac = self.refrac_steps.unsqueeze(0).repeat(self.neuron.batch, 1).float()
        return conductance, delay_buffer, spikes, v, refrac

    def forward(self, recurrent_input: torch.Tensor, voltage_stim: torch.Tensor,
                conductance: torch.Tensor, delay_buffer: torch.Tensor,
                spikes: torch.Tensor, v: torch.Tensor, refrac: torch.Tensor):
        # Clamp refractory counter to avoid unbounded float increment
        refrac = torch.where(
            spikes > 0,
            torch.zeros_like(refrac),
            torch.clamp(refrac + 1.0, max=float(self.base_refrac + 1)),
        )
        refrac_mask = (refrac >= self.refrac_steps.unsqueeze(0)).float()

        conductance_new, delay_buffer = self.synapse(
            recurrent_input, conductance, delay_buffer, refrac_mask
        )
        spikes, v_new = self.neuron(conductance, voltage_stim, v, refrac_mask=refrac_mask)
        conductance_new = torch.where(spikes > 0, torch.zeros_like(conductance_new), conductance_new)
        return conductance_new, delay_buffer, spikes, v_new, refrac


class FlyBrainEngine:
    """High-performance persistent wrapper for the 138,639-neuron Drosophila connectome."""

    # Threshold separating fast Python sparse slice propagation from C++ sparse mm
    HYBRID_MM_THRESHOLD = 1400

    def __init__(self, comp_path: Any, conn_path: Any, cache_dir: Optional[Any] = None,
                 dt_ms: float = 0.1, device: str = "cpu"):
        self.comp_path = Path(comp_path)
        self.conn_path = Path(conn_path)
        self.cache_dir = Path(cache_dir) if cache_dir else self.conn_path.parent
        self.dt_ms = float(dt_ms)
        self.device = device
        self._lock = threading.RLock()

        self.num_neurons = 0
        self.flyid2i: Dict[int, int] = {}
        self.i2flyid: Dict[int, int] = {}
        self.weights: Optional[torch.Tensor] = None
        self.outgoing_weights: Optional[torch.Tensor] = None
        self.neurons: Optional[AlphaLIF] = None

        # State tensors
        self.conductance: Optional[torch.Tensor] = None
        self.delay_buffer: Optional[torch.Tensor] = None
        self.spikes: Optional[torch.Tensor] = None
        self.v: Optional[torch.Tensor] = None
        self.refrac: Optional[torch.Tensor] = None
        self.rates: Optional[torch.Tensor] = None
        self.last_cycle_spikes: Optional[torch.Tensor] = None

        self.poisson: Optional[PoissonSpikeGenerator] = None
        self._active_rate_index_set: Set[int] = set()
        self.active_rate_indices = torch.empty(0, dtype=torch.long, device=self.device)
        self._arousal_indices: List[int] = []
        self._arousal_rate_hz: float = 0.0

        # Anatomical neuropil assignment [1..7] for all 138k neurons
        self.neuropil_ids: Optional[np.ndarray] = None
        self.neuropil_masks: Dict[int, torch.Tensor] = {}

        self.w_scale = 0.275
        self.is_initialized = False
        self.last_step_stats: Dict[str, Any] = {}
        self.last_neuropil_spikes: Dict[int, int] = {nid: 0 for nid in NEUROPILS}

        # Sparse 3-factor Hebbian / STDP plastic synapse submatrix
        self._plastic_pre: Optional[torch.Tensor] = None
        self._plastic_post: Optional[torch.Tensor] = None
        self._plastic_out_pos: Optional[torch.Tensor] = None
        self._plastic_in_pos: Optional[torch.Tensor] = None
        self._plastic_w0: Optional[torch.Tensor] = None
        self._plastic_elig: Optional[torch.Tensor] = None
        self.plastic_updates_count: int = 0

    def _save_csr_npz(self, path: Path, csr_tensor: torch.Tensor):
        """Persist CSR tensor components via pickle-free compressed NumPy archive."""
        tmp_path = path.with_suffix(".tmp.npz")
        cpu_t = csr_tensor.cpu()
        np.savez(
            tmp_path,
            crow=cpu_t.crow_indices().numpy(),
            col=cpu_t.col_indices().numpy(),
            val=cpu_t.values().numpy(),
            shape=np.array(cpu_t.shape, dtype=np.int64),
        )
        os.replace(tmp_path, path)

    def _load_csr_npz(self, path: Path) -> torch.Tensor:
        """Load CSR tensor strictly without pickle deserialization."""
        with np.load(path, allow_pickle=False) as arc:
            crow = torch.from_numpy(arc["crow"]).to(torch.int64)
            col = torch.from_numpy(arc["col"]).to(torch.int64)
            val = torch.from_numpy(arc["val"]).to(torch.float32)
            shape = tuple(int(x) for x in arc["shape"])
            return torch.sparse_csr_tensor(crow, col, val, size=shape)

    def initialize(
        self,
        exc_flywire_ids=None,
        enable_arousal: bool = False,
        arousal_pool_size: int = 3000,
        arousal_rate_hz: float = 42.0,
    ) -> float:
        """Load connectome matrices and build persistent neural states.

        Args:
            exc_flywire_ids: FlyWire IDs whose refractory constraint is relaxed for Poisson stimulation.
            enable_arousal: If True, activates distributed spontaneous background drive across
                all 7 brain neuropils (excluding decoded motor driver neurons).
            arousal_pool_size: Number of hub interneurons distributed across the connectome.
            arousal_rate_hz: Spontaneous background firing rate (Hz) per hub neuron.
        """
        with self._lock:
            t0 = _time_module.perf_counter()
            if not self.comp_path.exists():
                raise FileNotFoundError(f"Connectome completeness CSV not found: {self.comp_path}")

            df_comp = pd.read_csv(self.comp_path, index_col=0)
            self.flyid2i = {int(j): int(i) for i, j in enumerate(df_comp.index)}
            self.i2flyid = {int(i): int(j) for j, i in self.flyid2i.items()}
            self.num_neurons = len(df_comp)

            csr_npz = self.cache_dir / "weight_csr_safe.npz"
            out_npz = self.cache_dir / "weight_outgoing_csr_safe.npz"
            csr_pkl = self.cache_dir / "weight_csr.pkl"
            out_pkl = self.cache_dir / "weight_outgoing_csr.pkl"

            if csr_npz.exists():
                self.weights = self._load_csr_npz(csr_npz)
            elif csr_pkl.exists():
                with open(csr_pkl, "rb") as f:
                    self.weights = pickle.load(f)
                try:
                    self._save_csr_npz(csr_npz, self.weights)
                except OSError:
                    pass
            else:
                if not self.conn_path.exists():
                    raise FileNotFoundError(
                        f"Neither cached CSR weights nor Parquet file found: {self.conn_path}"
                    )
                df_con = pd.read_parquet(self.conn_path)
                idx = [df_con["Postsynaptic_Index"].to_list(), df_con["Presynaptic_Index"].to_list()]
                val = df_con["Excitatory x Connectivity"].to_list()
                coo = torch.sparse_coo_tensor(idx, val, (self.num_neurons, self.num_neurons)).to(torch.float32)
                self.weights = coo.to_sparse_csr()
                try:
                    self._save_csr_npz(csr_npz, self.weights)
                except OSError:
                    pass

            self.weights = self.weights.to(device=self.device)

            if out_npz.exists():
                self.outgoing_weights = self._load_csr_npz(out_npz)
            elif out_pkl.exists():
                with open(out_pkl, "rb") as f:
                    self.outgoing_weights = pickle.load(f)
                try:
                    self._save_csr_npz(out_npz, self.outgoing_weights)
                except OSError:
                    pass
            else:
                self.outgoing_weights = self.weights.transpose(0, 1).to_sparse_csr()
                try:
                    self._save_csr_npz(out_npz, self.outgoing_weights)
                except OSError:
                    pass

            self.outgoing_weights = self.outgoing_weights.to(device=self.device)

            # Resolve anatomical neuropil mapping [1..7] for all 138,639 neurons
            try:
                np_ids = load_spatial_neuropil_ids(comp_csv_path=str(self.comp_path))
                if len(np_ids) == self.num_neurons:
                    self.neuropil_ids = np_ids
                else:
                    self.neuropil_ids = np.full(self.num_neurons, 7, dtype=np.int32)
            except Exception:
                self.neuropil_ids = np.full(self.num_neurons, 7, dtype=np.int32)

            exc_index_set: Set[int] = set()
            if exc_flywire_ids:
                for fid in exc_flywire_ids:
                    try:
                        fid_i = int(fid)
                    except (TypeError, ValueError):
                        continue
                    if fid_i in self.flyid2i:
                        exc_index_set.add(self.flyid2i[fid_i])

            # Pre-select distributed arousal pool across all 7 neuropils
            self._arousal_indices = []
            self._arousal_rate_hz = 0.0
            if enable_arousal and arousal_pool_size > 0:
                self._arousal_indices = self._select_distributed_arousal_indices(arousal_pool_size)
                exc_index_set.update(self._arousal_indices)

            self.neurons = AlphaLIF(
                batch_size=1,
                num_neurons=self.num_neurons,
                dt_ms=self.dt_ms,
                exc_indices=sorted(exc_index_set),
                device=self.device,
            )
            self.poisson = PoissonSpikeGenerator(self.dt_ms, scale=250.0, device=self.device)

            self.reset_state()
            self.rates = torch.zeros(1, self.num_neurons, device=self.device)
            self.last_cycle_spikes = torch.zeros(self.num_neurons, device=self.device)
            self._active_rate_index_set.clear()
            self.active_rate_indices = torch.empty(0, dtype=torch.long, device=self.device)
            self.is_initialized = True

            if enable_arousal and self._arousal_indices:
                self.enable_whole_brain_arousal(pool_size=arousal_pool_size, rate_hz=arousal_rate_hz)

            self._init_plastic_synapses()
            return _time_module.perf_counter() - t0

    def _init_plastic_synapses(self, max_edges: int = 3000):
        """Index outgoing synapses from sensorimotor & reward/aversion hubs for 3-factor plasticity."""
        if self.weights is None or self.outgoing_weights is None:
            return

        plastic_pre_fids = (
            list(LC4_ALL_LEFT)
            + list(LC4_ALL_RIGHT)
            + list(VISUAL_APPROACH_PREMOTOR_LEFT)
            + list(VISUAL_APPROACH_PREMOTOR_RIGHT)
            + list(APPETITIVE_PAM_PATHWAY)
            + list(AVERSIVE_PPL1_PATHWAY)
            + list(SUGAR_GRNS_ALL)
            + list(BITTER_GRNS_ALL)
        )
        out_crow = self.outgoing_weights.crow_indices().cpu().numpy()
        out_col = self.outgoing_weights.col_indices().cpu().numpy()
        out_val = self.outgoing_weights.values().cpu().numpy()

        in_crow = self.weights.crow_indices().cpu().numpy()
        in_col = self.weights.col_indices().cpu().numpy()

        candidates: List[Tuple[float, int, int, int]] = []
        seen_pre: Set[int] = set()
        for fid in plastic_pre_fids:
            pre_idx = self.flyid2i.get(int(fid))
            if pre_idx is None or pre_idx in seen_pre:
                continue
            seen_pre.add(pre_idx)
            s, e = int(out_crow[pre_idx]), int(out_crow[pre_idx + 1])
            for pos in range(s, e):
                w = float(out_val[pos])
                if abs(w) > 1e-6:
                    candidates.append((abs(w), pre_idx, int(out_col[pos]), pos))

        if not candidates:
            return

        candidates.sort(key=lambda item: item[0], reverse=True)
        candidates = candidates[:max_edges]

        pre_l, post_l, out_l, in_l, w0_l = [], [], [], [], []
        for _, pre_idx, post_idx, out_pos in candidates:
            is_, ie_ = int(in_crow[post_idx]), int(in_crow[post_idx + 1])
            row_cols = in_col[is_:ie_]
            rel = int(np.searchsorted(row_cols, pre_idx))
            if rel < len(row_cols) and int(row_cols[rel]) == pre_idx:
                in_pos = is_ + rel
            else:
                matches = np.nonzero(row_cols == pre_idx)[0]
                if matches.size == 0:
                    continue
                in_pos = is_ + int(matches[0])
            pre_l.append(pre_idx)
            post_l.append(post_idx)
            out_l.append(out_pos)
            in_l.append(in_pos)
            w0_l.append(float(out_val[out_pos]))

        if not pre_l:
            return

        self._plastic_pre = torch.tensor(pre_l, dtype=torch.long, device=self.device)
        self._plastic_post = torch.tensor(post_l, dtype=torch.long, device=self.device)
        self._plastic_out_pos = torch.tensor(out_l, dtype=torch.long, device=self.device)
        self._plastic_in_pos = torch.tensor(in_l, dtype=torch.long, device=self.device)
        self._plastic_w0 = torch.tensor(w0_l, dtype=torch.float32, device=self.device)
        self._plastic_elig = torch.zeros(len(pre_l), dtype=torch.float32, device=self.device)

    def apply_three_factor_plasticity(
        self,
        dopamine_signal: float,
        eta: float = 0.025,
        decay: float = 0.002,
    ) -> Dict[str, Any]:
        """Update plastic connectome synapses via Hebbian eligibility trace x neuromodulatory signal."""
        with self._lock:
            if not self.is_initialized or self._plastic_pre is None or self.last_cycle_spikes is None:
                return {"num_plastic_synapses": 0, "updated": False}

            with torch.no_grad():
                pre_act = (self.last_cycle_spikes[self._plastic_pre] > 0).float()
                post_act = (self.last_cycle_spikes[self._plastic_post] > 0).float()
                coinc = pre_act * post_act
                self._plastic_elig = 0.85 * self._plastic_elig + 0.15 * coinc

                da = float(max(-2.0, min(2.0, dopamine_signal)))
                out_vals = self.outgoing_weights.values()
                in_vals = self.weights.values()
                cur_w = out_vals[self._plastic_out_pos]

                if abs(da) > 0.02 or decay > 0.0:
                    abs_w0 = torch.abs(self._plastic_w0)
                    sign_w0 = torch.sign(self._plastic_w0)
                    abs_cur = torch.abs(cur_w)
                    # Modulate synaptic gain preserving biological Dale's law sign
                    delta_mag = (float(eta) * da * self._plastic_elig * abs_w0) - float(decay) * (abs_cur - abs_w0)
                    new_mag = torch.clamp(abs_cur + delta_mag, min=0.25 * abs_w0, max=2.5 * abs_w0)
                    new_w = sign_w0 * new_mag

                    out_vals[self._plastic_out_pos] = new_w
                    in_vals[self._plastic_in_pos] = new_w
                    if abs(da) > 0.02 and float(self._plastic_elig.sum().item()) > 0.0:
                        self.plastic_updates_count += 1

                return self.get_plasticity_stats()

    def get_plasticity_stats(self) -> Dict[str, Any]:
        """Summarize synaptic gain distribution relative to v783 baseline weights."""
        with self._lock:
            if self._plastic_w0 is None or self.outgoing_weights is None:
                return {
                    "num_plastic_synapses": 0,
                    "mean_gain": 1.0,
                    "mean_delta_pct": 0.0,
                    "potentiated_count": 0,
                    "depressed_count": 0,
                    "plastic_updates_count": self.plastic_updates_count,
                    "weight_histogram": [0] * 16,
                }
            with torch.no_grad():
                cur_w = torch.abs(self.outgoing_weights.values()[self._plastic_out_pos])
                abs_w0 = torch.clamp(torch.abs(self._plastic_w0), min=1e-6)
                gains = (cur_w / abs_w0).cpu().numpy()
                pot = int(np.sum(gains > 1.02))
                dep = int(np.sum(gains < 0.98))
                hist, _ = np.histogram(gains, bins=np.linspace(0.25, 2.5, 17))
                mean_gain = float(np.mean(gains))
                return {
                    "num_plastic_synapses": int(gains.size),
                    "mean_gain": round(mean_gain, 4),
                    "mean_delta_pct": round((mean_gain - 1.0) * 100.0, 2),
                    "potentiated_count": pot,
                    "depressed_count": dep,
                    "plastic_updates_count": int(self.plastic_updates_count),
                    "weight_histogram": [int(x) for x in hist],
                }

    def _select_distributed_arousal_indices(self, pool_size: int) -> List[int]:
        """Selects connected interneurons across all 7 neuropils, excluding motor outputs."""
        excluded_fids = {
            P9_ODN1_LEFT, P9_ODN1_RIGHT,
            DNA01_LEFT, DNA01_RIGHT, DNA02_LEFT, DNA02_RIGHT,
            MDN_1, MDN_2,
        }
        excluded_indices = {self.flyid2i[f] for f in excluded_fids if f in self.flyid2i}
        out_deg = torch.diff(self.outgoing_weights.crow_indices()).cpu().numpy()

        selected: List[int] = []
        per_neuropil_quota = max(1, pool_size // len(NEUROPILS))
        for nid in NEUROPILS:
            candidates = np.where((self.neuropil_ids == nid) & (out_deg > 0))[0]
            if len(candidates) == 0:
                continue
            stride = max(1, len(candidates) // per_neuropil_quota)
            picked = candidates[::stride][:per_neuropil_quota]
            for idx in picked:
                idx_i = int(idx)
                if idx_i not in excluded_indices:
                    selected.append(idx_i)
        return selected[:pool_size]

    def enable_whole_brain_arousal(self, pool_size: int = 3000, rate_hz: float = 42.0):
        """Activates balanced spontaneous background oscillation across all 7 neuropils."""
        with self._lock:
            if not self.is_initialized:
                return
            if not self._arousal_indices:
                self._arousal_indices = self._select_distributed_arousal_indices(pool_size)
            self._arousal_rate_hz = float(max(0.0, rate_hz))
            arousal_rates = {self.i2flyid[idx]: self._arousal_rate_hz for idx in self._arousal_indices}
            self.set_rates_by_id(arousal_rates)

    def reset_state(self):
        """Resets membrane voltages, conductances, refractory counters, and delay buffers."""
        with self._lock:
            self.conductance, self.delay_buffer, self.spikes, self.v, self.refrac = self.neurons.state_init()
            if self.num_neurons > 0:
                self.last_cycle_spikes = torch.zeros(self.num_neurons, device=self.device)
            self.last_neuropil_spikes = {nid: 0 for nid in NEUROPILS}

    def set_rates_by_id(self, rate_dict: Dict[Any, Any]):
        """Update external Poisson rates (supports both int and string FlyWire keys)."""
        with self._lock:
            if self.rates is None:
                return
            indices_changed = False

            for raw_fid, rate in rate_dict.items():
                try:
                    flyid = int(raw_fid)
                except (TypeError, ValueError):
                    continue

                idx = self.flyid2i.get(flyid)
                if idx is None:
                    continue

                rate_value = float(rate)
                if not np.isfinite(rate_value) or rate_value < 0.0:
                    raise ValueError(f"Invalid firing rate for FlyWire ID {flyid}: {rate_value}")

                was_active = idx in self._active_rate_index_set
                is_active = rate_value > 0.0
                self.rates[0, idx] = rate_value

                if is_active and not was_active:
                    self._active_rate_index_set.add(idx)
                    indices_changed = True
                elif was_active and not is_active:
                    self._active_rate_index_set.remove(idx)
                    indices_changed = True

            if indices_changed:
                self.active_rate_indices = torch.tensor(
                    sorted(self._active_rate_index_set),
                    dtype=torch.long,
                    device=self.device,
                )

    def _event_driven_propagation(self, active_indices: List[int]) -> torch.Tensor:
        """Accumulate outgoing synaptic input from active presynaptic neurons."""
        weighted_spikes = torch.zeros_like(self.spikes)
        if not active_indices:
            return weighted_spikes

        row_ptr = self.outgoing_weights.crow_indices()
        post_indices = self.outgoing_weights.col_indices()
        edge_weights = self.outgoing_weights.values()
        source_spikes = self.spikes[0]
        target_input = weighted_spikes[0]

        for pre_idx in active_indices:
            start = int(row_ptr[pre_idx].item())
            end = int(row_ptr[pre_idx + 1].item())
            if start < end:
                target_input.index_add_(0, post_indices[start:end], edge_weights[start:end] * source_spikes[pre_idx])

        return weighted_spikes

    def step(self, num_steps: int = 1) -> np.ndarray:
        """Advance the whole-brain simulation by num_steps discrete timesteps."""
        with self._lock:
            profile_total_start = _time_module.perf_counter()
            profile = {
                "setup_sec": 0.0,
                "sensory_input_sec": 0.0,
                "active_count_sec": 0.0,
                "propagation_sec": 0.0,
                "recurrent_input_sec": 0.0,
                "neuron_update_sec": 0.0,
                "output_accumulation_sec": 0.0,
            }

            t0 = _time_module.perf_counter()
            accumulated_spikes = torch.zeros(self.num_neurons, device=self.device)
            profile["setup_sec"] += _time_module.perf_counter() - t0

            zero_spike_steps = 0
            active_counts: List[int] = []

            with torch.no_grad():
                for _ in range(num_steps):
                    t0 = _time_module.perf_counter()
                    p_spikes = self.poisson(self.rates, active_indices=self.active_rate_indices)
                    v_stim = self.w_scale * p_spikes
                    profile["sensory_input_sec"] += _time_module.perf_counter() - t0

                    t0 = _time_module.perf_counter()
                    active_tensor = torch.nonzero(self.spikes[0], as_tuple=False).flatten()
                    active_count = int(active_tensor.numel())
                    active_counts.append(active_count)
                    profile["active_count_sec"] += _time_module.perf_counter() - t0

                    t0 = _time_module.perf_counter()
                    if active_count == 0:
                        zero_spike_steps += 1
                        weighted_spikes = torch.zeros_like(self.spikes)
                    elif active_count < self.HYBRID_MM_THRESHOLD:
                        weighted_spikes = self._event_driven_propagation(active_tensor.tolist())
                    else:
                        weighted_spikes = torch.sparse.mm(self.weights, self.spikes.t()).t()
                    profile["propagation_sec"] += _time_module.perf_counter() - t0

                    t0 = _time_module.perf_counter()
                    recurrent_in = self.w_scale * weighted_spikes
                    profile["recurrent_input_sec"] += _time_module.perf_counter() - t0

                    t0 = _time_module.perf_counter()
                    self.conductance, self.delay_buffer, self.spikes, self.v, self.refrac = self.neurons(
                        recurrent_in, v_stim, self.conductance, self.delay_buffer, self.spikes, self.v, self.refrac
                    )
                    profile["neuron_update_sec"] += _time_module.perf_counter() - t0

                    t0 = _time_module.perf_counter()
                    accumulated_spikes += self.spikes[0]
                    profile["output_accumulation_sec"] += _time_module.perf_counter() - t0

                self.last_cycle_spikes = accumulated_spikes
                cycle_active_mask = accumulated_spikes > 0
                cycle_active_indices = torch.nonzero(cycle_active_mask, as_tuple=False).flatten()
                non_resting_count = int((torch.abs(self.v[0] - self.neurons.neuron.v_0) > 1e-3).sum().item())

                if self.neuropil_ids is not None and cycle_active_indices.numel() > 0:
                    active_np_cpu = cycle_active_indices.cpu().numpy()
                    np_hits = self.neuropil_ids[active_np_cpu]
                    counts = np.bincount(np_hits, minlength=8)
                    self.last_neuropil_spikes = {nid: int(counts[nid]) for nid in NEUROPILS}
                else:
                    self.last_neuropil_spikes = {nid: 0 for nid in NEUROPILS}

            profile_total_sec = _time_module.perf_counter() - profile_total_start
            profile["other_sec"] = max(0.0, profile_total_sec - sum(profile.values()))
            profile["total_sec"] = profile_total_sec

            self.last_step_stats = {
                "steps": int(num_steps),
                "zero_spike_steps": zero_spike_steps,
                "mean_active_spikes": (sum(active_counts) / len(active_counts)) if active_counts else 0.0,
                "max_active_spikes": max(active_counts, default=0),
                "cycle_unique_active_neurons": int(cycle_active_indices.numel()),
                "cycle_total_spikes": int(accumulated_spikes.sum().item()),
                "non_resting_neurons": non_resting_count,
                "utilization_pct": round((non_resting_count / max(1, self.num_neurons)) * 100.0, 2),
                "stimulated_neurons": len(self._active_rate_index_set),
                **{f"profile_{key}": round(value, 6) for key, value in profile.items()},
            }

            return accumulated_spikes.cpu().numpy()

    def inspect_neuron(self, identifier: Any) -> Dict[str, Any]:
        """Inspect detailed physiological state and connectivity for a single neuron."""
        with self._lock:
            if not self.is_initialized:
                return {"error": "Connectome not initialized.", "query": str(identifier)}

            ident_str = str(identifier).strip()
            val = None
            is_numeric = False
            try:
                val = int(ident_str)
                is_numeric = True
            except (ValueError, TypeError):
                val = resolve_neuron_name_or_alias(ident_str)

            if val is None:
                return {
                    "error": (
                        f"Neuron identifier '{ident_str}' is neither a recognized biological neuron name/alias, "
                        f"nor a valid local index (0..{self.num_neurons-1}), nor an authenticated FlyWire ID."
                    ),
                    "query": ident_str,
                }

            # Ambiguity guard: zero-padded short strings should count as FlyWire IDs only if > 10^9
            if val in self.flyid2i:
                local_idx = self.flyid2i[val]
                flyid = val
            elif 0 <= val < self.num_neurons and val < 10**9:
                local_idx = val
                flyid = self.i2flyid.get(val, val)
            else:
                if is_numeric and val >= 10**9:
                    return {
                        "error": f"FlyWire ID '{ident_str}' not found in the {self.num_neurons}-neuron connectome dataset.",
                        "query": ident_str,
                    }
                return {
                    "error": f"Connectome local matrix index {val} is out of bounds (valid range: 0 to {self.num_neurons-1}).",
                    "query": ident_str,
                }

            meta = get_neuron_info(flyid, local_idx)

            with torch.no_grad():
                cur_v = float(self.v[0, local_idx].item()) if self.v is not None else -52.0
                cur_cond = float(self.conductance[0, local_idx].item()) if self.conductance is not None else 0.0
                step_spk = bool(self.spikes[0, local_idx].item() > 0) if self.spikes is not None else False
                cyc_spk = bool(self.last_cycle_spikes[local_idx].item() > 0) if self.last_cycle_spikes is not None else False
                is_spiking = step_spk or cyc_spk
                rate_hz = float(self.rates[0, local_idx].item()) if self.rates is not None else 0.0

            pre_list, post_list, tot_pre, tot_post = query_neuron_connections(
                local_idx, self.weights, self.outgoing_weights, self.i2flyid, max_top=10
            )

            return {
                "flywire_id": str(flyid),
                "local_index": int(local_idx),
                "name": meta["name"],
                "functional_group": meta["functional_group"],
                "hemisphere": meta["hemisphere"],
                "role": meta["role"],
                "membrane_voltage_mv": round(cur_v, 2),
                "conductance": round(cur_cond, 4),
                "is_spiking": is_spiking,
                "input_rate_hz": round(rate_hz, 1),
                "total_presynaptic_count": tot_pre,
                "total_postsynaptic_count": tot_post,
                "top_presynaptic_inputs": pre_list,
                "top_postsynaptic_targets": post_list,
            }

    def get_active_subnetwork_summary(self, max_active: int = 25) -> Dict[str, Any]:
        """Provides a fast summary of active neurons across the full latest step cycle."""
        with self._lock:
            if not self.is_initialized or self.spikes is None:
                return {
                    "active_count_step": 0,
                    "active_nodes": [],
                    "active_input_rates": {},
                    "neuropil_activity": {},
                }

            with torch.no_grad():
                # Combine accumulated cycle spikes with instantaneous final step spikes
                if self.last_cycle_spikes is not None:
                    active_vec = torch.maximum(self.last_cycle_spikes, self.spikes[0])
                else:
                    active_vec = self.spikes[0]

                active_indices = torch.nonzero(active_vec, as_tuple=False).flatten()
                total_active = int(active_indices.numel())

                if total_active > max_active:
                    counts_slice = active_vec[active_indices]
                    _, top_order = torch.topk(counts_slice, k=max_active, largest=True, sorted=True)
                    sampled_indices = active_indices[top_order].tolist()
                else:
                    sampled_indices = active_indices.tolist()

                v_slice = self.v[0, sampled_indices].tolist() if sampled_indices else []
                spk_slice = active_vec[sampled_indices].tolist() if sampled_indices else []

            active_nodes = []
            for idx, v_val, spk_val in zip(sampled_indices, v_slice, spk_slice):
                fid = self.i2flyid.get(idx, idx)
                meta = get_neuron_info(fid, idx)
                nid = int(self.neuropil_ids[idx]) if self.neuropil_ids is not None else 7
                active_nodes.append({
                    "local_index": int(idx),
                    "flywire_id": str(fid),
                    "name": meta["name"],
                    "group": meta["functional_group"],
                    "neuropil_id": nid,
                    "voltage": round(float(v_val), 2),
                    "spike_count": int(spk_val),
                })

            # Keep active_input_rates compact and fast (< 0.1 ms)
            sample_rate_indices = sorted(self._active_rate_index_set)[:40]
            return {
                "active_count_step": total_active,
                "active_nodes": active_nodes,
                "active_input_rates": {
                    str(self.i2flyid[idx]): round(float(self.rates[0, idx].item()), 1)
                    for idx in sample_rate_indices
                },
                "neuropil_activity": {
                    NEUROPILS[nid]["code"]: int(cnt)
                    for nid, cnt in self.last_neuropil_spikes.items()
                    if nid in NEUROPILS
                },
            }

    def save_dynamic_state(self) -> Dict[str, Any]:
        """Serialize dynamic LIF state safely using zlib-compressed NumPy arrays (zero pickle)."""
        with self._lock:
            if not self.is_initialized or self.v is None:
                return {}

            with torch.no_grad():
                v_tensor = self.v[0]
                non_resting_mask = torch.abs(v_tensor - self.neurons.neuron.v_0) > 0.05
                non_resting_indices = torch.nonzero(non_resting_mask, as_tuple=False).flatten()
                non_resting_count = int(non_resting_indices.numel())

                sample_idx = non_resting_indices[:500].tolist()
                v_sparse = {
                    str(idx): round(float(v_tensor[idx].item()), 3)
                    for idx in sample_idx
                }

                active_rates_dict = {
                    str(self.i2flyid[idx]): float(self.rates[0, idx].item())
                    for idx in self._active_rate_index_set
                }

                delay_head = int(self.neurons.synapse.delay_head) if hasattr(self.neurons.synapse, "delay_head") else 0
                rng_bytes = torch.get_rng_state().numpy()

                npz_kwargs = dict(
                    v=self.v.cpu().numpy().astype(np.float32),
                    conductance=self.conductance.cpu().numpy().astype(np.float32),
                    delay_buffer=self.delay_buffer.cpu().numpy().astype(np.float32),
                    spikes=self.spikes.cpu().numpy().astype(np.float32),
                    refrac=self.refrac.cpu().numpy().astype(np.float32),
                    delay_head=np.array([delay_head], dtype=np.int64),
                    rng_state=rng_bytes,
                )
                if self._plastic_w0 is not None and self.outgoing_weights is not None:
                    cur_w = torch.abs(self.outgoing_weights.values()[self._plastic_out_pos])
                    abs_w0 = torch.clamp(torch.abs(self._plastic_w0), min=1e-6)
                    gains_np = (cur_w / abs_w0).cpu().numpy().astype(np.float16)
                    if float(np.max(np.abs(gains_np - 1.0))) > 1e-3:
                        npz_kwargs["plastic_gains"] = gains_np

                buf = io.BytesIO()
                np.savez_compressed(buf, **npz_kwargs)
                tensors_npz_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                rng_b64 = base64.b64encode(rng_bytes.tobytes()).decode("ascii")

                return {
                    "serialization": "numpy_npz_v1",
                    "v_mean": round(float(v_tensor.mean().item()), 3),
                    "v_min": round(float(v_tensor.min().item()), 3),
                    "v_max": round(float(v_tensor.max().item()), 3),
                    "non_resting_count": non_resting_count,
                    "v_sparse": v_sparse,
                    "active_rates": active_rates_dict,
                    "delay_head": delay_head,
                    "plastic_updates_count": int(self.plastic_updates_count),
                    "tensors_npz_b64": tensors_npz_b64,
                    "rng_state_b64": rng_b64,
                }

    def restore_dynamic_state(self, state_dict: Dict[str, Any]):
        """Restore dynamic neural state from validated checkpoint safely without pickle."""
        with self._lock:
            if not self.is_initialized or not state_dict:
                return

            with torch.no_grad():
                # Clear previous stimulus rates cleanly before applying restored state
                if self.rates is not None:
                    self.rates.zero_()
                self._active_rate_index_set.clear()
                self.active_rate_indices = torch.empty(0, dtype=torch.long, device=self.device)

                npz_b64 = state_dict.get("tensors_npz_b64")
                if npz_b64:
                    try:
                        raw_bytes = base64.b64decode(npz_b64)
                        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as arc:
                            if "v" in arc and arc["v"].shape == self.v.shape:
                                self.v = torch.from_numpy(arc["v"].copy()).to(device=self.device)
                            if "conductance" in arc and arc["conductance"].shape == self.conductance.shape:
                                self.conductance = torch.from_numpy(arc["conductance"].copy()).to(device=self.device)
                            if "delay_buffer" in arc and arc["delay_buffer"].shape == self.delay_buffer.shape:
                                self.delay_buffer = torch.from_numpy(arc["delay_buffer"].copy()).to(device=self.device)
                            if "spikes" in arc and arc["spikes"].shape == self.spikes.shape:
                                self.spikes = torch.from_numpy(arc["spikes"].copy()).to(device=self.device)
                            if "refrac" in arc and arc["refrac"].shape == self.refrac.shape:
                                self.refrac = torch.from_numpy(arc["refrac"].copy()).to(device=self.device)
                            if "delay_head" in arc:
                                self.neurons.synapse.delay_head = int(arc["delay_head"][0]) % self.delay_buffer.shape[1]
                            if "rng_state" in arc:
                                rng_arr = arc["rng_state"].copy()
                                torch.set_rng_state(torch.from_numpy(rng_arr))
                            if "plastic_gains" in arc and self._plastic_w0 is not None and self.outgoing_weights is not None:
                                gains_np = arc["plastic_gains"].astype(np.float32)
                                if gains_np.shape[0] == self._plastic_w0.shape[0]:
                                    gains_t = torch.from_numpy(gains_np).to(device=self.device)
                                    restored_w = self._plastic_w0 * torch.clamp(gains_t, min=0.25, max=2.5)
                                    self.outgoing_weights.values()[self._plastic_out_pos] = restored_w
                                    self.weights.values()[self._plastic_in_pos] = restored_w
                        self.plastic_updates_count = int(state_dict.get("plastic_updates_count", self.plastic_updates_count))
                        active_rates = state_dict.get("active_rates", {})
                        if self._arousal_indices and self._arousal_rate_hz > 0.0:
                            arousal_rates = {
                                self.i2flyid[idx]: self._arousal_rate_hz
                                for idx in self._arousal_indices
                                if idx in self.i2flyid
                            }
                            self.set_rates_by_id(arousal_rates)
                        if active_rates:
                            self.set_rates_by_id(active_rates)
                        return
                    except Exception:
                        pass

                # Sparse fallback for legacy/minimal checkpoints (never execute pickle.loads)
                self.reset_state()
                v_sparse = state_dict.get("v_sparse", {})
                for idx_str, v_val in v_sparse.items():
                    try:
                        idx = int(idx_str)
                        if 0 <= idx < self.num_neurons:
                            self.v[0, idx] = float(v_val)
                    except (TypeError, ValueError):
                        continue

                delay_head = int(state_dict.get("delay_head", 0))
                if hasattr(self.neurons.synapse, "delay_head"):
                    self.neurons.synapse.delay_head = delay_head % max(1, self.delay_buffer.shape[1])

                active_rates = state_dict.get("active_rates", {})
                if self._arousal_indices and self._arousal_rate_hz > 0.0:
                    arousal_rates = {
                        self.i2flyid[idx]: self._arousal_rate_hz
                        for idx in self._arousal_indices
                        if idx in self.i2flyid
                    }
                    self.set_rates_by_id(arousal_rates)
                if active_rates:
                    self.set_rates_by_id(active_rates)

                rng_b64 = state_dict.get("rng_state_b64")
                if rng_b64:
                    try:
                        rng_bytes = base64.b64decode(rng_b64)
                        torch.set_rng_state(torch.ByteTensor(list(rng_bytes)))
                    except Exception:
                        pass
