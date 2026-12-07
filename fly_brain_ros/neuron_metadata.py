"""
Biological Neuron Metadata & Connectome Topology Mapping for Drosophila Melanogaster.

Provides authenticated biological FlyWire IDs, anatomical annotations, cell classes,
and functional descriptions from:
  - Shiu et al., Nature (2024): Whole-brain connectome LIF model.
  - Ache et al., Neuron (2019): Lobula Columellar (LC4) looming detection.
  - Bidaye et al., Science (2014): Moonwalker descending neurons (MDN).
  - Suver et al., J. Neurosci (2016): DNa01/DNa02 turning descending neurons.
"""

from typing import Dict, List, Optional, Any, Tuple
import torch

# ---------------------------------------------------------------------------
# Authenticated Biological Neuron Populations
# ---------------------------------------------------------------------------

# 1. Forward Locomotion Descending Drivers
P9_ODN1_LEFT = 720575940626730883
P9_ODN1_RIGHT = 720575940620300308
P9_LEFT = 720575940627652358
P9_RIGHT = 720575940635872101

# 2. Asymmetric Steering / Turning Descending Neurons
DNA01_LEFT = 720575940644438551
DNA02_LEFT = 720575940604737708
DNA01_RIGHT = 720575940627787609
DNA02_RIGHT = 720575940629327659

# 3. Backward Walking / Startle Moonwalker Descending Neurons (MDN)
MDN_1 = 720575940616026939
MDN_2 = 720575940631082808
MDN_3 = 720575940640331472
MDN_4 = 720575940610236514

# 4. Fast Escape Jump Descending Neurons
GIANT_FIBER_1 = 720575940622838154
GIANT_FIBER_2 = 720575940632499757

# 5. Proboscis Motor Neurons (Feeding / Consummatory)
MN9_LEFT = 720575940660219265
MN9_RIGHT = 720575940618238523

# 6. Antennal Grooming Descending Neurons
ADN1_LEFT = 720575940624319124
ADN1_RIGHT = 720575940616185531

# 7. Lobula Columellar (LC4) Visual Looming / Threat Detection Neurons
LC4_LEFT = [
    720575940605598892, 720575940611134833, 720575940612580977,
    720575940613256863, 720575940613260959, 720575940614914107,
    720575940615462587, 720575940617176321, 720575940617266722,
    720575940618807105, 720575940620795728, 720575940622108001,
]

LC4_RIGHT = [
    720575940624017251, 720575940625038090, 720575940625934973,
    720575940625991043, 720575940626605200, 720575940626626895,
    720575940628454522, 720575940628462340, 720575940630851036,
    720575940638496720, 720575940603637438, 720575940610522009,
]

# 8. Sugar Gustatory Receptor Neurons (Appetitive Reinforcement / Taste)
SUGAR_GRNS = [
    720575940616885538, 720575940630233916, 720575940639332736,
    720575940632889389, 720575940617000768, 720575940632425919,
    720575940637568838, 720575940629176663, 720575940621502051,
    720575940638202345, 720575940612670570, 720575940611875570,
]

# 9. Bitter Gustatory Receptor Neurons (Aversive Reinforcement / Danger)
BITTER_GRNS = [
    720575940619072513, 720575940646212996, 720575940622298631,
    720575940642088333, 720575940627692048, 720575940617239197,
    720575940618682526, 720575940604714528, 720575940603266592,
]

# 10. Johnston's Organ (Mechanosensory / Wind / Vibration)
JO_EV = [
    720575940645106376, 720575940615272415, 720575940619869120,
    720575940620257345, 720575940620382889, 720575940630834683,
]

# Full Shiu et al. (Nature 2024) sensory populations from example.ipynb for broad
# biological activation (kept separate from the 69 core landmark metadata table).
LC4_ALL_LEFT_EXTRA = [
    720575940612093351, 720575940612323025, 720575940612380723, 720575940612498129,
    720575940612518055, 720575940612968421, 720575940613609484, 720575940613638041,
    720575940614572742, 720575940614582946, 720575940615053580, 720575940615127227,
    720575940615232217, 720575940615575007, 720575940616066705, 720575940616713355,
    720575940617026260, 720575940617348379, 720575940618002644, 720575940618234704,
    720575940618234715, 720575940618266459, 720575940618267227, 720575940618275520,
    720575940618312606, 720575940618676440, 720575940618709158, 720575940618723749,
    720575940619397542, 720575940620314221, 720575940620314612, 720575940620731380,
    720575940620903551, 720575940621145821, 720575940621522458, 720575940621753579,
    720575940622330582, 720575940622531767, 720575940622939836, 720575940624111763,
]
LC4_ALL_RIGHT_EXTRA = [
    720575940624790781, 720575940624856762, 720575940625841351, 720575940625845447,
    720575940625906702, 720575940625932421, 720575940626553596, 720575940626916936,
    720575940627519107, 720575940628064260, 720575940628081541, 720575940628419527,
    720575940628518400, 720575940628599895, 720575940628606713, 720575940628699560,
    720575940628891863, 720575940629753807, 720575940629964591, 720575940630154660,
    720575940630484495, 720575940630998339, 720575940631032657, 720575940631338271,
    720575940632475449, 720575940632715234, 720575940632769180, 720575940633013355,
    720575940633218863, 720575940633580384, 720575940634517856, 720575940635835967,
    720575940636957006, 720575940638456227, 720575940639817947, 720575940640612480,
    720575940641213824, 720575940645821316, 720575940649229433, 720575940652611745,
]
LC4_ALL_LEFT = LC4_LEFT + LC4_ALL_LEFT_EXTRA
LC4_ALL_RIGHT = LC4_RIGHT + LC4_ALL_RIGHT_EXTRA

SUGAR_GRNS_ALL = SUGAR_GRNS + [
    720575940621754367, 720575940633143833, 720575940613601698, 720575940630797113,
    720575940639198653, 720575940639259967, 720575940624963786, 720575940640649691,
    720575940610788069, 720575940623172843, 720575940628853239,
]

BITTER_GRNS_ALL = BITTER_GRNS + [
    720575940604027168, 720575940619197093, 720575940610259370, 720575940627578156,
    720575940629481516, 720575940618887217, 720575940614281266, 720575940634859188,
    720575940645743412, 720575940637742911, 720575940617094208, 720575940629416318,
    720575940630195909, 720575940615641798, 720575940638312262, 720575940624310345,
    720575940621778381, 720575940619659861, 720575940629146711, 720575940625750105,
    720575940610483162, 720575940610481370, 720575940602353632, 720575940610773090,
    720575940617433830, 720575940628962407, 720575940626287336, 720575940623183083,
    720575940618025199, 720575940619028208, 720575940621864060, 720575940613061118,
    720575940621008895,
]

JO_MECHANOSENSORY_ALL = JO_EV + [
    720575940632449619, 720575940634020508, 720575940605530302, 720575940607140035,
    720575940608742409, 720575940615590843, 720575940620410177, 720575940621870618,
    720575940622344170, 720575940623298559, 720575940626042149, 720575940627379333,
    720575940630080071, 720575940632128031, 720575940632307527, 720575940634820703,
    720575940606154370, 720575940605919334, 720575940608884931, 720575940616655989,
    720575940620543110, 720575940622937528, 720575940624799290, 720575940626565455,
    720575940627941431, 720575940627977457, 720575940628160617, 720575940629188251,
    720575940641921421, 720575940615972027, 720575940618941037, 720575940619729835,
    720575940627282279, 720575940628903247, 720575940604122982, 720575940609486690,
]

OR56A_AVERSIVE = [
    720575940659222657, 720575940641403021, 720575940624211470, 720575940616536209,
    720575940615427734, 720575940628380827, 720575940654069409, 720575940613671330,
    720575940644590116, 720575940612972328, 720575940627318696, 720575940627805096,
    720575940632190765, 720575940633031085, 720575940634955188, 720575940621106102,
    720575940615923131, 720575940608928324, 720575940631467591, 720575940622553420,
]

# Graph-mined FlyWire v783 populations directly presynaptic/postsynaptic to landmarks
# Top presynaptic optic-lobe / visual motion inputs to LC4_ALL_LEFT and LC4_ALL_RIGHT
VISUAL_MOTION_UPSTREAM_LEFT = [
    720575940615310604, 720575940625952755, 720575940627497244, 720575940627800728,
    720575940628307026, 720575940629513222, 720575940629863424, 720575940629687824,
    720575940625778428, 720575940601712649,
]
VISUAL_MOTION_UPSTREAM_RIGHT = [
    720575940627497244, 720575940615310604, 720575940627800728, 720575940625952755,
    720575940628307026, 720575940629823531, 720575940601712649, 720575940632569145,
    720575940625778428, 720575940629687824,
]

# Top asymmetric premotor / Central Complex inputs to DNa01/02 steering neurons
VISUAL_APPROACH_PREMOTOR_LEFT = [
    720575940618058048, 720575940611633010, 720575940614403178, 720575940630085583,
    720575940620686964, 720575940625447994, 720575940633556644, 720575940622324991,
    720575940633565536, 720575940620297819,
]
VISUAL_APPROACH_PREMOTOR_RIGHT = [
    720575940623533749, 720575940620918789, 720575940643118733, 720575940611385806,
    720575940609097429, 720575940604165856, 720575940614909506, 720575940608144732,
    720575940622281904, 720575940626818085,
]

# Top 1-hop postsynaptic targets of Sugar_GRN (appetitive PAM pathway) and Bitter/Or56a (aversive PPL1 pathway)
APPETITIVE_PAM_PATHWAY = [
    720575940629888530, 720575940622695448, 720575940620874757, 720575940627383685,
    720575940626191306, 720575940655014049, 720575940619973712, 720575940614763666,
    720575940638103349, 720575940632648612,
]
AVERSIVE_PPL1_PATHWAY = [
    720575940614635175, 720575940620553094, 720575940624600840, 720575940626826288,
    720575940638557312, 720575940623381286, 720575940621818790, 720575940623154712,
    720575940637742150, 720575940628683063,
]

EXTENDED_METADATA: Dict[int, Dict[str, Any]] = {}


# Master Dictionary of Biological Metadata
BIOLOGICAL_METADATA: Dict[Any, Dict[str, Any]] = {}
BIOLOGICAL_NAME_MAP: Dict[str, int] = {}

# Common biological aliases referencing authoritative 64-bit FlyWire IDs
BIOLOGICAL_ALIASES: Dict[str, int] = {
    # LC4 Visual Looming (Left hemifield)
    "lc4_looming_l": LC4_LEFT[0],
    "lc4_looming_left": LC4_LEFT[0],
    "lc4_left": LC4_LEFT[0],
    "lc4_l": LC4_LEFT[0],
    # LC4 Visual Looming (Right hemifield)
    "lc4_looming_r": LC4_RIGHT[0],
    "lc4_looming_right": LC4_RIGHT[0],
    "lc4_right": LC4_RIGHT[0],
    "lc4_r": LC4_RIGHT[0],
    # Descending Moonwalker halts
    "mdn_left": MDN_1,
    "mdn_right": MDN_2,
    # Forward locomotion drivers
    "p9_odn_left": P9_ODN1_LEFT,
    "p9_odn_right": P9_ODN1_RIGHT,
}


def _register(fid: int, name: str, functional_group: str, hemisphere: str, role: str):
    record = {
        "flywire_id": str(fid),
        "name": name,
        "functional_group": functional_group,
        "hemisphere": hemisphere,
        "role": role,
    }
    BIOLOGICAL_METADATA[fid] = record
    BIOLOGICAL_METADATA[str(fid)] = record
    BIOLOGICAL_NAME_MAP[name.lower()] = fid


def resolve_neuron_name_or_alias(name_or_alias: str) -> Optional[int]:
    """Resolves biological neuron names and common aliases to their exact 64-bit FlyWire ID integer."""
    cleaned = str(name_or_alias).strip().lower()
    if cleaned in BIOLOGICAL_NAME_MAP:
        return BIOLOGICAL_NAME_MAP[cleaned]
    if cleaned in BIOLOGICAL_ALIASES:
        return BIOLOGICAL_ALIASES[cleaned]
    return None


# Register all known neurons
_register(P9_ODN1_LEFT, "P9_oDN1_left", "Descending Motor", "Left", "Forward locomotion descending drive")
_register(P9_ODN1_RIGHT, "P9_oDN1_right", "Descending Motor", "Right", "Forward locomotion descending drive")
_register(P9_LEFT, "P9_left", "Premotor Driver", "Left", "Forward walking initiation interneuron")
_register(P9_RIGHT, "P9_right", "Premotor Driver", "Right", "Forward walking initiation interneuron")

_register(DNA01_LEFT, "DNa01_left", "Descending Motor", "Left", "Asymmetric steering / turning (right bias)")
_register(DNA02_LEFT, "DNa02_left", "Descending Motor", "Left", "Asymmetric steering / turning (right bias)")
_register(DNA01_RIGHT, "DNa01_right", "Descending Motor", "Right", "Asymmetric steering / turning (left bias)")
_register(DNA02_RIGHT, "DNa02_right", "Descending Motor", "Right", "Asymmetric steering / turning (left bias)")

_register(MDN_1, "MDN_1", "Descending Motor", "Bilateral", "Moonwalker backward walking & emergency stop")
_register(MDN_2, "MDN_2", "Descending Motor", "Bilateral", "Moonwalker backward walking & emergency stop")
_register(MDN_3, "MDN_3", "Descending Motor", "Bilateral", "Moonwalker backward walking & emergency stop")
_register(MDN_4, "MDN_4", "Descending Motor", "Bilateral", "Moonwalker backward walking & emergency stop")

_register(GIANT_FIBER_1, "Giant_Fiber_1", "Escape Circuit", "Left", "Fast ballistic escape jump descending command")
_register(GIANT_FIBER_2, "Giant_Fiber_2", "Escape Circuit", "Right", "Fast ballistic escape jump descending command")

_register(MN9_LEFT, "MN9_left", "Feeding Motor", "Left", "Proboscis extension motor neuron (feeding)")
_register(MN9_RIGHT, "MN9_right", "Feeding Motor", "Right", "Proboscis extension motor neuron (feeding)")

_register(ADN1_LEFT, "aDN1_left", "Grooming Motor", "Left", "Antennal grooming behavior command")
_register(ADN1_RIGHT, "aDN1_right", "Grooming Motor", "Right", "Antennal grooming behavior command")

for i, fid in enumerate(LC4_LEFT):
    _register(fid, f"LC4_left_{i+1:02d}", "Visual Looming Sensory", "Left", "Lobula Columellar left visual field expansion detector")

for i, fid in enumerate(LC4_RIGHT):
    _register(fid, f"LC4_right_{i+1:02d}", "Visual Looming Sensory", "Right", "Lobula Columellar right visual field expansion detector")

for i, fid in enumerate(SUGAR_GRNS):
    _register(fid, f"Sugar_GRN_{i+1:02d}", "Gustatory Sensory", "Labellum", "Appetitive sucrose gustatory receptor neuron")

for i, fid in enumerate(BITTER_GRNS):
    _register(fid, f"Bitter_GRN_{i+1:02d}", "Gustatory Sensory", "Labellum", "Aversive bitter/toxic tastant receptor neuron")

for i, fid in enumerate(JO_EV):
    _register(fid, f"JO_EV_{i+1:02d}", "Mechanosensory", "Antenna", "Johnston's Organ vibrational/wind displacement sensory neuron")


def _register_extended(fid: int, name: str, functional_group: str, hemisphere: str, role: str):
    if fid in BIOLOGICAL_METADATA:
        return
    record = {
        "flywire_id": str(fid),
        "name": name,
        "functional_group": functional_group,
        "hemisphere": hemisphere,
        "role": role,
    }
    EXTENDED_METADATA[fid] = record
    BIOLOGICAL_NAME_MAP.setdefault(name.lower(), fid)


for i, fid in enumerate(LC4_ALL_LEFT_EXTRA):
    _register_extended(fid, f"LC4_left_{i+13:02d}", "Visual Looming Sensory", "Left", "Lobula Columellar left visual field expansion detector")

for i, fid in enumerate(LC4_ALL_RIGHT_EXTRA):
    _register_extended(fid, f"LC4_right_{i+13:02d}", "Visual Looming Sensory", "Right", "Lobula Columellar right visual field expansion detector")

for i, fid in enumerate(SUGAR_GRNS_ALL):
    _register_extended(fid, f"Sugar_GRN_{i+1:02d}", "Gustatory Sensory", "Labellum", "Appetitive sucrose gustatory receptor neuron")

for i, fid in enumerate(BITTER_GRNS_ALL):
    _register_extended(fid, f"Bitter_GRN_{i+1:02d}", "Gustatory Sensory", "Labellum", "Aversive bitter/toxic tastant receptor neuron")

for i, fid in enumerate(JO_MECHANOSENSORY_ALL):
    _register_extended(fid, f"JO_Mech_{i+1:02d}", "Mechanosensory", "Antenna", "Johnston's Organ antennal proprioceptive/wind receptor")

for i, fid in enumerate(OR56A_AVERSIVE):
    _register_extended(fid, f"Or56a_{i+1:02d}", "Olfactory Sensory", "Antenna", "Aversive geosmin/hazard olfactory receptor neuron")

for i, fid in enumerate(VISUAL_MOTION_UPSTREAM_LEFT):
    _register_extended(fid, f"OpticMotion_L_{i+1:02d}", "Optic Lobe Motion", "Left", "Presynaptic optic-lobe input to LC4 looming detectors")

for i, fid in enumerate(VISUAL_MOTION_UPSTREAM_RIGHT):
    _register_extended(fid, f"OpticMotion_R_{i+1:02d}", "Optic Lobe Motion", "Right", "Presynaptic optic-lobe input to LC4 looming detectors")

for i, fid in enumerate(VISUAL_APPROACH_PREMOTOR_LEFT):
    _register_extended(fid, f"Premotor_DNa_L_{i+1:02d}", "Premotor Steering", "Left", "Upstream Central Complex / visual input to left DNa01/02")

for i, fid in enumerate(VISUAL_APPROACH_PREMOTOR_RIGHT):
    _register_extended(fid, f"Premotor_DNa_R_{i+1:02d}", "Premotor Steering", "Right", "Upstream Central Complex / visual input to right DNa01/02")

for i, fid in enumerate(APPETITIVE_PAM_PATHWAY):
    _register_extended(fid, f"PAM_Relay_{i+1:02d}", "Appetitive Neuromodulation", "SEZ/MB", "First-order relay downstream of Sugar GRNs")

for i, fid in enumerate(AVERSIVE_PPL1_PATHWAY):
    _register_extended(fid, f"PPL1_Relay_{i+1:02d}", "Aversive Neuromodulation", "SEZ/MB", "First-order relay downstream of Bitter GRNs")


def get_neuron_info(flywire_id: Any, local_index: Optional[int] = None) -> Dict[str, Any]:
    """Retrieve biological metadata for a FlyWire ID, falling back to connectome index."""
    fid_str = str(flywire_id).strip()

    # Attempt numerical parse or alias resolution
    try:
        fid_int = int(fid_str)
    except ValueError:
        resolved = resolve_neuron_name_or_alias(fid_str)
        if resolved is not None:
            fid_int = resolved
            fid_str = str(resolved)
        else:
            fid_int = None

    if fid_int is not None and fid_int in BIOLOGICAL_METADATA:
        info = dict(BIOLOGICAL_METADATA[fid_int])
        info["flywire_id"] = str(info["flywire_id"])
        if local_index is not None:
            info["local_index"] = int(local_index)
        return info

    if fid_int is not None and fid_int in EXTENDED_METADATA:
        info = dict(EXTENDED_METADATA[fid_int])
        info["flywire_id"] = str(info["flywire_id"])
        if local_index is not None:
            info["local_index"] = int(local_index)
        return info

    # Generic connectome intrinsic neuron
    idx_str = f"#{local_index}" if local_index is not None else ""
    return {
        "flywire_id": fid_str,
        "name": f"Neuron_{fid_str}{idx_str}",
        "functional_group": "Connectome Intrinsic Interneuron",
        "hemisphere": "Central Brain",
        "role": "Recurrent sparse LIF connectome integration",
        "local_index": local_index,
    }


def query_neuron_connections(
    local_idx: int,
    weights_csr: Any,
    outgoing_csr: Any,
    i2flyid: Dict[int, int],
    max_top: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
    """Extract presynaptic incoming inputs and postsynaptic outgoing targets from CSR tensors.
    
    Returns:
        (presynaptic_list, postsynaptic_list, total_presynaptic_count, total_postsynaptic_count)
    """
    presynaptic_list: List[Dict[str, Any]] = []
    postsynaptic_list: List[Dict[str, Any]] = []

    if weights_csr is None or outgoing_csr is None:
        return presynaptic_list, postsynaptic_list, 0, 0

    num_rows = int(weights_csr.shape[0])
    if local_idx < 0 or local_idx >= num_rows:
        return presynaptic_list, postsynaptic_list, 0, 0

    with torch.no_grad():
        # 1. Incoming presynaptic connections from weights_csr
        row_ptr_in = weights_csr.crow_indices()
        col_idx_in = weights_csr.col_indices()
        values_in = weights_csr.values()

        start_in = int(row_ptr_in[local_idx].item())
        end_in = int(row_ptr_in[local_idx + 1].item())
        total_pre = end_in - start_in

        if total_pre > 0:
            pre_cols = col_idx_in[start_in:end_in].tolist()
            pre_vals = values_in[start_in:end_in].tolist()
            paired = sorted(zip(pre_cols, pre_vals), key=lambda x: abs(x[1]), reverse=True)[:max_top]
            for pre_c, w in paired:
                pre_fid = i2flyid.get(pre_c, pre_c)
                meta = get_neuron_info(pre_fid, pre_c)
                presynaptic_list.append({
                    "local_index": int(pre_c),
                    "flywire_id": str(pre_fid),
                    "name": meta["name"],
                    "group": meta["functional_group"],
                    "weight": round(float(w), 4),
                })

        # 2. Outgoing postsynaptic connections from outgoing_csr
        row_ptr_out = outgoing_csr.crow_indices()
        col_idx_out = outgoing_csr.col_indices()
        values_out = outgoing_csr.values()

        start_out = int(row_ptr_out[local_idx].item())
        end_out = int(row_ptr_out[local_idx + 1].item())
        total_post = end_out - start_out

        if total_post > 0:
            post_cols = col_idx_out[start_out:end_out].tolist()
            post_vals = values_out[start_out:end_out].tolist()
            paired = sorted(zip(post_cols, post_vals), key=lambda x: abs(x[1]), reverse=True)[:max_top]
            for post_c, w in paired:
                post_fid = i2flyid.get(post_c, post_c)
                meta = get_neuron_info(post_fid, post_c)
                postsynaptic_list.append({
                    "local_index": int(post_c),
                    "flywire_id": str(post_fid),
                    "name": meta["name"],
                    "group": meta["functional_group"],
                    "weight": round(float(w), 4),
                })

    return presynaptic_list, postsynaptic_list, total_pre, total_post
