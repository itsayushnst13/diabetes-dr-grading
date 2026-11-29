"""All experiment settings in one place. Values are identical to the M2 baseline and the M3 pre-registration."""
from dataclasses import dataclass

EPOCHS, BATCH_SIZE, LR = 15, 32, 5e-5
SPLIT_SEED, N_VAL = 42, 550
GAMMA = 2.0
GRADES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
HYP_SHA256 = "b72c49b161bac34d9d4e68f7404e396afd56f04405b0e8c43a98c3a0b010a1d6"
M2_BASELINE_QWK = {0: 0.8865, 1: 0.8771, 2: 0.8787}

@dataclass(frozen=True)
class RunConfig:
    name: str
    loss: str
    pp: str
    seeds: tuple

CONFIGS = [
    RunConfig("A0_baseline_bce", "bce", "raw", (0, 1, 2, 3, 4)),
    RunConfig("A1_focal", "focal", "raw", (0, 1, 2, 3, 4)),
    RunConfig("A2_classweighted_bce", "wbce", "raw", (0, 1, 2)),
    RunConfig("A3_focal_bengraham", "focal", "bengraham", (0, 1, 2)),
]
SHORT = {"A0_baseline_bce": "A0 BCE", "A1_focal": "A1 focal", "A2_classweighted_bce": "A2 weighted", "A3_focal_bengraham": "A3 focal+BG"}

def quick(configs, n_seeds=2):
    return [RunConfig(c.name, c.loss, c.pp, c.seeds[:n_seeds]) for c in configs]
