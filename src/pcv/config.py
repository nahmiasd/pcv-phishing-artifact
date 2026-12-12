"""Central configuration, pinned open-weight extractor specs, and nine-cue PCV taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
KGS_DIR = DATA_DIR / "kgs"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MANIFESTS_DIR = REPO_ROOT / "manifests"
RESULTS_DIR = REPO_ROOT / "results"
LLM_LOGS_DIR = RESULTS_DIR / "llm_logs"
SUMMARIES_DIR = RESULTS_DIR / "summaries"
FIGURES_DIR = REPO_ROOT / "figures"

SEED = 13
EMAIL_MAX_CHARS = 6000


@dataclass(frozen=True)
class ModelSpec:
    short_name: str
    model_id: str
    provider_order: tuple[str, ...]
    default_reasoning: dict
    default_max_tokens: int


# Pinned M=3 open-weight flash-tier extractor ensemble (temperature=0, reasoning OFF / minimal)
ENSEMBLE_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        short_name="hy4",
        model_id="tencent/hy4-flash",
        provider_order=("tencent/fp8",),
        default_reasoning={"enabled": False},
        default_max_tokens=240,
    ),
    ModelSpec(
        short_name="deepseek",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        provider_order=("pearl-research/fp8", "pareto-inference/fp8", "deepinfra/fp8/flex"),
        default_reasoning={"enabled": False},
        default_max_tokens=240,
    ),
    ModelSpec(
        short_name="glm",
        model_id="z-ai/glm-5.3-flash",
        provider_order=("novita/fp8", "streamlake/fp8"),
        default_reasoning={"effort": "minimal"},
        default_max_tokens=1600,
    ),
)

MODEL_NAMES: tuple[str, ...] = tuple(m.short_name for m in ENSEMBLE_MODELS)
MODEL_BY_SHORT: dict[str, ModelSpec] = {m.short_name: m for m in ENSEMBLE_MODELS}

# Nine pure-risk cues across three pillars (0-3 anchored ordinal scale)
PCV_KEYS: tuple[str, ...] = (
    "q1_urgency",
    "q2_authority",
    "q3_coercion_bait",
    "q4_link_risk",
    "q5_identity_mismatch",
    "q6_language_artifact",
    "q7_premise_anomaly",
    "q8_credential_harvest",
    "q9_bypass_secrecy",
)

PILLAR_I_PERSUASION: tuple[str, ...] = ("q1_urgency", "q2_authority", "q3_coercion_bait")
PILLAR_II_SURFACE: tuple[str, ...] = ("q4_link_risk", "q5_identity_mismatch", "q6_language_artifact")
PILLAR_III_PREMISE: tuple[str, ...] = ("q7_premise_anomaly", "q8_credential_harvest", "q9_bypass_secrecy")
