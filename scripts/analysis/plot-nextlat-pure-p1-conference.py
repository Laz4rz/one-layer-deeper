#!/usr/bin/env python3
"""Render the audited NextLat and pure-p1 wide-sweep conference figure suite.

The generator reads only immutable/canonical campaign records.  It fails closed on
source hashes, schemas, coverage, treatment pairing, denominators, and lifecycle
claims before writing figures.  It deliberately keeps endpoints, partitions,
stages, and treatment families separate; no meta-analytic pooling is performed.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

DATE = "20260808"
DEFAULT_FSX_ROOT = Path(os.environ.get("ONE_LAYER_DEEPER_RUNS", "/fsx/mikolaj/runs/one-layer-deeper"))
DEFAULT_OUTPUT = Path(f"docs/experiments/figures/nextlat-pure-p1-wide-sweeps-{DATE}")
DEFAULT_REPO = Path(__file__).resolve().parents[2]

# Okabe-Ito plus neutral ink.
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
GOLD = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"
BLACK = "#202124"
GRAY = "#6B7280"
LIGHT_GRAY = "#D1D5DB"
GRID = "#E5E7EB"
PALE = "#F8FAFC"
DIV_CMAP = LinearSegmentedColormap.from_list("okabe_div", [BLUE, "#F7F7F7", ORANGE])

ROOT_NAMES = {
    "p1": "nextlat-size-lr-e1-20260808T043048Z",
    "p0": "nextlat-p0-size-lr-e1-20260808T050645Z",
    "wide": "nextlat-wide-p1-e1-stage0-20260808T063741Z",
    "minimal_dev": "nextlat-minimal-optimizer-p1-e1-stage1-20260808T113220Z",
    "minimal_confirmation": "nextlat-minimal-optimizer-p1-e1-stage2-confirmation-20260808T114958Z",
    "wave_dev": "nextlat-optimizer-p1-wave2-stage1-soap-excluded-20260808T131000Z",
    "wave_confirmation": "nextlat-optimizer-p1-wave2-stage2-confirmation-20260808T133704Z",
    "soap_failed": "nextlat-optimizer-p1-wave2-stage1-20260808T140500Z",
    "routing": "nextlat-a1-objective-routing-p1-stage1-20260808T150000Z",
    "formulation": "nextlat-formulation-p1-stage1-20260808T170000Z",
    "formulation_fresh": "nextlat-formulation-p1-stage2a-20260808T190000Z",
    "inference": "nextlat-inference-use-development-attempt3-20260808T161500Z",
    "batch_dev": "nextlat-batch-optimizer-interaction-dryrun-20260808T-final",
    "batch_confirmation": "nextlat-batch-optimizer-confirmation-20260808T-final",
    "dlms": "dlms-p1-loopholing-p1-stage0a-20260808T200055Z",
}

# Canonical analysis/result hashes.  Changed or superseded inputs fail closed.
EXPECTED = {
    "repo_nextlat": ("repo", "docs/experiments/nextlat-repository-validation-2026-08-08.json", "0090484ac9435135b159e8984d84657978d2d67a2b0cc11a87774e2a3b1ec1c9"),
    "repo_dlms": ("repo", "docs/experiments/dlms-p1-campaign-repository-validation-2026-08-08.json", "985b7ff2fed43921fc3193774ca83fce5a6cb0ab580b6fad95c902f4befdc45e"),
    "p1_summary": ("p1", "results/campaign-summary.json", "8f4910ee6e2bb7a0f154810393e8d2f67266e76f04bee44b70fb421b8486f20b"),
    "p0_summary": ("p0", "results/campaign-summary.json", "835707c11b50e4b5b0caa124891f3842bf01e0c4a5b494a5e57484d3ce8ec01c"),
    "wide_s1": ("wide", "results/stage1-selection.json", "30e0a0ea9b209b18b38dfb78440660d8f076a967c4b0ccd2bdb55498a60238bf"),
    "wide_s2": ("wide", "results/stage2-selection.json", "1c71fd8b825dae31a50a7ef97746ec6d989f70464c088035f3038ca0adf7e96f"),
    "wide_s3": ("wide", "results/stage3-selection.json", "92bfaaa1cd49a3088143a9595ecd68cdb2758bee4e5389cb12e9bd4ae5c94e60"),
    "minimal_dev": ("minimal_dev", "analysis/stage1-paired-selection.json", "4b6ff027dd587964c580fb111fef3db5c1903bd7ceef4e2f2b777bbc96f663df"),
    "minimal_confirmation": ("minimal_confirmation", "analysis/stage2-confirmation.json", "498da981193c31cf4f93b36bf7bbd1748b984f5314978fb4995d9ef435047940"),
    "wave_dev": ("wave_dev", "analysis/stage1-wave2-paired-selection.json", "2f04759ae25f0cea49cea4792f1386a55f3554095088c6ef622e0cc8b53b9b06"),
    "wave_confirmation": ("wave_confirmation", "analysis/stage2-wave2-confirmation.json", "c8767eaadb2ffdb97d664c30c417e4f22452992106389db25f5e2f7ea7f1241b"),
    "routing": ("routing", "analysis/objective-routing-stage1-selection.json", "f9fcabde357e09eebe3a75f0c35a105f3783302fdf619d77090b3d5979f732f1"),
    "formulation": ("formulation", "analysis/formulation-stage1-selection.json", "0dd172665ff718a9aca108916ec0bcdcea15b1a09e052871d8cd4935306c8a40"),
    "formulation_fresh": ("formulation_fresh", "analysis/formulation-stage2a-selection.json", "64e7dc2b0d4d2957cd1d8c7c7ad5c9bdb0774ab34177b836e39a24f375ef4821"),
    "inference": ("inference", "results/development-selection.json", "2cc576a42afb1e99ca64292b260f38ae9db3e32ae2faf9a15db2ebd9c4dc4884"),
    "batch_dev": ("batch_dev", "analysis/batch-optimizer-selection.json", "6fc8054e45c0878bf06f9d293aec8eb0b9ef2b4662952d0289fa275b1c1b19f6"),
    "batch_confirmation": ("batch_confirmation", "analysis/batch-optimizer-confirmation.json", "e9c5bd4ef6b24081fa789ea4843917f1c8d3af38007aabf3f01a017b0705668b"),
    "dlms_stage0a": ("dlms", "analysis/stage0a-operational-summary.json", "efc8ef954b0562cfbfc82578df4e6c10a4439ddffcc21739118ed20479f8aa54"),
    "dlms_train": ("dlms", "analysis/stage0b-train-only-summary.json", "0ce3ab00e9c1356ea2ef704544181798b9f4c35d0bd1b161f8b3d979f03de3ec"),
    "dlms_dev": ("dlms", "analysis/stage1-development-summary.json", "7ff828da87bd51871c685a7e99ee04ad307b3f2811943ec5ded430b618b0aad0"),
}

# Inputs discovered through pinned summaries are pinned here as well.  Together
# with EXPECTED this is the complete, closed 56-file source manifest.
PINNED_DISCOVERED_HASHES = {
    "p0_campaign_runs": "31139d357545d6dcb9af12d8d37e5f23cc418037562564252643ea5961418e3f",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s101_telemetry": "d65c6ed425e13abfefe8767fc9963a54f07b67315e01526ec7876bb4516755ac",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s101_trace": "26b7374d0f77081fad3421c322d583173d170604bba6b8865cbaf22a483635e3",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s211_telemetry": "2e4f3d02261193e69a13e991e326fae3b81f1c69fd880aff848cdc0b809ed568",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s211_trace": "444bf91c9e14ab4874a3344e6709c19e34b2277bbd2dd62b91c912550f333dcf",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s307_telemetry": "46fb3c375bcc5024dec9bce622c65c98cdb24fb5af2333e4788c60c2a6865de2",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s307_trace": "040fa0b1bc710c2fc28523da873c89426d330e635f8780da25eaac4595ea2e98",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s401_telemetry": "982143c129bce12770126212cf76672388ff7dceb82427998a12aed4dbe6eebc",
    "p0_rep-b2d128h4-lr1em3-nextlat-full-s401_trace": "778bb4c72dc1ca62ec158e18f3d52b92aa3c9ec6f27b2deb723015ab6a92f4e7",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s101_telemetry": "58fe661cca7d55df78e6f1cad596d9e281a40c0b8c8bff623e77401ec115fc60",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s101_trace": "e949b00af690ee47160d1c3b916dc56adbd1c8af0a30284abc8f52858da97d4e",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s211_telemetry": "40fbff1e02a05f1b73407fe1b9e657e190969ffc76d67e7cdb05e1941c5d6eb3",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s211_trace": "e2a10e564bf1f137129820390b91391e36ef6293f03e670de68abcace9c12f4a",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s307_telemetry": "e81681d47709a1ecf98e85fb8c4843220ad7d5458630ea994a1e3519245cf067",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s307_trace": "f5cf74885e28bcc110396fa20f850dae22852130d2b6ff68e3ee56d5389ab42f",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s401_telemetry": "7c4990e58436d87a380b6502966cb8931da5c168cc00264b4b329f5c46c0d564",
    "p0_rep-b2d128h4-lr1em3-nextlat-zero-s401_trace": "dee842c95fba7c9c062a61d0f1b0485f23858b1ddd33a9cdfcdff188f6aa9a31",
    "p1_campaign_runs": "9af496f8f2e278332b22e63cee813151567deb29ab72c377f0d50516d4e48ec2",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s101_telemetry": "c74897e5c7c5762ec43f002fd68a2bc19b493e3c573185a0bb7cadee2cbbb756",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s101_trace": "8aa0d954897f57bd85f835bc70de19bc51b9b415b6e617cdb2d66d7aa0fd1b8c",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s211_telemetry": "0d04f91c66d7659068efd8cd6a7509e01dada02f2846e4bd98252ce3f6e64fc7",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s211_trace": "0ad43613836ba64e6c0ca02d6ca70282cf1c4c846cafa8169fed9c313d8b64b2",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s307_telemetry": "b2164c6c1cab08135e41c38bcad24d510884cba5fa4f77a1a3798ee645fc3122",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s307_trace": "9d1dbbdba51dca571af64d3fcf5eabd0a9997d5b7b19381b640cb8fe35dc3edb",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s401_telemetry": "168929bbc6b3d4b243c1070f0a669d7ad49402244016708c25a01dd88db706fa",
    "p1_rep-b4d512h8-lr3em4-nextlat-full-s401_trace": "cbeab92d67fa10232959fa9e881b7af547873fd3fd1bfe40298b024e24b84c1f",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s101_telemetry": "4c7fcbf8f5e8174ddf59cb7dbbde84ed08b17ff607eead9bf2aa9ba5026fd88f",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s101_trace": "3c88b9783167e40f29c5a79777e18391a2b4d97a8bbe2dadc51824cd2d6fac3c",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s211_telemetry": "c03954b97680ceb811f8e236b925e5b6d0386d6dbe3b74d4fe54ce52f7c72294",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s211_trace": "0584df3fabc1b520d2771a8f288a46fd12cf78363f0d151868a33561dc795369",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s307_telemetry": "f459c585fd23d8e1be2e2f12cc5e99f5a8fd6986930f92f4c3a8fbe54e191d70",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s307_trace": "e21fb588a5b46111bcdd9a9d455be3d0eaba2e1306500fa0e2bb1a535617b09b",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s401_telemetry": "45d0d9c173d6db8d76401c76c130c69062abf39050c9df79551687db4869ac75",
    "p1_rep-b4d512h8-lr3em4-nextlat-zero-s401_trace": "5f77cd36b1e025b238f9e04c3813ef08a5908e44a0f559cd2b383d0e28897d10",
    "wide_s1_evidence": "56dc99fc19a28151346680075197a8cd56ff75727497edeba57bbfd4c4cdc6f2",
    "wide_s2_evidence": "5822aedf862aa38fc2db0d3f339a9b5dbf59376ca7f4fb4c5b020cb6e3ecb1b8",
}
PINNED_HASHES = {key: value[2] for key, value in EXPECTED.items()} | PINNED_DISCOVERED_HASHES
assert len(PINNED_HASHES) == 56

SIZES = ["b2d128h4", "b3d192h6", "b4d256h4", "b4d512h8"]
SIZE_LABELS = ["2×128 / h4", "3×192 / h6", "4×256 / h4", "4×512 / h8"]
LRS = ["3e-4", "1e-3", "3e-3"]
REP_SEEDS = [101, 211, 307, 401]
DLMS_ARCH = ["d2w128h4", "d2w256h4", "d2w512h4", "d4w128h4", "d4w256h4", "d4w512h4"]
DLMS_SYSTEMS = ["b128-a-budget-cosine", "b64-a-budget-cosine", "b64-m-0010", "b64-n-0006"]
INFERENCE_METHODS = ["alternating", "blend-025", "blend-050", "carry-2", "midpoint"]
FIGURE_STEMS = [
    "figure1_endpoint_search_and_attrition", "figure2_objective_fit_and_confirmation",
    "figure3_pure_p1_vs_loopholing", "figure4_inference_and_cross_family",
    "supplementS1_expanded_endpoint_surfaces", "supplementS2_wide_p1_landscape",
    "supplementS3_optimizer_landscape", "supplementS4_routing_formulation_batch",
    "supplementS5_objective_fit_diagnostics", "supplementS6_evidence_contract_provenance",
]
PANEL_TSV_STEMS = [
    "figure1A_selection_attrition", "figure1B_p1_size_lr_screen", "figure1C_p0_size_lr_screen", "figure1D_endpoint_replication",
    "figure2A_p1_objective_fit", "figure2B_p0_objective_fit", "figure2C_development_confirmation", "figure2D_gate_matrix",
    "figure3A_train_only_system_screen", "figure3B_development_delta_surface", "figure3C_raw_paired_deltas", "figure3D_fit_throughput_accuracy_gates",
    "figure4A_inference_speed_quality", "figure4B_mechanism_controls", "figure4C_cross_family_evidence",
    "supplementS1_endpoint_surfaces", "supplementS1_contextual_controls",
    "supplementS2_stage1_landscape", "supplementS2_stage2_cells", "supplementS2_stage3_replication",
    "supplementS3_minimal_optimizer", "supplementS3_wave2_optimizer", "supplementS3_confirmation", "supplementS3_soap_recovery",
    "supplementS4_routing", "supplementS4_formulation_oa", "supplementS4_formulation_fresh", "supplementS4_batch_optimizer",
    "supplementS5_objective_components", "supplementS5_train_output_health", "supplementS5_loss_ratio_exact_delta",
    "supplementS6_evidence_contract", "supplementS6_source_hashes",
]
EXPECTED_OUTPUT_NAMES = (
    {f"{stem}.{extension}" for stem in FIGURE_STEMS for extension in ("pdf", "svg", "png")}
    | {f"{stem}.tsv" for stem in PANEL_TSV_STEMS}
    | {"README.md", "provenance.json", "SHA256SUMS"}
)
assert len(EXPECTED_OUTPUT_NAMES) == 66

CONTRACT_CAVEATS = [
    "NextLat-zero retains the NextLat head and is not plain DLMS.",
    "p0 and p1 are separate endpoint campaigns, not a paired causal contrast.",
    "Initial replication and wide stages reuse the same ID test examples; they are fresh-seed replications, not untouched holdouts.",
    "Development, confirmation, ID, OOD, and repeated-draw evaluation are never pooled.",
    "Minimal Stage 0 and DLMS Stages 0A/0B are operational/train-only, not efficacy evidence.",
    "SOAP partial successes are failure/recovery evidence only and are never efficacy-ranked.",
    "Formulation Stage 2A is fresh-seed development, not confirmation.",
    "DLMS /4,800 and inference /12,800 reuse physical examples; no independent-binomial interpretation is made.",
    "Contextual plain/Loopholing controls are unmatched and remain separate.",
    "No candidate, hosted successor, confirmation successor, or OOD claim was authorized.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsx-root", type=Path, default=DEFAULT_FSX_ROOT)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true", help="validate all sources and assertions without writing")
    parser.add_argument("--force", action="store_true", help="transactionally replace a recognized nonempty output directory")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_tsv(path: Path, expected_fields: Sequence[str] | None = None) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        require(reader.fieldnames is not None, f"missing TSV header: {path}")
        require(len(reader.fieldnames) == len(set(reader.fieldnames)), f"duplicate TSV fields: {path}")
        if expected_fields is not None:
            require(reader.fieldnames == list(expected_fields), f"TSV schema mismatch for {path}: {reader.fieldnames}")
        rows = list(reader)
    require(all(None not in row and all(value is not None for value in row.values()) for row in rows), f"ragged TSV: {path}")
    return rows


def require_keys(record: Any, keys: Sequence[str], where: str) -> None:
    require(isinstance(record, dict), f"{where} is not an object")
    missing = [key for key in keys if key not in record]
    require(not missing, f"{where} missing required fields: {missing}")


def require_finite_number(value: Any, where: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{where} is not numeric")
    result = float(value)
    require(math.isfinite(result), f"{where} is not finite")
    return result


def require_int_text(value: str, where: str) -> int:
    require(value.strip() and str(int(value)) == value.strip(), f"{where} is not an integer")
    return int(value)


def tsv_float_delta(full: dict[str, str], zero: dict[str, str], field: str) -> float:
    return float(full[field]) - float(zero[field])


def json_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if isinstance(value, bool):
        return str(value).lower()
    return value


def write_tsv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None) -> None:
    require(bool(rows), f"refusing empty TSV {path.name}")
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), delimiter="\t", extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_cell(row.get(key, "")) for key in fields})


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.3,
        "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8, "figure.titlesize": 11.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#9CA3AF", "axes.linewidth": 0.7,
        "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "nextlat-pure-p1-wide-sweeps-20260808", "savefig.facecolor": "white",
        "figure.facecolor": "white", "text.color": BLACK, "axes.labelcolor": BLACK,
        "xtick.color": "#374151", "ytick.color": "#374151",
    })


def panel(ax: plt.Axes, label: str, title: str | None = None) -> None:
    """Prefix the existing axes title, avoiding a second overlaid text artist."""
    body = title if title is not None else ax.get_title(loc="left")
    ax.set_title(f"{label}   {body}" if body else label, loc="left", weight="bold", pad=5)


def _wrapped(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False))


def figure_title(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.025, y=0.992, ha="left", va="top", weight="bold")
    fig.text(0.025, 0.958, _wrapped(subtitle, 125), ha="left", va="top", fontsize=7.2, color=GRAY, linespacing=1.15)


def footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.025, 0.008, _wrapped(text, 155), ha="left", va="bottom", fontsize=6.0, color=GRAY, linespacing=1.1)


def _text_name(text: Any) -> str:
    value = text.get_text().replace("\n", " / ")
    return value if len(value) <= 70 else value[:67] + "..."


def validate_figure_artwork(fig: plt.Figure, stem: str) -> None:
    """Fail on sub-6-point text, canvas clipping, or substantial text overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [text for text in fig.findobj(matplotlib.text.Text) if text.get_visible() and text.get_text().strip()]
    too_small = [(_text_name(text), text.get_fontsize()) for text in texts if text.get_fontsize() < 6.0 - 1e-9]
    require(not too_small, f"{stem}: text below 6 pt: {too_small[:5]}")

    canvas = fig.bbox
    out_of_bounds = []
    boxes: list[tuple[Any, Any]] = []
    for text in texts:
        box = text.get_window_extent(renderer=renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        boxes.append((text, box))
        if box.x0 < canvas.x0 + 1.0 or box.y0 < canvas.y0 + 1.0 or box.x1 > canvas.x1 - 1.0 or box.y1 > canvas.y1 - 1.0:
            out_of_bounds.append((_text_name(text), tuple(round(v, 1) for v in box.extents)))
    require(not out_of_bounds, f"{stem}: text outside canvas: {out_of_bounds[:8]}")

    overlaps = []
    for i, (left_text, left) in enumerate(boxes):
        for right_text, right in boxes[i + 1:]:
            width = min(left.x1, right.x1) - max(left.x0, right.x0)
            height = min(left.y1, right.y1) - max(left.y0, right.y0)
            if width <= 1.0 or height <= 1.0 or width * height <= 8.0:
                continue
            # Matplotlib's offset/scientific-notation helper may intentionally
            # sit beside a tick; all authored and ordinary tick text is strict.
            if left_text is getattr(left_text.axes, "offsetText", None) or right_text is getattr(right_text.axes, "offsetText", None):
                continue
            overlaps.append((_text_name(left_text), _text_name(right_text), round(width * height, 1)))
    require(not overlaps, f"{stem}: rendered text overlap: {overlaps[:10]}")


def save_figure(fig: plt.Figure, output: Path, stem: str) -> list[Path]:
    validate_figure_artwork(fig, stem)
    result = []
    for ext in ("pdf", "svg", "png"):
        path = output / f"{stem}.{ext}"
        kwargs: dict[str, Any] = {}
        if ext == "pdf":
            kwargs["metadata"] = {"Creator": "plot-nextlat-pure-p1-conference.py", "CreationDate": None, "ModDate": None}
        elif ext == "svg":
            kwargs["metadata"] = {"Creator": "plot-nextlat-pure-p1-conference.py", "Date": None}
        else:
            kwargs["dpi"] = 400
            kwargs["metadata"] = {"Software": "plot-nextlat-pure-p1-conference.py"}
        fig.savefig(path, **kwargs)
        result.append(path)
    plt.close(fig)
    return result


def mean(values: Iterable[float]) -> float:
    return statistics.mean(list(values))


def symmetric_limit(values: Iterable[float], minimum: float = 1.0) -> float:
    flat = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float).ravel()
    maximum = max([abs(float(x)) for x in flat if np.isfinite(x)] + [minimum])
    return max(minimum, math.ceil(maximum))


def draw_heatmap(ax: plt.Axes, values: np.ndarray, rows: Sequence[str], cols: Sequence[str], title: str,
                 fmt: str = "+.0f", selected: tuple[int, int] | None = None, limit: float | None = None,
                 colorbar: bool = False, annotate: bool = True) -> None:
    finite = values[np.isfinite(values)]
    lim = limit or symmetric_limit(finite, 1.0)
    image = ax.imshow(values, cmap=DIV_CMAP, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, loc="left", weight="bold", pad=5)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if annotate and np.isfinite(values[i, j]):
                value = values[i, j]
                color = "white" if abs(value) > 0.62 * lim else BLACK
                ax.text(j, i, format(value, fmt), ha="center", va="center", fontsize=6.3, color=color)
    if selected is not None:
        i, j = selected
        ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, fill=False, edgecolor=BLACK, linewidth=1.5))
    ax.tick_params(length=0)
    if colorbar:
        cb = ax.figure.colorbar(image, ax=ax, fraction=.035, pad=.025)
        cb.ax.tick_params(labelsize=6)


def draw_raw_delta(ax: plt.Axes, labels: Sequence[str], seed_values: Sequence[Sequence[float]],
                   denominator: int, title: str, color: str = PURPLE, x_label: str = "candidate − control (pp)") -> None:
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=GRAY, linewidth=.8)
    for yi, values in zip(y, seed_values):
        pp = [100.0 * float(v) / denominator for v in values]
        if len(pp) > 1:
            ax.plot([min(pp), max(pp)], [yi, yi], color=LIGHT_GRAY, linewidth=1.2, zorder=1)
        offsets = np.linspace(-.11, .11, len(pp)) if len(pp) > 1 else [0]
        ax.scatter(pp, yi + offsets, s=15, color=color, edgecolor="white", linewidth=.4, zorder=3)
        ax.scatter(mean(pp), yi, s=26, marker="D", facecolor="white", edgecolor=color, linewidth=1.0, zorder=4)
    all_pp=[100.0*float(value)/denominator for values in seed_values for value in values]
    maximum=max([abs(value) for value in all_pp]+[1.0])
    step=1.0 if maximum<=4 else (2.0 if maximum<=8 else (5.0 if maximum<=20 else 10.0))
    tick_limit=step*math.ceil(maximum/step)
    ax.set_xlim(-tick_limit-.4*step,tick_limit+.4*step)
    ax.set_xticks(np.arange(-tick_limit,tick_limit+.5*step,step))
    ax.set_yticks(y, labels)
    ax.set_ylim(-.7, len(labels) - .3)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(x_label)
    ax.set_title(title, loc="left", weight="bold", pad=5)


class Sources:
    def __init__(self, fsx_root: Path, repo_root: Path):
        self.fsx_root = fsx_root.resolve()
        self.repo_root = repo_root.resolve()
        self.roots = {key: self.fsx_root / value for key, value in ROOT_NAMES.items()}
        self.paths: dict[str, Path] = {}
        self.hashes: dict[str, str] = {}
        self.data: dict[str, Any] = {}

    def resolve(self, root_key: str, relative: str) -> Path:
        return (self.repo_root / relative) if root_key == "repo" else (self.roots[root_key] / relative)

    def load_verified(self) -> None:
        for key, (root_key, relative, expected) in EXPECTED.items():
            require(PINNED_HASHES[key] == expected, f"inconsistent static manifest entry: {key}")
            path = self.resolve(root_key, relative)
            require(path.is_file(), f"missing canonical input: {path}")
            actual = sha256(path)
            require(actual == expected, f"hash mismatch for {key}: expected {expected}, got {actual}")
            self.paths[key], self.hashes[key], self.data[key] = path, actual, load_json(path)
        require(self.data["repo_nextlat"].get("schema_version") == 5, "NextLat validation schema != 5")
        require(self.data["repo_dlms"].get("schema_version") == 1, "DLMS validation schema != 1")
        require(self.data["repo_dlms"].get("status") == "passed-commit-ready", "DLMS validation not passed")

    def add_verified_internal(self, key: str, path: Path, expected: str) -> Any:
        require(key in PINNED_HASHES, f"unmanifested input key: {key}")
        pinned = PINNED_HASHES[key]
        require(expected == pinned, f"dynamic manifest disagrees with pinned hash for {key}: {expected} != {pinned}")
        require(path.is_file(), f"missing input {path}")
        actual = sha256(path)
        require(actual == pinned, f"internal hash mismatch for {path}: expected {pinned}, got {actual}")
        self.paths[key], self.hashes[key] = path, actual
        value = load_json(path)
        self.data[key] = value
        return value

    def add_recorded(self, key: str, path: Path) -> None:
        require(key in PINNED_HASHES, f"unmanifested input key: {key}")
        require(path.is_file(), f"missing input {path}")
        actual = sha256(path)
        require(actual == PINNED_HASHES[key], f"hash mismatch for {key}: expected {PINNED_HASHES[key]}, got {actual}")
        self.paths[key], self.hashes[key] = path, actual

    def assert_complete_manifest(self) -> None:
        require(set(self.paths) == set(PINNED_HASHES), f"consumed input manifest mismatch: missing={set(PINNED_HASHES)-set(self.paths)}, extra={set(self.paths)-set(PINNED_HASHES)}")
        require(all(self.hashes[key] == PINNED_HASHES[key] for key in self.paths), "not every consumed input matched its pin")


RUN_TSV_FIELDS = [
    "run_id", "role", "pair_id", "seed", "variant", "size_id", "learning_rate", "status", "diverged",
    "test_public_exact", "ood_public_exact", "train_public_exact", "steps", "examples_per_second",
    "peak_process_memory_mib", "model_state_elements", "diffusion_endpoint", "latent_endpoint",
    "decoder_kl_endpoint", "latent_cosine_endpoint", "top1_agreement_endpoint", "test_syntax_valid_rate",
    "test_length_match_rate", "source_sha256", "manifest_sha256",
]
RUN_FLOAT_FIELDS = [
    "test_public_exact", "ood_public_exact", "train_public_exact", "examples_per_second", "peak_process_memory_mib",
    "diffusion_endpoint", "latent_endpoint", "decoder_kl_endpoint", "latent_cosine_endpoint",
    "top1_agreement_endpoint", "test_syntax_valid_rate", "test_length_match_rate",
]
TRACE_FIELDS = ["step", "diffusion_loss", "latent_loss", "decoder_kl_loss", "total_loss"]


def endpoint_data(src: Sources) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    screen: list[dict[str, Any]] = []
    reps: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for endpoint, key in (("p1", "p1_summary"), ("p0", "p0_summary")):
        summary = src.data[key]
        require_keys(summary, ["campaign", "operational_status", "screen_pairs", "fresh_replication_pairs", "selection", "contextual_controls", "provenance"], f"{endpoint} summary")
        require(isinstance(summary["campaign"], str) and summary["campaign"] == ROOT_NAMES[endpoint] and isinstance(summary["provenance"], dict), f"{endpoint} summary object schema")
        require(summary.get("operational_status") == "passed", f"{endpoint} campaign not passed")
        require(len(summary.get("screen_pairs", [])) == 12, f"{endpoint} screen pair coverage != 12")
        require(len(summary.get("fresh_replication_pairs", [])) == 4, f"{endpoint} replication pair coverage != 4")
        require([int(x["seed"]) for x in summary["fresh_replication_pairs"]] == REP_SEEDS, f"{endpoint} replication seeds")
        run_path = src.roots[endpoint] / "results/campaign-runs.tsv"
        src.add_recorded(f"{endpoint}_campaign_runs", run_path)
        run_rows = read_tsv(run_path, RUN_TSV_FIELDS)
        require(len(run_rows) == 34, f"{endpoint} campaign run coverage != 34")
        require(len({row["run_id"] for row in run_rows}) == len(run_rows), f"duplicate {endpoint} run_id")
        require({row["role"] for row in run_rows} == {"screen", "replication", "control"}, f"{endpoint} run roles")
        require({row["variant"] for row in run_rows if row["role"] != "control"} == {"nextlat-full", "nextlat-zero"}, f"{endpoint} treatment identities")
        for row_index, row in enumerate(run_rows):
            where = f"{endpoint} campaign-runs row {row_index + 2}"
            require_int_text(row["seed"], where + " seed")
            require_int_text(row["status"], where + " status")
            require_int_text(row["steps"], where + " steps")
            require_int_text(row["model_state_elements"], where + " model_state_elements")
            require(row["diverged"] in {"True", "False"}, where + " diverged type")
            for field in RUN_FLOAT_FIELDS:
                require(row[field] != "" or row["role"] == "control", f"{where} missing {field}")
                if row[field] != "":
                    require(math.isfinite(float(row[field])), f"{where} nonfinite {field}")
            require(len(row["source_sha256"]) == len(row["manifest_sha256"]) == 64, f"{where} malformed hashes")
        screen_runs = [r for r in run_rows if r["role"] == "screen"]
        replication_runs = [r for r in run_rows if r["role"] == "replication"]
        require(len(screen_runs) == 24 and len(replication_runs) == 8, f"{endpoint} screen/replication run coverage")
        index: dict[tuple[str, str], dict[str, str]] = {}
        for row in screen_runs:
            k = (row["pair_id"], row["variant"])
            require(k not in index, f"duplicate {endpoint} screen treatment {k}")
            index[k] = row
        summary_screen_ids = [pair["pair_id"] for pair in summary["screen_pairs"]]
        require(len(set(summary_screen_ids)) == 12, f"duplicate {endpoint} summary screen pair")
        require(set(index) == {(pair_id, variant) for pair_id in summary_screen_ids for variant in ("nextlat-full", "nextlat-zero")}, f"{endpoint} screen treatment coverage/identity")
        for pair in summary["screen_pairs"]:
            require_keys(pair, ["pair_id", "size_id", "learning_rate", "id_test_full_public_correct", "id_test_zero_public_correct", "id_test_delta_public_correct", "id_test_delta_loss"], f"{endpoint} screen pair")
            pair_id = pair["pair_id"]
            full = index[(pair_id, "nextlat-full")]
            zero = index[(pair_id, "nextlat-zero")]
            require(full["pair_id"] == zero["pair_id"] == pair_id, f"screen pair identity {endpoint} {pair_id}")
            require(full["size_id"] == zero["size_id"] == pair["size_id"] and full["learning_rate"] == zero["learning_rate"] == pair["learning_rate"], f"screen factor identity {endpoint} {pair_id}")
            require(int(full["seed"]) == int(zero["seed"]) == 74, f"unpaired screen {endpoint} {pair_id}")
            require(int(pair["id_test_full_public_correct"] - pair["id_test_zero_public_correct"]) == int(pair["id_test_delta_public_correct"]), "screen count arithmetic")
            screen.append({
                "endpoint": endpoint, "pair_id": pair_id, "size_id": pair["size_id"],
                "learning_rate": pair["learning_rate"], "seed": 74,
                "id_full_correct": int(pair["id_test_full_public_correct"]),
                "id_zero_correct": int(pair["id_test_zero_public_correct"]),
                "id_correct_delta": int(pair["id_test_delta_public_correct"]), "id_denominator": 150,
                "train_accuracy_delta": tsv_float_delta(full, zero, "train_public_exact"), "train_denominator": 600,
                "ood_accuracy_delta": tsv_float_delta(full, zero, "ood_public_exact"), "ood_denominator": 100,
                "id_token_loss_delta": float(pair["id_test_delta_loss"]),
                "syntax_rate_delta": tsv_float_delta(full, zero, "test_syntax_valid_rate"),
                "length_match_rate_delta": tsv_float_delta(full, zero, "test_length_match_rate"),
                "diffusion_endpoint_delta": tsv_float_delta(full, zero, "diffusion_endpoint"),
                "selected": pair_id == summary["selection"]["selected_pair"]["pair_id"],
            })
        rep_index = {row["run_id"]: row for row in replication_runs}
        require(len(rep_index) == 8, f"{endpoint} replication run uniqueness")
        summary_rep_ids = {run_id for pair in summary["fresh_replication_pairs"] for run_id in (pair["full_run_id"], pair["zero_run_id"])}
        require(set(rep_index) == summary_rep_ids, f"{endpoint} replication run identity coverage")
        for pair in summary["fresh_replication_pairs"]:
            require_keys(pair, ["seed", "full_run_id", "zero_run_id", "strict"], f"{endpoint} replication pair")
            seed = int(pair["seed"])
            for variant_name, run_id in (("nextlat-full", pair["full_run_id"]), ("nextlat-zero", pair["zero_run_id"])):
                run_row = rep_index[run_id]
                require(run_row["variant"] == variant_name and int(run_row["seed"]) == seed, f"{endpoint} replication treatment identity {run_id}")
                require(run_row["role"] == "replication", f"{endpoint} replication role identity {run_id}")
            for split, denominator in (("train", 600), ("test", 150), ("ood", 100)):
                metric = pair["strict"][split]
                full = int(metric["full_public_correct"])
                zero = int(metric["zero_public_correct"])
                require(abs(metric["delta_public_exact_accuracy"] - (full-zero)/denominator) < 1e-12, "replication count/accuracy mismatch")
                reps.append({"endpoint": endpoint, "seed": seed, "split": split, "denominator": denominator,
                             "full_correct": full, "zero_correct": zero, "correct_delta": full-zero,
                             "full_accuracy": full/denominator, "zero_accuracy": zero/denominator,
                             "syntax_rate_delta": metric["full_syntax_valid_rate"]-metric["zero_syntax_valid_rate"],
                             "length_match_rate_delta": metric["full_length_match_rate"]-metric["zero_length_match_rate"],
                             "full_run_id": pair["full_run_id"], "zero_run_id": pair["zero_run_id"]})
            for variant, run_id in (("full", pair["full_run_id"]), ("zero", pair["zero_run_id"])):
                telemetry_path = src.roots[endpoint] / "telemetry/runs" / f"{run_id}.json"
                src.add_recorded(f"{endpoint}_{run_id}_telemetry", telemetry_path)
                telemetry = load_json(telemetry_path)
                require_keys(telemetry, ["run_id", "role", "seed", "variant", "completed_objective_calls", "component_trace", "component_trace_sha256", "official_result", "source_sha256", "manifest_sha256"], f"telemetry {run_id}")
                expected_variant = f"nextlat-{variant}"
                require(telemetry["run_id"] == run_id and telemetry["role"] == "replication", f"telemetry run/role identity {run_id}")
                require(int(telemetry["seed"]) == seed and telemetry["variant"] == expected_variant, f"telemetry seed/treatment identity {run_id}")
                final_step = int(telemetry["completed_objective_calls"])
                require(final_step > 0, f"telemetry completed calls {run_id}")
                trace_path = src.roots[endpoint] / "telemetry/components" / f"{run_id}.jsonl"
                trace_key = f"{endpoint}_{run_id}_trace"
                src.add_recorded(trace_key, trace_path)
                require(src.hashes[trace_key] == telemetry["component_trace_sha256"], f"component trace hash mismatch {run_id}")
                require(Path(telemetry["component_trace"]).name == trace_path.name, f"component trace path identity {run_id}")
                component_rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                for row_index, row in enumerate(component_rows):
                    require_keys(row, TRACE_FIELDS, f"trace {run_id} row {row_index + 1}")
                    require(isinstance(row["step"], int) and row["step"] > 0, f"trace step type {run_id}")
                    for field in TRACE_FIELDS[1:]:
                        require_finite_number(row[field], f"trace {run_id} {field}")
                require(component_rows and all(component_rows[i]["step"] < component_rows[i+1]["step"] for i in range(len(component_rows)-1)), f"nonmonotone trace {run_id}")
                require(component_rows[-1]["step"] <= final_step, f"trace exceeds completed calls {run_id}")
                for row in component_rows:
                    traces.append({"endpoint": endpoint, "seed": seed, "variant": variant, "run_id": run_id,
                                   "trace_type": "objective", "step": int(row["step"]), "normalized_step": int(row["step"])/final_step,
                                   "diffusion_loss": float(row["diffusion_loss"]), "latent_loss": float(row["latent_loss"]),
                                   "decoder_kl_loss": float(row["decoder_kl_loss"]), "total_loss": float(row["total_loss"]),
                                   "exact_accuracy": ""})
                require_keys(telemetry["official_result"], ["structured_metrics", "score", "seeds"], f"official result {run_id}")
                metrics = telemetry["official_result"]["structured_metrics"]
                require(isinstance(metrics, list), f"official metrics type {run_id}")
                for metric_index, metric in enumerate(metrics):
                    require_keys(metric, ["type"], f"official metric {run_id} row {metric_index}")
                    require(isinstance(metric["type"], str), f"official metric type {run_id}")
                    if metric["type"] == "train":
                        require_keys(metric, ["step", "loss", "exact_accuracy", "seed"], f"official train metric {run_id} row {metric_index}")
                        require(isinstance(metric["step"], int) and int(metric["seed"]) == seed, f"official train step/seed type {run_id}")
                        require_finite_number(metric["loss"], f"official metric loss {run_id}")
                        require_finite_number(metric["exact_accuracy"], f"official metric exact {run_id}")
                train_metrics = [m for m in metrics if m.get("type") == "train"]
                require(train_metrics, f"missing official train metrics {run_id}")
                require(len({int(m["step"]) for m in train_metrics}) == len(train_metrics), f"duplicate official train step {run_id}")
                last_step = max(int(m["step"]) for m in train_metrics)
                for row in train_metrics:
                    traces.append({"endpoint": endpoint, "seed": seed, "variant": variant, "run_id": run_id,
                                   "trace_type": "official_train", "step": int(row["step"]), "normalized_step": int(row["step"])/last_step,
                                   "diffusion_loss": "", "latent_loss": "", "decoder_kl_loss": "", "total_loss": float(row["loss"]),
                                   "exact_accuracy": float(row["exact_accuracy"])})
        for item in summary.get("contextual_controls", []):
            strict = item["strict_train_test_ood"]
            controls.append({"endpoint": endpoint, "run_id": item["run_id"], "role": item["role"] if "role" in item else item["run_id"],
                             "seed": 74, "train_correct": strict["train"]["public_correct_examples"],
                             "id_correct": strict["test"]["public_correct_examples"], "ood_correct": strict["ood"]["public_correct_examples"],
                             "matched_to_nextlat": False})
    require(len(screen) == 24 and len(reps) == 2*4*3, "endpoint extracted coverage")
    require(len(controls) == 4, "contextual control coverage")
    return screen, reps, traces, controls


def extended_data(src: Sources) -> dict[str, Any]:
    wide1 = src.data["wide_s1"]
    wide2 = src.data["wide_s2"]
    wide3 = src.data["wide_s3"]
    w1ev = src.add_verified_internal("wide_s1_evidence", src.roots["wide"] / "results/stage1-id-redacted-evidence.json", wide1["id_redacted_evidence_sha256"])
    w2ev = src.add_verified_internal("wide_s2_evidence", src.roots["wide"] / "results/stage2-id-redacted-evidence.json", wide2["id_redacted_evidence_sha256"])
    require_keys(w1ev, ["pair_coverage", "pairs"], "wide stage1 evidence")
    require_keys(w2ev, ["cell_count", "cells"], "wide stage2 evidence")
    require(w1ev.get("pair_coverage") == "72/72" and len(w1ev.get("pairs", [])) == 72, "wide stage1 coverage")
    require(w2ev.get("cell_count") == 24 and len(w2ev.get("cells", [])) == 24, "wide stage2 coverage")
    stage1_keys = ["pair_id", "panel", "size_id", "level_id", "seed", "test_full_public_correct", "test_zero_public_correct", "test_public_correct_delta", "test_loss_delta", "eligible"]
    stage1_identity = []
    for index, pair in enumerate(w1ev["pairs"]):
        require_keys(pair, stage1_keys, f"wide stage1 pair {index}")
        require(pair["panel"] in {"weight", "system", "remedy", "repeat"}, f"wide stage1 panel {index}")
        require(pair["size_id"] in {"M", "D", "L"} and int(pair["seed"]) == 509, f"wide stage1 size/seed {index}")
        require(int(pair["test_full_public_correct"]) - int(pair["test_zero_public_correct"]) == int(pair["test_public_correct_delta"]), f"wide stage1 count arithmetic {index}")
        stage1_identity.append((pair["pair_id"], pair["seed"]))
    require(len(set(stage1_identity)) == 72, "wide stage1 pair/seed uniqueness")
    require({panel: sum(pair["panel"] == panel for pair in w1ev["pairs"]) for panel in ("weight", "system", "remedy", "repeat")} == {"weight": 24, "system": 30, "remedy": 15, "repeat": 3}, "wide stage1 panel coverage")

    stage2_ids = []
    for cell_index, cell in enumerate(w2ev["cells"]):
        require_keys(cell, ["pair_id", "size_id", "weight_id", "system_id", "remedy_id", "seed_pairs", "aggregate_public_correct_delta", "positive_strict_id_seeds", "eligible"], f"wide stage2 cell {cell_index}")
        require(cell["size_id"] in {"M", "D", "L"}, f"wide stage2 size identity {cell_index}")
        require(len(cell["seed_pairs"]) == 2 and {int(pair["seed"]) for pair in cell["seed_pairs"]} == {521, 523}, f"wide stage2 pairing {cell_index}")
        for pair in cell["seed_pairs"]:
            require_keys(pair, stage1_keys[:-1] + ["weight_id", "system_id", "remedy_id"], f"wide stage2 seed pair {cell_index}")
            require(pair["pair_id"] == cell["pair_id"] and pair["size_id"] == cell["size_id"], f"wide stage2 endpoint identity {cell_index}")
            require(pair["level_id"] == f"{cell['weight_id']}+{cell['system_id']}+{cell['remedy_id']}", f"wide stage2 factor identity {cell_index}")
            require(int(pair["test_full_public_correct"]) - int(pair["test_zero_public_correct"]) == int(pair["test_public_correct_delta"]), f"wide stage2 count arithmetic {cell_index}")
        require(sum(int(pair["test_public_correct_delta"]) for pair in cell["seed_pairs"]) == int(cell["aggregate_public_correct_delta"]), f"wide stage2 aggregate arithmetic {cell_index}")
        stage2_ids.append(cell["pair_id"])
    require(len(set(stage2_ids)) == 24, "wide stage2 cell uniqueness")
    require_keys(wide3, ["seed_pairs", "status", "aggregate_public_correct_delta", "promotion_gates"], "wide stage3 selection")
    require(len(wide3.get("seed_pairs", [])) == 4 and {int(x["seed"]) for x in wide3["seed_pairs"]} == {541,547,557,563}, "wide stage3 pairing")
    require(len({int(pair["seed"]) for pair in wide3["seed_pairs"]}) == 4, "wide stage3 seed uniqueness")
    for index, pair in enumerate(wide3["seed_pairs"]):
        require_keys(pair, ["seed", "pair_id", "panel", "size_id", "level_id", "test_full_public_correct", "test_zero_public_correct", "test_public_correct_delta", "test_loss_delta"], f"wide stage3 pair {index}")
        require(pair["pair_id"] == "final-l-wk10-s9-r2" and pair["panel"] == "final" and pair["size_id"] == "L" and pair["level_id"] == "WK10+S9+R2", f"wide stage3 treatment/factor identity {index}")
        require(int(pair["test_full_public_correct"]) - int(pair["test_zero_public_correct"]) == int(pair["test_public_correct_delta"]), f"wide stage3 arithmetic {index}")
    require(sum(int(pair["test_public_correct_delta"]) for pair in wide3["seed_pairs"]) == int(wide3["aggregate_public_correct_delta"]), "wide stage3 aggregate arithmetic")

    require(wide3.get("status") == "no-candidate", "wide candidate unexpectedly authorized")

    minimal_dev = src.data["minimal_dev"]
    minimal_conf = src.data["minimal_confirmation"]
    wave_dev = src.data["wave_dev"]
    wave_conf = src.data["wave_confirmation"]
    routing = src.data["routing"]
    formulation = src.data["formulation"]
    formulation_fresh = src.data["formulation_fresh"]
    batch_dev = src.data["batch_dev"]
    batch_conf = src.data["batch_confirmation"]
    schema_records = [minimal_dev, minimal_conf, wave_dev, wave_conf, routing, formulation, formulation_fresh, batch_dev, batch_conf]
    require(all(isinstance(x, dict) and x.get("schema_version") == 1 for x in schema_records), "extended analysis schema coverage")
    identity_sets = [
        (minimal_dev["configuration_decisions"], "config_id", "minimal development"),
        (wave_dev["cell_decisions"], "cell_id", "wave development"),
        (wave_conf["cell_decisions"], "cell_id", "wave confirmation"),
        (routing["method_decisions"], "method_id", "routing"),
        (formulation["formulation_decisions"], "formulation_id", "formulation OA"),
        (formulation_fresh["formulation_decisions"], "formulation_id", "formulation fresh"),
        (batch_dev["cell_decisions"], "cell_id", "batch development"),
    ]
    for records, id_key, name in identity_sets:
        require(all(isinstance(record.get(id_key), str) and record[id_key] for record in records), f"{name} identifier schema")
        require(len({record[id_key] for record in records}) == len(records), f"{name} identifier uniqueness")
    require(formulation.get("pair_coverage") == "37/37" and formulation.get("task_coverage") == "74/74", "formulation OA + anchor pair coverage")
    require(int(formulation["legacy_anchor"]["seed"]) == 821, "formulation legacy anchor seed")
    checks = [
        (minimal_dev["configuration_decisions"], 4, 2, {613,617}, "minimal dev"),
        (minimal_conf["seed_pairs"], 4, 1, {619,631,641,643}, "minimal confirmation"),
        (wave_dev["cell_decisions"], 18, 2, {757,761}, "wave dev"),
        (wave_conf["cell_decisions"], 2, 4, {769,773,787,797}, "wave confirmation"),
        (routing["method_decisions"], 7, 2, {809,811}, "routing"),
        (formulation["formulation_decisions"], 36, 1, {821}, "formulation"),
        (formulation_fresh["formulation_decisions"], 6, 2, {827,829}, "formulation fresh"),
        (batch_dev["cell_decisions"], 36, 2, {881,883}, "batch dev"),
        (batch_conf["seed_pairs"], 4, 1, {887,907,911,919}, "batch confirmation"),
    ]
    for records, expected_n, seeds_each, expected_seeds, name in checks:
        require(len(records) == expected_n, f"{name} record coverage")
        if records and "seed_pairs" in records[0]:
            require(all(len(x["seed_pairs"]) == seeds_each and {int(s["seed"]) for s in x["seed_pairs"]} == expected_seeds for x in records), f"{name} pair coverage")
        elif records and "metrics" in records[0] and "per_seed" in records[0]["metrics"]:
            require(all(len(x["metrics"]["per_seed"]) == seeds_each and {int(s) for s in x["metrics"]["per_seed"]} == expected_seeds for x in records), f"{name} per-seed coverage")
        elif records and "metrics" in records[0] and "seed" in records[0]["metrics"]:
            require(all(int(x["metrics"]["seed"]) in expected_seeds for x in records), f"{name} embedded seed coverage")
        elif seeds_each == 1:
            require({int(x["seed"]) for x in records} == expected_seeds, f"{name} seed coverage")
    paired_attestations = []
    for decision_set in (minimal_dev["configuration_decisions"], wave_dev["cell_decisions"], wave_conf["cell_decisions"], routing["method_decisions"], batch_dev["cell_decisions"]):
        paired_attestations.extend(pair for decision in decision_set for pair in decision["seed_pairs"])
    paired_attestations.extend(minimal_conf["seed_pairs"])
    paired_attestations.extend(batch_conf["seed_pairs"])
    paired_attestations.extend(decision["metrics"] for decision in formulation["formulation_decisions"])
    paired_attestations.append(formulation["legacy_anchor"])
    paired_attestations.extend(pair for decision in formulation_fresh["formulation_decisions"] for pair in decision["metrics"]["per_seed"].values())
    require(len(paired_attestations) == 195, f"extended paired attestation coverage != 195: {len(paired_attestations)}")
    require(all(isinstance(pair.get("pair_contract_attestation"), dict) and pair["pair_contract_attestation"] and all(isinstance(value, bool) and value for value in pair["pair_contract_attestation"].values()) for pair in paired_attestations), "extended pair contract attestation failed")
    require(minimal_conf["confirmation_status"] == "fail", "minimal confirmation changed")
    require(wave_conf["confirmation_status"] == "none-passed", "wave confirmation changed")
    require(routing["selection_status"] == "stop", "routing decision changed")
    require(formulation_fresh["selection_status"] == "stop", "formulation decision changed")
    require(batch_conf["confirmation_status"] == "stopped-failed-gates", "batch confirmation changed")

    soap = src.data["repo_nextlat"]["extended_search_audit"]["campaigns"][1]
    require(soap["id"] == "wave2-optimizer" and "all six Stage-1 full treatments became nonfinite" in soap["soap_recovery"], "SOAP recovery evidence missing")
    routing_audit = src.data["repo_nextlat"]["extended_search_audit"]["campaigns"][2]
    require("M6 fit ratio 0.744465" in routing_audit["remediated_fit_gate"], "routing remediation missing")
    return {"wide1": w1ev["pairs"], "wide2": w2ev["cells"], "wide3": wide3,
            "minimal_dev": minimal_dev, "minimal_conf": minimal_conf, "wave_dev": wave_dev, "wave_conf": wave_conf,
            "routing": routing, "routing_audit": routing_audit, "formulation": formulation,
            "formulation_fresh": formulation_fresh, "batch_dev": batch_dev, "batch_conf": batch_conf,
            "soap_recovery": soap["soap_recovery"]}


def dlms_data(src: Sources) -> dict[str, Any]:
    calibration = src.data["dlms_stage0a"]
    train = src.data["dlms_train"]
    dev = src.data["dlms_dev"]
    require_keys(calibration, ["schema_version", "task_coverage", "runs", "pairs"], "DLMS calibration")
    require_keys(train, ["schema_version", "task_coverage", "runs", "systems", "selected_systems", "pairs"], "DLMS train screen")
    require_keys(dev, ["schema_version", "operational_summary", "runs", "accuracy_surface", "cell_gate_results", "paired_seed_comparisons", "selection", "lifecycle"], "DLMS development")
    require(calibration.get("schema_version") == train.get("schema_version") == dev.get("schema_version") == 1, "DLMS analysis schemas")
    require(calibration.get("task_coverage") == "16/16" and len(calibration.get("runs", [])) == 16 and len(calibration.get("pairs", [])) == 8, "DLMS Stage0A coverage")
    require({int(x["seed"]) for x in calibration["pairs"]} == {1009,1013} and all(x["shared_initialization_sha256"] for x in calibration["pairs"]), "DLMS Stage0A pairing")
    require(train.get("task_coverage") == "96/96" and len(train.get("runs", [])) == 96, "DLMS Stage0B coverage")
    require(len({run["run_id"] for run in train["runs"]}) == 96, "DLMS Stage0B run uniqueness")
    require({run["method"] for run in train["runs"]} == {"plain", "loopholing"} and {int(run["seed"]) for run in train["runs"]} == {1019, 1021}, "DLMS Stage0B treatment/seed identities")
    require(len(train.get("systems", [])) == 24 and len(train.get("selected_systems", [])) == 4, "DLMS Stage0B systems")
    require(len(train.get("pairs", [])) == 48 and {int(x["seed"]) for x in train["pairs"]} == {1019,1021} and all(x["shared_initialization_sha256"] for x in train["pairs"]), "DLMS Stage0B pairing")
    require(dev["operational_summary"]["runs_passed"] == 96 and len(dev.get("runs", [])) == 96, "DLMS Stage1 coverage")
    require(len({run["run_id"] for run in dev["runs"]}) == 96, "DLMS Stage1 run uniqueness")
    require({run["method"] for run in dev["runs"]} == {"plain", "loopholing"} and {int(run["seed"]) for run in dev["runs"]} == {1031, 1033}, "DLMS Stage1 treatment/seed identities")
    require(len(dev.get("accuracy_surface", [])) == 48 and len(dev.get("cell_gate_results", [])) == 24, "DLMS surfaces")
    require(len(dev.get("paired_seed_comparisons", [])) == 48, "DLMS pair coverage")
    keys = {(x["cell_id"], int(x["seed"])) for x in dev["paired_seed_comparisons"]}
    require(len(keys) == 48 and {seed for _, seed in keys} == {1031,1033}, "DLMS pair uniqueness")
    require(all(int(x["common_training_draw_prefix_calls"]) == 32 for x in dev["paired_seed_comparisons"]), "DLMS Stage1 common-draw pairing")
    methods = {(x["cell_id"], x["method"]) for x in dev["accuracy_surface"]}
    require(len(methods) == 48 and {m for _, m in methods} == {"plain", "loopholing"}, "DLMS method matching")
    require(dev["selection"]["advanced_cell_count"] == 0 and not dev["lifecycle"]["automatic_successor"], "DLMS successor unexpectedly authorized")
    plain = sum(int(x["aggregate_correct_of_200"]) for x in dev["accuracy_surface"] if x["method"] == "plain")
    loop = sum(int(x["aggregate_correct_of_200"]) for x in dev["accuracy_surface"] if x["method"] == "loopholing")
    require((plain, loop) == (149, 97), f"DLMS aggregate changed: {(plain, loop)}")
    return {"calibration": calibration, "train": train, "dev": dev}


def inference_data(src: Sources) -> dict[str, Any]:
    data = src.data["inference"]
    require(data.get("status") == "no_candidate" and data.get("selected") is None, "inference decision changed")
    require(data["coverage"] == {"checkpoints": 8, "draws_each": 16, "families": {"direct-latent-kl": 4, "wide-kl-r2": 4}}, "inference coverage")
    require(data["baseline"]["totals"]["strict_correct"] == 201 and data["baseline"]["totals"]["example_count"] == 12800, "inference baseline")
    expected = {"alternating": -3, "blend-025": -4, "blend-050": -11, "carry-2": -19, "midpoint": 2}
    for method, delta in expected.items():
        require(data["methods"][method]["strict_correct_delta"] == delta, f"inference delta {method}")
        require(len(data["methods"][method]["checkpoint_deltas"]) == 8, f"inference checkpoint coverage {method}")
    require(sum(bool(x["passed"]) for x in data["mechanism"]["checkpoints"]) == 2, "mechanism pass count")
    return data


def export_panel(out: Path, name: str, rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None) -> Path:
    path = out / f"{name}.tsv"
    write_tsv(path, rows, fields)
    return path


def endpoint_screen_matrix(screen: list[dict[str, Any]], endpoint: str, field: str, scale: float = 1.0) -> np.ndarray:
    lookup = {(r["size_id"], r["learning_rate"]): float(r[field])*scale for r in screen if r["endpoint"] == endpoint}
    require(set(lookup) == {(s, lr) for s in SIZES for lr in LRS}, f"screen matrix coverage {endpoint} {field}")
    return np.array([[lookup[(s, lr)] for lr in LRS] for s in SIZES])


def figure1(out: Path, screen: list[dict[str, Any]], reps: list[dict[str, Any]]) -> None:
    attrition = [
        {"lane":"initial p1", "stage":"screen", "cells":12, "seeds_per_cell":1, "pairs":12, "partition":"reused ID test"},
        {"lane":"initial p1", "stage":"replication", "cells":1, "seeds_per_cell":4, "pairs":4, "partition":"same ID test"},
        {"lane":"initial p0", "stage":"screen", "cells":12, "seeds_per_cell":1, "pairs":12, "partition":"reused ID test"},
        {"lane":"initial p0", "stage":"replication", "cells":1, "seeds_per_cell":4, "pairs":4, "partition":"same ID test"},
        {"lane":"wide p1", "stage":"calibration", "cells":4, "seeds_per_cell":1, "pairs":4, "partition":"operational + ID"},
        {"lane":"wide p1", "stage":"stage 1", "cells":72, "seeds_per_cell":1, "pairs":72, "partition":"reused ID test"},
        {"lane":"wide p1", "stage":"stage 2", "cells":24, "seeds_per_cell":2, "pairs":48, "partition":"reused ID test"},
        {"lane":"wide p1", "stage":"stage 3", "cells":1, "seeds_per_cell":4, "pairs":4, "partition":"reused ID test"},
        {"lane":"pure/Loopholing", "stage":"calibration", "cells":4, "seeds_per_cell":2, "pairs":8, "partition":"train-only"},
        {"lane":"pure/Loopholing", "stage":"system screen", "cells":24, "seeds_per_cell":2, "pairs":48, "partition":"train-only"},
        {"lane":"pure/Loopholing", "stage":"development", "cells":24, "seeds_per_cell":2, "pairs":48, "partition":"development"},
    ]
    export_panel(out, "figure1A_selection_attrition", attrition)
    export_panel(out, "figure1B_p1_size_lr_screen", [r for r in screen if r["endpoint"] == "p1"])
    export_panel(out, "figure1C_p0_size_lr_screen", [r for r in screen if r["endpoint"] == "p0"])
    export_panel(out, "figure1D_endpoint_replication", [r for r in reps if r["split"] in ("test","ood")])

    fig = plt.figure(figsize=(7.2, 6.65))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35], width_ratios=[1.15,1,1], hspace=.48, wspace=.45)
    ax = fig.add_subplot(gs[0,0])
    lanes = ["initial p1", "initial p0", "wide p1", "pure/Loopholing"]
    colors = [PURPLE, SKY, ORANGE, GREEN]
    y = np.arange(len(lanes))[::-1]
    lane_labels = {"initial p1": "initial p1", "initial p0": "initial p0", "wide p1": "wide p1", "pure/Loopholing": "pure p1 / Looph."}
    for yi, lane, color in zip(y, lanes, colors):
        rows = [r for r in attrition if r["lane"] == lane]
        xs = np.arange(len(rows))
        ax.plot(xs, [yi]*len(xs), color=LIGHT_GRAY, linewidth=2)
        for xi, row in zip(xs, rows):
            ax.scatter(xi, yi, s=40, color=color, edgecolor="white", zorder=3)
            ax.text(xi, yi-.27, f"{row['cells']}×{row['seeds_per_cell']}", ha="center", va="top", fontsize=6.0)
        ax.text(len(rows)-.05, yi+.22, "stop", color=GRAY, fontsize=6, ha="right")
    ax.set_yticks(y, [lane_labels[lane] for lane in lanes])
    ax.set_xticks([]); ax.set_xlim(-.35, 3.35); ax.set_ylim(-.55,3.55)
    panel(ax, "a", "Independent selection lanes")
    ax.spines[["bottom","left"]].set_visible(False)
    ax.text(.02,-.17,"labels = cells × training seeds", transform=ax.transAxes, fontsize=6, color=GRAY)

    for col, endpoint, label in ((1,"p1","b"),(2,"p0","c")):
        ax = fig.add_subplot(gs[0,col])
        matrix = endpoint_screen_matrix(screen, endpoint, "id_correct_delta")
        selected_row = next(r for r in screen if r["endpoint"] == endpoint and r["selected"])
        sel = (SIZES.index(selected_row["size_id"]), LRS.index(selected_row["learning_rate"]))
        draw_heatmap(ax, matrix, SIZE_LABELS, ["3e−4","1e−3","3e−3"], f"{endpoint}: full − zero\nID correct /150", selected=sel, limit=4)
        panel(ax, label)

    ax = fig.add_subplot(gs[1,:])
    subset = [r for r in reps if r["split"] in ("test","ood")]
    groups = [(e,s) for e in ("p1","p0") for s in ("test","ood")]
    base_y = {g: (len(groups)-1-i)*5 for i,g in enumerate(groups)}
    for gi, group in enumerate(groups):
        endpoint, split = group
        rows = sorted([r for r in subset if (r["endpoint"],r["split"]) == group], key=lambda x:x["seed"])
        den = rows[0]["denominator"]
        for j,r in enumerate(rows):
            yi = base_y[group] + (3-j)*.65
            x0,x1 = 100*r["zero_accuracy"],100*r["full_accuracy"]
            ax.plot([x0,x1],[yi,yi],color=LIGHT_GRAY,linewidth=1.2)
            ax.scatter(x0,yi,s=25,facecolor="white",edgecolor=GRAY,linewidth=1.0,zorder=3)
            ax.scatter(x1,yi,s=27,color=PURPLE,edgecolor="white",linewidth=.5,zorder=4)
            ax.text(-.25,yi,f"s{r['seed']}",ha="right",va="center",fontsize=6.0,color=GRAY)
        full=sum(r["full_correct"] for r in rows); zero=sum(r["zero_correct"] for r in rows)
        ax.text(6.85,base_y[group]+1.05,f"{endpoint} {('ID' if split=='test' else 'OOD')}: {full}/{4*den} vs {zero}/{4*den}  Δ {full-zero:+d}",fontsize=6.5,va="center")
        if gi < len(groups)-1: ax.axhline(base_y[group]-.65,color=GRID,linewidth=.7)
    ax.axvline(0,color=GRID,linewidth=.7)
    ax.set_xlim(-.55,10.4); ax.set_ylim(-1,18.5); ax.set_yticks([]); ax.set_xticks(np.arange(0,11,2))
    ax.set_xlabel("Strict exact accuracy (%) — full filled; zero open")
    ax.grid(axis="x"); ax.set_axisbelow(True)
    panel(ax,"d","Fresh training seeds; ID and OOD shown separately")
    figure_title(fig,"Endpoint screens narrow to no robust candidate","One-seed screens show signed exact-count differences; outlines mark adaptively selected cells; every replication seed remains visible")
    footer(fig,"p0 and p1 lanes are not connected: selected architectures and endpoint dynamics differ. OOD is context only, never a promotion claim.")
    fig.subplots_adjust(left=.14,right=.975,top=.84,bottom=.085)
    save_figure(fig,out,"figure1_endpoint_search_and_attrition")


def _plot_objective_block(fig: plt.Figure, spec: Any, traces: list[dict[str, Any]], reps: list[dict[str, Any]], endpoint: str, label: str) -> None:
    sub = spec.subgridspec(2,1,height_ratios=[1.25,.72],hspace=.12)
    top=fig.add_subplot(sub[0]); bottom=fig.add_subplot(sub[1],sharex=top)
    objective=[r for r in traces if r["endpoint"]==endpoint and r["trace_type"]=="objective"]
    train=[r for r in traces if r["endpoint"]==endpoint and r["trace_type"]=="official_train"]
    for variant,color,ls in (("full",PURPLE,"-"),("zero",GRAY,"--")):
        for seed in REP_SEEDS:
            rows=[r for r in objective if r["variant"]==variant and r["seed"]==seed]
            top.plot([r["normalized_step"] for r in rows],[r["diffusion_loss"] for r in rows],color=color,ls=ls,alpha=.26,linewidth=.65)
        grid=np.linspace(0,1,80)
        curves=[]
        for seed in REP_SEEDS:
            rows=[r for r in objective if r["variant"]==variant and r["seed"]==seed]
            curves.append(np.interp(grid,[r["normalized_step"] for r in rows],[r["diffusion_loss"] for r in rows]))
        top.plot(grid,np.median(np.array(curves),axis=0),color=color,ls=ls,linewidth=1.8,label=variant)
        for seed in REP_SEEDS:
            rows=[r for r in train if r["variant"]==variant and r["seed"]==seed]
            bottom.plot([r["normalized_step"] for r in rows],[100*r["exact_accuracy"] for r in rows],color=color,ls=ls,alpha=.45,linewidth=.75,marker=".",ms=2)
        endpoints=[r for r in reps if r["endpoint"]==endpoint and r["split"]=="train"]
        vals=[100*(r["full_accuracy"] if variant=="full" else r["zero_accuracy"]) for r in endpoints]
        bottom.scatter([1.03]*4,vals,s=14,marker="D",facecolor=(color if variant=="full" else "white"),edgecolor=color,linewidth=.7,clip_on=False)
    top.set_yscale("log");top.set_yticks([.1,1],labels=["0.1","1"]);top.set_ylabel("shared diffusion loss");top.grid(axis="y",which="major")
    top.legend(loc="upper right",ncol=2);top.tick_params(labelbottom=False)
    bottom.set_ylabel("train exact (%)");bottom.set_xlabel("normalized completed step");bottom.grid(axis="y");bottom.set_ylim(bottom=0);bottom.set_xlim(0,1.07);bottom.set_xticks([0,.25,.5,.75,1])
    top.set_title(f"{label}  {endpoint} selected replication",loc="left",weight="bold",pad=4)
    bottom.text(.98,.92,"diamonds: full-train endpoint",transform=bottom.transAxes,ha="right",va="top",fontsize=6.0,color=GRAY)


def build_transition_rows(ext: dict[str, Any]) -> list[dict[str, Any]]:
    rows=[]
    def add(candidate,stage,evidence,seed_pairs,delta_key,den,partition,loss=None,authorized=False,notes=""):
        for pair in seed_pairs:
            rows.append({"candidate":candidate,"stage":stage,"evidence_class":evidence,"partition":partition,"seed":pair["seed"],
                         "correct_delta":pair[delta_key],"denominator":den,"delta_pp":100*pair[delta_key]/den,
                         "loss_delta":pair.get(loss,"") if loss else "","authorized":authorized,"notes":notes})
    s2=next(x for x in ext["wide2"] if x["pair_id"]=="confirm-l-wk10-s9-r2")
    add("wide L/WK10/S9/R2","stage 2","reused-test replication",s2["seed_pairs"],"test_public_correct_delta",150,"ID test",loss="test_loss_delta")
    add("wide L/WK10/S9/R2","stage 3","reused-test replication",ext["wide3"]["seed_pairs"],"test_public_correct_delta",150,"ID test",loss="test_loss_delta")
    mdev=next(x for x in ext["minimal_dev"]["configuration_decisions"] if x["config_id"]=="L1")
    add("minimal Lion L1","development","development",mdev["seed_pairs"],"development_correct_delta",100,"development",loss="development_loss_delta")
    add("minimal Lion L1","confirmation","confirmation",ext["minimal_conf"]["seed_pairs"],"confirmation_correct_delta",50,"confirmation",loss="confirmation_loss_delta")
    for cid in ("N1-k010","U1-k010"):
        d=next(x for x in ext["wave_dev"]["cell_decisions"] if x["cell_id"]==cid)
        c=next(x for x in ext["wave_conf"]["cell_decisions"] if x["cell_id"]==cid)
        add(f"wave-2 {cid}","development","development",d["seed_pairs"],"development_correct_delta",100,"development",loss="development_loss_delta")
        add(f"wave-2 {cid}","confirmation","confirmation",c["seed_pairs"],"confirmation_correct_delta",50,"confirmation",loss="confirmation_loss_delta")
    bd=next(x for x in ext["batch_dev"]["cell_decisions"] if x["cell_id"]=="U-b128-lr06")
    add("batch Muon U-b128-lr06","development","development",bd["seed_pairs"],"development_correct_delta",100,"development",loss="development_loss_delta")
    add("batch Muon U-b128-lr06","confirmation","confirmation",ext["batch_conf"]["seed_pairs"],"confirmation_correct_delta",50,"confirmation",loss="confirmation_loss_delta")
    f11=next(x for x in ext["formulation_fresh"]["formulation_decisions"] if x["formulation_id"]=="F11")
    pairs=list(f11["metrics"]["per_seed"].values())
    add("formulation F11","fresh development","fresh-seed development",pairs,"development_correct_delta",100,"same development",loss="development_loss_delta",notes="fit failed both; length failed seed 827")
    for method_id in ("M1", "M6", "M3"):
        method = next(x for x in ext["routing"]["method_decisions"] if x["method_id"] == method_id)
        note = "ineligible head-only control" if method_id == "M3" else ("corrected fit ratio 0.744465" if method_id == "M6" else "")
        candidate_name = "routing M3 [control]" if method_id == "M3" else f"routing {method_id}"
        add(candidate_name, "development", "development", method["seed_pairs"], "development_correct_delta", 100, "development", loss="development_loss_delta", notes=note)
    return rows


def gate_rows(ext: dict[str, Any]) -> list[dict[str, Any]]:
    candidates=[]
    def row(name,exact,positive,loss,fit,aux,throughput,health,authorized=False):
        candidates.append({"candidate":name,"exact_improvement":exact,"positive_seed_gate":positive,"loss_gate":loss,
                           "fit_gate":fit,"auxiliary_gate":aux,"throughput_gate":throughput,"health_gate":health,"authorized":authorized})
    wide_gates = ext["wide3"]["promotion_gates"]
    row("wide L/WK10/S9/R2", wide_gates["more_aggregate_id_correct"], wide_gates["positive_strict_id_on_at_least_three_seeds"],
        wide_gates["mean_strict_id_token_loss_nonworse"], wide_gates["aggregate_train_correct_at_least_90pct"],
        wide_gates["every_weighted_target_improves"], wide_gates["throughput_each_at_least_90pct"],
        wide_gates["mean_syntax_degradation_at_most_5pp"] and wide_gates["mean_length_match_degradation_at_most_5pp"])
    mc=ext["minimal_conf"]; g=mc["confirmation_gates"]
    row("Lion L1",g["aggregate_confirmation_exact_improvement"],g["confirmation_exact_positive_on_at_least_three_seeds"],g["mean_confirmation_token_loss_nonworse"],g["mean_final_train_loss_ratio_within_constraint"],g["mean_kl_auxiliary_target_strictly_improves"],g["throughput_each_seed_within_constraint"],g["mean_syntax_output_health"] and g["mean_length_output_health"])
    for cid in ("N1-k010","U1-k010"):
        c=next(x for x in ext["wave_conf"]["cell_decisions"] if x["cell_id"]==cid);g=c["confirmation_gates"]
        row(cid,g["aggregate_confirmation_exact_improvement"],g["confirmation_exact_positive_on_at_least_three_seeds"],g["mean_confirmation_token_loss_nonworse"],g["mean_final_train_loss_within_constraint"],g["mean_auxiliary_target_strictly_improves"],g["throughput_each_seed_within_constraint"],g["mean_syntax_output_health"] and g["mean_length_output_health"])
    g=ext["batch_conf"]["gate_results"]
    row("U-b128-lr06",g["confirmation_more_aggregate_exact"],g["confirmation_positive_exact_at_least_three_seeds"],g["confirmation_mean_token_loss_nonworse"],g["train_fit_mean_final_loss"] and g["train_fit_each_seed_final_loss"],g["auxiliary_improves_on_mean"],g["steps_throughput_each_seed"] and g["examples_throughput_each_seed"],g["syntax_output_health"] and g["length_output_health"])
    f11=next(x for x in ext["formulation_fresh"]["formulation_decisions"] if x["formulation_id"]=="F11")
    agg=f11["aggregate_gates"]; ps=f11["per_seed_gates"]
    row("formulation F11",agg["positive_aggregate_development_exact"],agg["positive_development_exact_on_both_seeds"],agg["nonworse_mean_development_id_loss"],all(x["training_fit_nonworse"] for x in ps.values()),all(x["loss_specific_auxiliary_improvement"] for x in ps.values()),all(x["throughput"] for x in ps.values()),all(x["syntax_health"] and x["length_health"] for x in ps.values()))
    for method_id in ("M1", "M6", "M3"):
        method = next(x for x in ext["routing"]["method_decisions"] if x["method_id"] == method_id)
        g = method["gates"]
        candidate_name = "routing M3 [control]" if method_id == "M3" else f"routing {method_id}"
        row(candidate_name, g["development_aggregate_exact_nonworse"], g["development_positive_seed_count"],
            g["development_mean_token_loss_nonworse"], g["fit_each_seed"] and g["fit_mean"],
            g["auxiliary_nonworse_each_seed"] and g["auxiliary_improvement_mean"], g["throughput_each_seed"],
            g["syntax_health"] and g["length_health"] and g["support_health_each_run"])
    return candidates


def figure2(out: Path, traces: list[dict[str, Any]], reps: list[dict[str, Any]], ext: dict[str, Any]) -> None:
    export_panel(out,"figure2A_p1_objective_fit",[r for r in traces if r["endpoint"]=="p1"])
    export_panel(out,"figure2B_p0_objective_fit",[r for r in traces if r["endpoint"]=="p0"])
    transitions=build_transition_rows(ext); export_panel(out,"figure2C_development_confirmation",transitions)
    gates=gate_rows(ext); export_panel(out,"figure2D_gate_matrix",gates)
    fig=plt.figure(figsize=(7.2,7.15));gs=fig.add_gridspec(2,2,height_ratios=[1.15,1],hspace=.42,wspace=.36)
    _plot_objective_block(fig,gs[0,0],traces,reps,"p1","a")
    _plot_objective_block(fig,gs[0,1],traces,reps,"p0","b")
    ax=fig.add_subplot(gs[1,0])
    ordered=["wide L/WK10/S9/R2","minimal Lion L1","wave-2 N1-k010","wave-2 U1-k010","batch Muon U-b128-lr06","formulation F11","routing M1","routing M6","routing M3 [control]"]
    display={
        "wide L/WK10/S9/R2":"wide L/WK10/S9/R2", "minimal Lion L1":"minimal Lion L1",
        "wave-2 N1-k010":"wave N1 k.10", "wave-2 U1-k010":"wave U1 k.10",
        "batch Muon U-b128-lr06":"batch Muon b128", "formulation F11":"formulation F11",
        "routing M1":"routing M1", "routing M6":"routing M6", "routing M3 [control]":"routing M3 [ctrl]",
    }
    colors={"development":BLUE,"fresh-seed development":GREEN,"reused-test replication":ORANGE,"confirmation":PURPLE}
    stage_short={"stage 2":"S2", "stage 3":"S3", "development":"D", "fresh development":"FD", "confirmation":"C"}
    y=np.arange(len(ordered))[::-1]
    for yi,name in zip(y,ordered):
        rows=[r for r in transitions if r["candidate"]==name]
        stages=list(dict.fromkeys(r["stage"] for r in rows))
        summaries=[]
        for si,stage in enumerate(stages):
            rr=[r for r in rows if r["stage"]==stage]
            vals=[r["delta_pp"] for r in rr]
            x=mean(vals)
            offset=si*.16-.08*(len(stages)-1)
            color=colors[rr[0]["evidence_class"]]
            ax.scatter(vals,[yi+offset]*len(vals),s=13,color=color,alpha=.55)
            ax.scatter(x,yi+offset,s=30,marker="D",facecolor="white",edgecolor=color,linewidth=1)
            summaries.append(f"{stage_short[stage]} {sum(r['correct_delta'] for r in rr):+d}/{sum(r['denominator'] for r in rr)}")
        if len(stages)>1:
            means=[mean([r["delta_pp"] for r in rows if r["stage"]==stage]) for stage in stages]
            ax.plot(means,[yi-.08,yi+.08],color=LIGHT_GRAY,linewidth=.8,zorder=0)
        ax.text(8.7,yi," · ".join(summaries),ha="right",va="center",fontsize=6.0,color=GRAY)
    ax.axvline(0,color=GRAY,linewidth=.8)
    ax.set_xlim(-5,9)
    ax.set_yticks(y,[display[name] for name in ordered])
    ax.grid(axis="x")
    ax.set_xlabel("full − zero exact (pp)\nblue development · green fresh · orange reused · purple confirmation")
    panel(ax,"c","Raw seeds; right labels are aggregate counts")
    ax=fig.add_subplot(gs[1,1]); cols=["exact_improvement","positive_seed_gate","loss_gate","fit_gate","auxiliary_gate","throughput_gate","health_gate","authorized"]
    arr=np.array([[1 if r[c] else 0 for c in cols] for r in gates]); ax.imshow(arr,cmap=LinearSegmentedColormap.from_list("gate",["#F3D7D0","#D4EEE5"]),vmin=0,vmax=1,aspect="auto")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]): ax.text(j,i,"✓" if arr[i,j] else "×",ha="center",va="center",fontsize=8,color=GREEN if arr[i,j] else ORANGE)
    gate_display={"wide L/WK10/S9/R2":"wide L/WK10/S9/R2","Lion L1":"Lion L1","N1-k010":"N1 k.10","U1-k010":"U1 k.10","U-b128-lr06":"Muon b128","formulation F11":"formulation F11","routing M1":"routing M1","routing M6":"routing M6","routing M3 [control]":"routing M3 [ctrl]"}
    ax.set_xticks(range(len(cols)),["exact","seed+","loss","fit","aux","speed","health","auth."],rotation=65,ha="right")
    ax.set_yticks(range(len(gates)),[gate_display[r["candidate"]] for r in gates])
    ax.tick_params(length=0)
    panel(ax,"d","Prespecified gate outcomes")
    figure_title(fig,"Objective improvement does not establish confirmed efficacy","Shared diffusion loss is comparable across full/zero; total objective is not. Thin lines are seeds; heavy lines are medians.")
    footer(fig,"Stage connectors summarize new-seed stages only; they do not pair development seeds to confirmation seeds. No inferential intervals or significance tests.")
    fig.subplots_adjust(left=.15,right=.975,top=.885,bottom=.11)
    save_figure(fig,out,"figure2_objective_fit_and_confirmation")


def dlms_panel_rows(dlms: dict[str, Any]) -> tuple[list[dict[str,Any]],list[dict[str,Any]],list[dict[str,Any]],list[dict[str,Any]]]:
    train=dlms["train"];dev=dlms["dev"]
    train_rows=[]
    for system in train["systems"]:
        rr=[r for r in train["runs"] if r["system_id"]==system["system_id"]]
        for method in ("plain","loopholing"):
            rrm=sorted([r for r in rr if r["method"]==method],key=lambda x:int(x["seed"]))
            require(len(rrm)==2 and {int(r["seed"]) for r in rrm}=={1019,1021},"DLMS train system/method seeds")
            train_rows.append({"system_id":system["system_id"],"batch_size":system["batch_size"],"recipe_id":system["recipe_id"],"optimizer_kind":system["optimizer_kind"],"method":method,
                               "mean_fixed_step_train_loss":mean(float(r["fixed_step_train_loss"]) for r in rrm),"mean_final_train_loss":mean(float(r["final_train_loss"]) for r in rrm),
                               "mean_steps_per_second":mean(float(r["completed_training_steps"])/float(r["training_seconds"]) for r in rrm),
                               "seed1019_fixed_step_train_loss":rrm[0]["fixed_step_train_loss"],"seed1021_fixed_step_train_loss":rrm[1]["fixed_step_train_loss"],
                               "seed1019_final_train_loss":rrm[0]["final_train_loss"],"seed1021_final_train_loss":rrm[1]["final_train_loss"],
                               "seed1019_steps_per_second":float(rrm[0]["completed_training_steps"])/float(rrm[0]["training_seconds"]),
                               "seed1021_steps_per_second":float(rrm[1]["completed_training_steps"])/float(rrm[1]["training_seconds"]),
                               "selected_system":system["system_id"] in {x["system_id"] for x in train["selected_systems"]}})
    surface=[]
    accuracy_index={(r["cell_id"],r["method"]):r for r in dev["accuracy_surface"]}
    run_index={(r["cell_id"],r["method"],int(r["seed"])):r for r in dev["runs"]}
    for cell in dev["cell_gate_results"]:
        comps=sorted([r for r in dev["paired_seed_comparisons"] if r["cell_id"]==cell["cell_id"]],key=lambda x:x["seed"])
        require(len(comps)==2,"DLMS dev cell pairs")
        plain=accuracy_index[(cell["cell_id"],"plain")]; loopholing=accuracy_index[(cell["cell_id"],"loopholing")]
        surface.append({"cell_id":cell["cell_id"],"architecture_id":cell["architecture_id"],"system_id":cell["system_id"],"seed1031_delta":comps[0]["native_ancestral_exact_correct_delta"],"seed1033_delta":comps[1]["native_ancestral_exact_correct_delta"],
                        "plain_correct_of_200":plain["aggregate_correct_of_200"],"loopholing_correct_of_200":loopholing["aggregate_correct_of_200"],
                        "plain_seed1031_correct":plain["seed_correct"]["1031"],"plain_seed1033_correct":plain["seed_correct"]["1033"],
                        "loopholing_seed1031_correct":loopholing["seed_correct"]["1031"],"loopholing_seed1033_correct":loopholing["seed_correct"]["1033"],
                        "aggregate_delta_of_200":cell["aggregate_native_correct_delta_of_200"],"mean_fit_ratio":cell["mean_final_train_loss_ratio"],"max_fit_ratio":cell["maximum_final_train_loss_ratio"],"min_throughput_ratio":cell["minimum_throughput_ratio"],"eligible":cell["eligible"],"gate_results":cell["gate_results"]})
    raw=[]
    for r in dev["paired_seed_comparisons"]:
        plain=run_index[(r["cell_id"],"plain",int(r["seed"]))]; loopholing=run_index[(r["cell_id"],"loopholing",int(r["seed"]))]
        raw.append({"cell_id":r["cell_id"],"architecture_id":r["architecture_id"],"system_id":r["system_id"],"seed":r["seed"],
                    "plain_correct":plain["native_development_correct"],"loopholing_correct":loopholing["native_development_correct"],
                    "correct_delta":r["native_ancestral_exact_correct_delta"],"denominator":100,
                    "fit_ratio":r["loopholing_to_plain_final_train_loss_ratio"],"throughput_ratio":r["loopholing_to_plain_steps_per_second_ratio"]})
    acc=[]
    for r in dev["accuracy_surface"]:
        acc.append(dict(r))
    return train_rows,surface,raw,acc


def figure3(out: Path, dlms: dict[str, Any]) -> None:
    train,surface,raw,_acc=dlms_panel_rows(dlms)
    export_panel(out,"figure3A_train_only_system_screen",train)
    export_panel(out,"figure3B_development_delta_surface",surface)
    export_panel(out,"figure3C_raw_paired_deltas",raw)
    export_panel(out,"figure3D_fit_throughput_accuracy_gates",surface)
    fig=plt.figure(figsize=(7.2,10.2))
    gs=fig.add_gridspec(3,2,height_ratios=[1.55,1.0,1.55],hspace=.43,wspace=.38)

    # Stage 0B is a train-only descriptive screen.  A shared-scale small-
    # multiple display makes both seeds visible without an unreadable 6x8 table.
    recipes=["a-legacy","a-constant","a-budget-cosine","a-budget-wsd","n-0006","n-0010","m-0006","m-0010"]
    recipe_labels=["AdamW\nlegacy","AdamW\nconst","AdamW\ncos","AdamW\nWSD","NAdam\n.0006","NAdam\n.001","Muon\n.0006","Muon\n.001"]
    row_specs=[(method,batch) for method in ("plain","loopholing") for batch in (64,128,256)]
    all_losses=[float(row[field]) for row in train for field in ("seed1019_final_train_loss","seed1021_final_train_loss")]
    loss_low=min(all_losses)-.006
    loss_high=max(all_losses)+.006
    train_grid=gs[0,:].subgridspec(6,1,hspace=.08)
    train_axes=[]
    for row_index,(method,batch) in enumerate(row_specs):
        ax=fig.add_subplot(train_grid[row_index,0],sharex=train_axes[0] if train_axes else None)
        train_axes.append(ax)
        hits=[next(row for row in train if row["method"]==method and row["batch_size"]==batch and row["system_id"]==f"b{batch}-{recipe}") for recipe in recipes]
        for recipe_index,hit in enumerate(hits):
            values=[float(hit["seed1019_final_train_loss"]),float(hit["seed1021_final_train_loss"])]
            if hit["selected_system"]:
                ax.axvspan(recipe_index-.42,recipe_index+.42,color=GREEN,alpha=.10,zorder=0)
            ax.plot([recipe_index,recipe_index],[min(values),max(values)],color=LIGHT_GRAY,lw=1,zorder=1)
            ax.scatter([recipe_index-.06,recipe_index+.06],values,s=16,color=[BLUE,ORANGE],edgecolor="white",linewidth=.4,zorder=2)
        ax.set_ylim(loss_low,loss_high)
        ax.set_yticks([round(loss_low+.01,2),round(loss_high-.01,2)])
        ax.set_ylabel(("P" if method=="plain" else "L")+str(batch),rotation=0,labelpad=13,va="center")
        ax.grid(axis="y")
        ax.spines[["bottom"]].set_visible(row_index<5)
        ax.tick_params(axis="x",length=0,labelbottom=row_index==5)
        if row_index==0:
            panel(ax,"a","Train-only final loss: all Stage-0B seeds")
    train_axes[-1].set_xticks(range(8),recipe_labels)
    train_axes[-1].set_xlabel("optimizer / schedule; rows P=plain, L=Loopholing, number=batch\nblue seed 1019 · orange seed 1021 · green band selected")

    ax=fig.add_subplot(gs[1,0])
    lookup={(r["architecture_id"],r["system_id"]):r for r in surface}
    mat=np.array([[lookup[(arch,system)]["aggregate_delta_of_200"] for system in DLMS_SYSTEMS] for arch in DLMS_ARCH],float)
    draw_heatmap(ax,mat,DLMS_ARCH,["b128 AdamW","b64 AdamW","b64 Muon","b64 NAdam"],"Loopholing − plain native correct",limit=8,annotate=False)
    for i,arch in enumerate(DLMS_ARCH):
        for j,system in enumerate(DLMS_SYSTEMS):
            row=lookup[(arch,system)]
            ax.text(j,i-.16,f"Σ {row['aggregate_delta_of_200']:+d}/200",ha="center",va="center",fontsize=6.0,color="white" if abs(mat[i,j])>5 else BLACK)
            ax.text(j,i+.20,f"s31,s33 {row['seed1031_delta']:+d},{row['seed1033_delta']:+d}",ha="center",va="center",fontsize=6.0,color=BLACK)
    panel(ax,"b","Stage 1 aggregate and raw seed deltas")

    ax=fig.add_subplot(gs[1,1])
    for row in surface:
        failed_fit=not (row["gate_results"]["fit_each_seed"] and row["gate_results"]["fit_mean"])
        failed_speed=not row["gate_results"]["throughput_each_seed"]
        marker="x" if failed_fit else ("s" if failed_speed else "o")
        if marker=="x":
            ax.scatter(row["mean_fit_ratio"],row["aggregate_delta_of_200"],s=30,marker=marker,color=ORANGE,alpha=.85)
        else:
            ax.scatter(row["mean_fit_ratio"],row["aggregate_delta_of_200"],s=30,marker=marker,facecolor="none",edgecolor=ORANGE,alpha=.85)
    ax.axvline(1,color=GRAY,ls="--",lw=.8)
    ax.axhline(0,color=GRAY,lw=.8)
    ax.grid()
    ax.set_xlim(.4,2.25);ax.set_xticks([.5,1,1.5,2]);ax.set_ylim(-11,5);ax.set_yticks([-10,-5,0,5])
    ax.set_xlabel("mean final-loss ratio (L/plain)\n× fit fail · square speed fail · circle fit + speed pass")
    ax.set_ylabel("native correct delta /200")
    ax.text(.03,.96,"plain 149/4,800\nLoopholing 97/4,800\n0/24 cells eligible",transform=ax.transAxes,va="top",weight="bold",fontsize=7)
    panel(ax,"d","Fit / speed / accuracy gates")

    ax=fig.add_subplot(gs[2,:])
    order=sorted(surface,key=lambda row:(row["aggregate_delta_of_200"],row["cell_id"]))
    labels=[row["cell_id"].replace("-b"," · b",1).replace("-a-budget-cosine"," AdamW").replace("-m-0010"," Muon").replace("-n-0006"," NAdam") for row in order]
    values=[[row["seed1031_delta"],row["seed1033_delta"]] for row in order]
    draw_raw_delta(ax,labels,values,100,"All 24 Stage-1 cells: both seed deltas",ORANGE,"Loopholing − plain (pp)")
    for cell,color in (("d4w256h4-b64-a-budget-cosine",SKY),("d2w128h4-b64-m-0010",GOLD)):
        yi=len(order)-1-next(i for i,row in enumerate(order) if row["cell_id"]==cell)
        ax.axhspan(yi-.27,yi+.27,color=color,alpha=.16,zorder=0)
    ax.set_yticklabels(labels,fontsize=6.0)
    panel(ax,"c")
    ax.set_title(ax.get_title(loc="left")+"; blue highlight=best plain, gold=best Loopholing",loc="left")

    figure_title(fig,"Matched pure-p1 Loopholing does not beat plain DLMS","Stage 0B is train-only; Stage 1 uses 24 matched cells × two seeds. Raw seed marks replace n=2 boxplots; exact throughput remains in TSV.")
    footer(fig,"The 4,800 denominator is a descriptive sum over models evaluating the same physical 100-example development set; no binomial CI.")
    fig.subplots_adjust(left=.17,right=.975,top=.895,bottom=.07)
    save_figure(fig,out,"figure3_pure_p1_vs_loopholing")


def inference_rows(inf: dict[str,Any]) -> tuple[list[dict[str,Any]],list[dict[str,Any]]]:
    speed=[]
    for method in INFERENCE_METHODS:
        m=inf["methods"][method]
        for family in ("direct-latent-kl","wide-kl-r2"):
            fam=m["families"][family]; base=fam["baseline"]["totals"]; cand=fam["candidate"]["totals"]
            speed.append({"method":method,"family":family,"strict_correct_delta":fam["strict_correct_delta"],"denominator":base["example_count"],"delta_pp":100*fam["strict_correct_delta"]/base["example_count"],
                          "cuda_p50_speedup":m["family_speed_gates"][family]["cuda_p50_speedup"],"quality_passed":m["quality_passed"],"baseline_correct":base["strict_correct"],"candidate_correct":cand["strict_correct"]})
    mech=[{"checkpoint_id":r["checkpoint_id"],"family":"direct-latent-kl" if r["checkpoint_id"].startswith("direct") else "wide-kl-r2",**{k:r[k] for k in ("identity_tv","learned_tv","shuffled_tv","passed")}} for r in inf["mechanism"]["checkpoints"]]
    return speed,mech


def cross_family_rows(ext: dict[str,Any], dlms: dict[str,Any], inf: dict[str,Any], reps: list[dict[str,Any]]) -> list[dict[str,Any]]:
    rows=[]
    def add(label,family,eclass,correct,den,notes=""):
        rows.append({"label":label,"family":family,"evidence_class":eclass,"correct_delta":correct,"denominator":den,"delta_pp":100*correct/den,"notes":notes})
    for endpoint in ("p1","p0"):
        rr=[r for r in reps if r["endpoint"]==endpoint and r["split"]=="test"]
        add(f"initial {endpoint}","NextLat full − zero","reused test",sum(r["correct_delta"] for r in rr),sum(r["denominator"] for r in rr))
    add("wide stage 3","NextLat full − zero","reused test",ext["wide3"]["aggregate_public_correct_delta"],600)
    add("minimal Lion L1","NextLat full − zero","confirmation",ext["minimal_conf"]["aggregate"]["aggregate_confirmation_correct_delta"],200)
    for c in ext["wave_conf"]["cell_decisions"]: add(f"wave {c['cell_id']}","NextLat full − zero","confirmation",c["aggregate"]["aggregate_confirmation_exact_correct_delta"],200)
    add("batch Muon","NextLat full − zero","confirmation",ext["batch_conf"]["aggregate"]["aggregate_confirmation_exact_correct_delta"],200)
    f11=next(x for x in ext["formulation_fresh"]["formulation_decisions"] if x["formulation_id"]=="F11")
    add("formulation F11","NextLat full − zero","fresh development",f11["metrics"]["aggregate_development_correct_delta"],200,"failed fit/health")
    for m in ("M1","M6","M3"):
        x=next(x for x in ext["routing"]["method_decisions"] if x["method_id"]==m)
        add(f"routing {m}","NextLat full − zero","development",x["aggregate"]["aggregate_development_exact_correct_delta"],200,"M3 ineligible control" if m=="M3" else "")
    dev=dlms["dev"];plain=sum(x["aggregate_correct_of_200"] for x in dev["accuracy_surface"] if x["method"]=="plain");loop=sum(x["aggregate_correct_of_200"] for x in dev["accuracy_surface"] if x["method"]=="loopholing")
    add("DLMS campaign sum","Loopholing − plain","development",loop-plain,4800,"same 100 examples reused")
    for method in INFERENCE_METHODS: add(f"inference {method}","sampler − baseline","repeated-draw evaluation",inf["methods"][method]["strict_correct_delta"],12800,"not independent examples")
    return rows


def figure4(out: Path, inf: dict[str,Any], ext: dict[str,Any], dlms: dict[str,Any], reps: list[dict[str,Any]]) -> None:
    speed,mech=inference_rows(inf);cross=cross_family_rows(ext,dlms,inf,reps)
    export_panel(out,"figure4A_inference_speed_quality",speed);export_panel(out,"figure4B_mechanism_controls",mech);export_panel(out,"figure4C_cross_family_evidence",cross)
    fig=plt.figure(figsize=(7.2,6.6));gs=fig.add_gridspec(2,2,height_ratios=[1,1.35],hspace=.42,wspace=.36)
    ax=fig.add_subplot(gs[0,0]);markers={"direct-latent-kl":"o","wide-kl-r2":"^"};colors=dict(zip(INFERENCE_METHODS,[BLUE,SKY,GOLD,ORANGE,GREEN]))
    for r in speed:
        ax.scatter(r["cuda_p50_speedup"],r["delta_pp"],s=35,marker=markers[r["family"]],color=colors[r["method"]],edgecolor="white",linewidth=.5)
        if r["family"]=="wide-kl-r2": ax.annotate(r["method"],(r["cuda_p50_speedup"],r["delta_pp"]),xytext=(4,3),textcoords="offset points",fontsize=6.0,color=colors[r["method"]])
    ax.axvline(1,color=GRAY,ls="--",lw=.8);ax.axhline(0,color=GRAY,lw=.8);ax.grid();ax.set_xlim(.8,1.82);ax.set_xticks([1,1.4,1.8]);ax.set_ylim(-.24,.10);ax.set_yticks([-.2,-.1,0,.1]);ax.set_xlabel("CUDA-p50 speedup over baseline\ncircle direct latent-KL · triangle wide KL-R2");ax.set_ylabel("strict exact delta (pp)");panel(ax,"a","Inference speed–quality plane")
    ax=fig.add_subplot(gs[0,1]);y=np.arange(len(mech))[::-1]
    for yi,r in zip(y,mech):
        vals=[r["identity_tv"],r["shuffled_tv"],r["learned_tv"]];ax.plot([min(vals),max(vals)],[yi,yi],color=LIGHT_GRAY,lw=1)
        ax.scatter(r["identity_tv"],yi,s=21,facecolor="white",edgecolor=BLUE);ax.scatter(r["shuffled_tv"],yi,s=20,marker="s",facecolor="white",edgecolor=ORANGE);ax.scatter(r["learned_tv"],yi,s=24,marker="D",color=GREEN if r["passed"] else GRAY)
    ax.set_yticks(y,[r["checkpoint_id"].replace("direct-latent-kl-","direct ").replace("wide-kl-r2-","wide ") for r in mech]);ax.grid(axis="x");ax.set_xlim(.032,.047);ax.set_xticks([.034,.038,.042,.046]);ax.set_xlabel("decoder total variation (lower is better)\ncircle identity · square shuffled · diamond learned");panel(ax,"b","Mechanism: learned vs controls")
    ax.text(.98,.05,"2/8 checkpoints pass; green learned=pass",transform=ax.transAxes,ha="right",weight="bold")
    ax=fig.add_subplot(gs[1,:]);cc={"reused test":ORANGE,"development":BLUE,"fresh development":GREEN,"confirmation":PURPLE,"repeated-draw evaluation":GRAY}
    y=np.arange(len(cross))[::-1]
    for yi,r in zip(y,cross):
        ax.plot([0,r["delta_pp"]],[yi,yi],color=LIGHT_GRAY,lw=1);ax.scatter(r["delta_pp"],yi,s=30,color=cc[r["evidence_class"]],edgecolor="white",linewidth=.5)
        ax.text(r["delta_pp"],yi+.23,f"{r['correct_delta']:+d}/{r['denominator']}",ha="center",fontsize=6.0)
    cross_labels=[]
    for row in cross:
        label=row["label"].replace("inference ","inf. ").replace("formulation ","form. ").replace("DLMS campaign sum","DLMS sum")
        cross_labels.append(label)
    ax.axvline(0,color=GRAY,lw=.8);ax.set_xlim(-2.3,1.8);ax.set_xticks([-2,-1,0,1]);ax.set_yticks(y,cross_labels);ax.grid(axis="x");ax.set_xlabel("candidate − control strict exact (pp)\norange reused · blue dev · green fresh · purple confirm · gray repeated draws");panel(ax,"c","Cross-family evidence map (descriptive; no pooled effect)")
    figure_title(fig,"Inference reuse and cross-family synthesis remain unconfirmed","Family-specific latency; mechanism controls are separate from exact accuracy; evidence classes retain their original denominators.")
    footer(fig,"Inference /12,800 comprises 16 stochastic draws on the same 100 examples per checkpoint. Cross-family rows are not a meta-analysis.")
    fig.subplots_adjust(left=.18,right=.97,top=.88,bottom=.10)
    save_figure(fig,out,"figure4_inference_and_cross_family")


def supplementary1(out: Path, screen: list[dict[str,Any]], controls: list[dict[str,Any]]) -> None:
    export_panel(out,"supplementS1_endpoint_surfaces",screen);export_panel(out,"supplementS1_contextual_controls",controls)
    fields=[("train_accuracy_delta",100,"train exact Δ (pp)"),("id_correct_delta",1,"ID correct Δ /150"),("ood_accuracy_delta",100,"OOD exact Δ (pp)"),("id_token_loss_delta",1,"ID token-loss Δ"),("syntax_rate_delta",100,"syntax-valid Δ (pp)"),("length_match_rate_delta",100,"length-match Δ (pp)")]
    fig=plt.figure(figsize=(7.2,9.3));gs=fig.add_gridspec(5,3,height_ratios=[1,1,1,1,.72],hspace=.72,wspace=.48)
    for ei,endpoint in enumerate(("p1","p0")):
        for fi,(field,scale,title) in enumerate(fields):
            row=ei*2+fi//3;col=fi%3;ax=fig.add_subplot(gs[row,col]);mat=endpoint_screen_matrix(screen,endpoint,field,scale)
            draw_heatmap(ax,mat,SIZE_LABELS,["3e−4","1e−3","3e−3"],f"{endpoint} · {title}",fmt="+.2f" if "loss" in title else "+.1f")
    ax=fig.add_subplot(gs[4,:2]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1)
    for i,r in enumerate(controls):
        x=.03+(i%2)*.49;y=.90-(i//2)*.48
        control_label="Loopholing" if "loopholing" in r["run_id"] else "plain DLMS"
        ax.text(x,y,f"{r['endpoint']} · {control_label}",weight="bold",fontsize=6.5,va="top")
        ax.text(x,y-.14,f"train {r['train_correct']}/600 · ID {r['id_correct']}/150\nOOD {r['ood_correct']}/100",fontsize=6.2,linespacing=1.15,va="top")
    ax=fig.add_subplot(gs[4,2]);ax.axis("off");ax.text(0,.9,"Encoding",weight="bold");ax.text(0,.65,"blue: full < zero\nwhite: no difference\norange: full > zero\nall values printed",fontsize=6.4,va="top")
    figure_title(fig,"S1 · Expanded endpoint screen surfaces","Seed 74 only; each heatmap is a within-endpoint full-minus-zero contrast. OOD remains contextual.")
    footer(fig,"Objective total loss is intentionally absent because full and zero optimize different totals. Shared diffusion diagnostics appear in S5.")
    fig.subplots_adjust(left=.13,right=.97,top=.89,bottom=.065)
    save_figure(fig,out,"supplementS1_expanded_endpoint_surfaces")


def supplementary2(out: Path, ext: dict[str,Any]) -> None:
    s1=[]
    for r in ext["wide1"]:
        s1.append({"panel":r["panel"],"size_id":r["size_id"],"level_id":r["level_id"],"seed":r["seed"],"correct_delta":r["test_public_correct_delta"],"denominator":150,"token_loss_delta":r["test_loss_delta"],"eligible":r["eligible"]})
    s2=[]
    for c in ext["wide2"]:
        seed_pairs=sorted(c["seed_pairs"],key=lambda pair:int(pair["seed"]))
        s2.append({"pair_id":c["pair_id"],"size_id":c["size_id"],"weight_id":c["weight_id"],"system_id":c["system_id"],"remedy_id":c["remedy_id"],"aggregate_correct_delta":c["aggregate_public_correct_delta"],"denominator":300,"seed521_delta":seed_pairs[0]["test_public_correct_delta"],"seed523_delta":seed_pairs[1]["test_public_correct_delta"],"positive_seeds":c["positive_strict_id_seeds"],"mean_loss_delta":c["mean_id_loss_delta"],"eligible":c["eligible"]})
    s3=[{"seed":r["seed"],"correct_delta":r["test_public_correct_delta"],"denominator":150,"full_correct":r["test_full_public_correct"],"zero_correct":r["test_zero_public_correct"],"loss_delta":r["test_loss_delta"]} for r in ext["wide3"]["seed_pairs"]]
    export_panel(out,"supplementS2_stage1_landscape",s1);export_panel(out,"supplementS2_stage2_cells",s2);export_panel(out,"supplementS2_stage3_replication",s3)
    fig=plt.figure(figsize=(7.2,9.2));gs=fig.add_gridspec(3,4,height_ratios=[1,1,1.8],hspace=.68,wspace=.48)
    panel_specs=(("weight",gs[0,0:2]),("system",gs[0,2:4]),("remedy",gs[1,0:2]),("repeat",gs[1,2:4]))
    for j,(pname,spec) in enumerate(panel_specs):
        ax=fig.add_subplot(spec)
        rows=[row for row in s1 if row["panel"]==pname]
        levels=sorted({row["level_id"] for row in rows},key=lambda value:(len(value),value))
        lookup={(row["size_id"],row["level_id"]):row["correct_delta"] for row in rows}
        mat=np.array([[lookup.get((size,level),np.nan) for level in levels] for size in ("M","D","L")])
        draw_heatmap(ax,mat,["M","D","L"],levels,f"{pname}: Δ /150",limit=max(4,symmetric_limit(mat[np.isfinite(mat)])))
        ax.set_xticklabels(levels,rotation=50,ha="right",fontsize=6.0)
        panel(ax,chr(97+j))
    ax=fig.add_subplot(gs[2,:3])
    order=sorted(s2,key=lambda row:(row["aggregate_correct_delta"],row["positive_seeds"],row["pair_id"]))
    labels=[row["pair_id"].replace("confirm-","") for row in order]
    values=[[row["seed521_delta"],row["seed523_delta"]] for row in order]
    draw_raw_delta(ax,labels,values,150,"Stage 2: all 24 cells, both raw seeds",ORANGE,"full − zero ID exact (pp); diamonds are two-seed means")
    ax.set_yticklabels(labels,fontsize=6.0)
    panel(ax,"e")
    ax=fig.add_subplot(gs[2,3])
    draw_raw_delta(ax,[f"s{row['seed']}" for row in s3],[[row["correct_delta"]] for row in s3],150,"Stage 3 seeds",PURPLE)
    panel(ax,"f")
    ax.text(.05,.06,"aggregate −1/600\nstatus: no candidate",transform=ax.transAxes,weight="bold")
    figure_title(fig,"S2 · Wide-p1 landscape and replication","Stage 1 shows all 72 one-seed pairs, including repeat anchors; Stage 2 shows both seeds in every candidate cell; Stage 3 preserves four raw seeds.")
    footer(fig,"All wide stages reuse the same physical 150-example ID test. Stage 2/3 are not untouched-holdout confirmation; OOD was excluded from ranking.")
    fig.subplots_adjust(left=.155,right=.97,top=.88,bottom=.08)
    save_figure(fig,out,"supplementS2_wide_p1_landscape")


def decision_surface_rows(records: Sequence[dict[str,Any]], id_key: str, aggregate_key: str, seed_delta_key: str) -> list[dict[str,Any]]:
    rows=[]
    for r in records:
        for p in r["seed_pairs"]:
            rows.append({"cell_id":r[id_key],"seed":p["seed"],"correct_delta":p[seed_delta_key],"aggregate_delta":r["aggregate"][aggregate_key],"eligible":r.get("eligible",r.get("passed",False)),"family":r.get("family","")})
    return rows


def supplementary3(out: Path, ext: dict[str,Any]) -> None:
    minimal=decision_surface_rows(ext["minimal_dev"]["configuration_decisions"],"config_id","aggregate_development_correct_delta","development_correct_delta")
    wave=decision_surface_rows(ext["wave_dev"]["cell_decisions"],"cell_id","aggregate_development_exact_correct_delta","development_correct_delta")
    confirmation=[]
    for c in ext["wave_conf"]["cell_decisions"]:
        for p in c["seed_pairs"]: confirmation.append({"cell_id":c["cell_id"],"seed":p["seed"],"correct_delta":p["confirmation_correct_delta"],"denominator":50,"loss_delta":p["confirmation_loss_delta"]})
    for p in ext["minimal_conf"]["seed_pairs"]: confirmation.append({"cell_id":"L1", "seed":p["seed"],"correct_delta":p["confirmation_correct_delta"],"denominator":50,"loss_delta":p["confirmation_loss_delta"]})
    soap=[{"evidence":"SOAP full nonfinite","count":6,"steps":"7/8","efficacy_ranked":False},{"evidence":"SOAP zero completed","count":6,"steps":"completed","efficacy_ranked":False},{"evidence":"partial successes excluded","count":78,"steps":"mixed","efficacy_ranked":False},{"evidence":"fresh non-SOAP rerun","count":72,"steps":"completed","efficacy_ranked":True}]
    export_panel(out,"supplementS3_minimal_optimizer",minimal);export_panel(out,"supplementS3_wave2_optimizer",wave);export_panel(out,"supplementS3_confirmation",confirmation);export_panel(out,"supplementS3_soap_recovery",soap)
    fig=plt.figure(figsize=(7.2,5.9));gs=fig.add_gridspec(2,2,hspace=.48,wspace=.4)
    ax=fig.add_subplot(gs[0,0]);labels=["A1","M1","L1","R0"];vals=[[r["correct_delta"] for r in minimal if r["cell_id"]==x] for x in labels];draw_raw_delta(ax,labels,vals,100,"Minimal optimizer development",PURPLE);panel(ax,"a")
    ax=fig.add_subplot(gs[0,1]);configs=["A1","E0","F1","N1","S2","U1"];kls=["k001","k003","k010"];lookup={r["cell_id"]:r["aggregate_delta"] for r in wave};raw_lookup={cell:[r["correct_delta"] for r in wave if r["cell_id"]==cell] for cell in lookup};mat=np.array([[lookup[f"{c}-{k}"] for k in kls] for c in configs]);draw_heatmap(ax,mat,configs,["KL .01","KL .03","KL .10"],"Wave-2 aggregate + seeds",limit=6,annotate=False)
    for i,config in enumerate(configs):
        for j,kl in enumerate(kls):
            cell=f"{config}-{kl}"
            ax.text(j,i-.15,f"Σ {lookup[cell]:+d}/200",ha="center",va="center",fontsize=6.0,color="white" if abs(lookup[cell])>=4 else BLACK)
            ax.text(j,i+.20,f"{raw_lookup[cell][0]:+d},{raw_lookup[cell][1]:+d}",ha="center",va="center",fontsize=6.0,color=BLACK)
    panel(ax,"b")
    ax=fig.add_subplot(gs[1,0]);labels=["L1","N1-k010","U1-k010"];vals=[]
    for label in labels:
        vals.append([r["correct_delta"] for r in confirmation if r["cell_id"]==label])
    draw_raw_delta(ax,labels,vals,50,"Confirmation: every seed",PURPLE)
    panel(ax,"c")
    ax=fig.add_subplot(gs[1,1]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);panel(ax,"d","SOAP failure and clean recovery")
    for i,r in enumerate(soap):
        y=.82-i*.2;ax.add_patch(FancyBboxPatch((.02,y-.09),.95,.13,boxstyle="round,pad=.012",facecolor=PALE,edgecolor=LIGHT_GRAY));ax.text(.05,y,r["evidence"],weight="bold",fontsize=6.5);ax.text(.92,y,f"n={r['count']}",ha="right",fontsize=6.5,color=ORANGE if not r["efficacy_ranked"] else GREEN)
    ax.text(.04,.02,"78 partial successes are never ranked or pooled.",fontsize=6.2,color=GRAY)
    figure_title(fig,"S3 · Optimizer landscape, raw confirmations, and SOAP recovery","Two-seed development screens show both points; four-seed confirmation uses no SEM or significance language.")
    footer(fig,"Minimal Stage 0 and wave-2 Stage 0 are train-only operational screens and are omitted from efficacy panels.")
    fig.subplots_adjust(left=.13,right=.97,top=.875,bottom=.10)
    save_figure(fig,out,"supplementS3_optimizer_landscape")


def supplementary4(out: Path, ext: dict[str,Any]) -> None:
    routing=[]
    for m in ext["routing"]["method_decisions"]:
        for p in m["seed_pairs"]:routing.append({"method_id":m["method_id"],"method_slug":m["method_slug"],"seed":p["seed"],"correct_delta":p["development_correct_delta"],"denominator":100,"loss_delta":p["development_loss_delta"],"promotion_eligible":m["prespecified_promotion_eligible"],"eligible":m["eligible"],"fit_ratio_note":"0.744465 corrected" if m["method_id"]=="M6" else ""})
    form=[]
    for f in ext["formulation"]["formulation_decisions"]:form.append({"formulation_id":f["formulation_id"],"correct_delta":f["metrics"]["development_correct_delta"],"denominator":100,"loss_delta":f["metrics"]["development_loss_delta"],"eligible":f["eligible"],**f["factors"]})
    fresh=[]
    for f in ext["formulation_fresh"]["formulation_decisions"]:
        for p in f["metrics"]["per_seed"].values():fresh.append({"formulation_id":f["formulation_id"],"seed":p["seed"],"correct_delta":p["development_correct_delta"],"denominator":100,"fit_ratio":p["final_train_loss_ratio"],"syntax_delta":p["syntax_valid_rate_delta"],"length_delta":p["length_match_rate_delta"]})
    batch=[]
    for c in ext["batch_dev"]["cell_decisions"]:
        pairs=sorted(c["seed_pairs"],key=lambda x:int(x["seed"]))
        batch.append({"cell_id":c["cell_id"],"family":c["family"],"batch_size":c["batch_size"],"learning_rate":c["learning_rate"],"correct_delta":c["aggregate"]["aggregate_development_exact_correct_delta"],"denominator":200,
                      "seed881_full_correct":pairs[0]["development_full_correct"],"seed881_zero_correct":pairs[0]["development_zero_correct"],"seed881_delta":pairs[0]["development_correct_delta"],
                      "seed883_full_correct":pairs[1]["development_full_correct"],"seed883_zero_correct":pairs[1]["development_zero_correct"],"seed883_delta":pairs[1]["development_correct_delta"],
                      "positive_seeds":c["aggregate"]["positive_exact_seeds"],"eligible":c["eligible"]})
    export_panel(out,"supplementS4_routing",routing);export_panel(out,"supplementS4_formulation_oa",form);export_panel(out,"supplementS4_formulation_fresh",fresh);export_panel(out,"supplementS4_batch_optimizer",batch)
    fig=plt.figure(figsize=(7.2,8.8));gs=fig.add_gridspec(3,2,height_ratios=[1,0.72,1.05],hspace=.48,wspace=.4)
    ax=fig.add_subplot(gs[0,0])
    labels=[f"M{i}" for i in range(7)]
    vals=[[row["correct_delta"] for row in routing if row["method_id"]==method] for method in labels]
    draw_raw_delta(ax,labels,vals,100,"Objective routing",PURPLE)
    panel(ax,"a")
    ax.text(.98,.03,"M3: ineligible head-only control\nM6 corrected fit ratio 0.744465",transform=ax.transAxes,ha="right",fontsize=6.0,color=GRAY)
    ax=fig.add_subplot(gs[0,1])
    form_order=sorted(form,key=lambda row:int(row["formulation_id"][1:]))
    mat=np.array([row["correct_delta"] for row in form_order]).reshape(6,6)
    draw_heatmap(ax,mat,["F00–05","F06–11","F12–17","F18–23","F24–29","F30–35"],[str(i) for i in range(6)],"OA formulation exact delta /100",limit=max(5,symmetric_limit(mat)))
    panel(ax,"b")
    ax.set_xlabel("offset in row; exact IDs in TSV")
    ax=fig.add_subplot(gs[1,:])
    labels=["F20","F13","F09","F11","F24","F14"]
    vals=[[row["correct_delta"] for row in fresh if row["formulation_id"]==label] for label in labels]
    draw_raw_delta(ax,labels,vals,100,"Fresh-seed development (not confirmation)",GREEN)
    panel(ax,"c")
    ax.text(.98,.06,"F11 +3/200, both seeds positive; fit failed both; length failed s827",transform=ax.transAxes,ha="right",fontsize=6.0,color=GRAY)
    sub=gs[2,:].subgridspec(1,3,wspace=.34)
    for j,(family,label) in enumerate((("fused_adamw","AdamW"),("capturable_nadam","NAdam"),("native_muon","Muon"))):
        ax=fig.add_subplot(sub[0,j])
        rows=[row for row in batch if row["family"]==family]
        batches=[32,64,128,256]
        lrs=sorted({row["learning_rate"] for row in rows})
        row_lookup={(row["batch_size"],row["learning_rate"]):row for row in rows}
        mat=np.array([[row_lookup[(batch_size,lr)]["correct_delta"] for lr in lrs] for batch_size in batches])
        draw_heatmap(ax,mat,[str(batch_size) for batch_size in batches],[f"{lr:g}" for lr in lrs],label,limit=5,annotate=False)
        for batch_index,batch_size in enumerate(batches):
            for lr_index,lr in enumerate(lrs):
                row=row_lookup[(batch_size,lr)]
                color="white" if abs(row["correct_delta"])>=4 else BLACK
                ax.text(lr_index,batch_index-.15,f"Σ {row['correct_delta']:+d}/200",ha="center",va="center",fontsize=6.0,color=color)
                ax.text(lr_index,batch_index+.20,f"{row['seed881_delta']:+d},{row['seed883_delta']:+d}",ha="center",va="center",fontsize=6.0,color=BLACK)
        ax.set_xticklabels([f"{lr:g}" for lr in lrs],rotation=40,ha="right",fontsize=6.0)
        ax.set_yticklabels([str(batch_size) for batch_size in batches],fontsize=6.0)
        panel(ax,"d" if j==0 else "",("Batch × optimizer: " if j==0 else "")+label)
        ax.set_xlabel("learning rate")
        if j==0:
            ax.set_ylabel("batch size")
    figure_title(fig,"S4 · Routing, formulation, and batch interaction searches","Each panel retains its own development stage and raw-seed structure; formulation Stage 2A is not relabeled confirmation. Batch cells print aggregate then seeds 881,883.")
    footer(fig,"Routing uses the canonical corrected M6 fit ratio 0.744465; 0/7 eligible. Exact formulation factors and batch full/zero counts remain in panel TSVs.")
    fig.subplots_adjust(left=.13,right=.97,top=.875,bottom=.085)
    save_figure(fig,out,"supplementS4_routing_formulation_batch")


def supplementary5(out: Path, traces: list[dict[str,Any]], reps: list[dict[str,Any]], ext: dict[str,Any]) -> None:
    objective=[r for r in traces if r["trace_type"]=="objective"]
    endpoints=[r for r in reps if r["split"]=="train"]
    diagnostics=[]
    for r in endpoints:diagnostics.append({"endpoint":r["endpoint"],"seed":r["seed"],"train_correct_delta":r["correct_delta"],"train_denominator":600,"syntax_delta":r["syntax_rate_delta"],"length_delta":r["length_match_rate_delta"]})
    scatter=[]
    groups=[("minimal",ext["minimal_dev"]["configuration_decisions"],"aggregate_development_correct_delta","mean_tail_diffusion_ratio","mean_final_train_loss_ratio"),
            ("wave2",ext["wave_dev"]["cell_decisions"],"aggregate_development_exact_correct_delta","mean_tail_diffusion_ratio","mean_final_train_loss_ratio"),
            ("batch",ext["batch_dev"]["cell_decisions"],"aggregate_development_exact_correct_delta","mean_tail_diffusion_ratio","mean_final_train_loss_ratio")]
    for group,records,dk,diffk,fitk in groups:
        for r in records:scatter.append({"group":group,"cell_id":r.get("cell_id",r.get("config_id")),"exact_correct_delta":r["aggregate"][dk],"denominator":200,"diffusion_ratio":r["aggregate"][diffk],"fit_ratio":r["aggregate"].get(fitk,""),"eligible":r.get("eligible",False)})
    export_panel(out,"supplementS5_objective_components",objective);export_panel(out,"supplementS5_train_output_health",diagnostics);export_panel(out,"supplementS5_loss_ratio_exact_delta",scatter)
    fig=plt.figure(figsize=(7.2,6.2));gs=fig.add_gridspec(2,2,hspace=.45,wspace=.4)
    for j,endpoint in enumerate(("p1","p0")):
        ax=fig.add_subplot(gs[0,j]);
        for metric,color,label in (("diffusion_loss",BLACK,"diffusion"),("latent_loss",PURPLE,"latent"),("decoder_kl_loss",GREEN,"decoder KL")):
            for seed in REP_SEEDS:
                rr=[r for r in objective if r["endpoint"]==endpoint and r["variant"]=="full" and r["seed"]==seed];ax.plot([r["normalized_step"] for r in rr],[r[metric] for r in rr],color=color,alpha=.18,lw=.6)
            grid=np.linspace(0,1,80);curves=[]
            for seed in REP_SEEDS:
                rr=[r for r in objective if r["endpoint"]==endpoint and r["variant"]=="full" and r["seed"]==seed];curves.append(np.interp(grid,[r["normalized_step"] for r in rr],[r[metric] for r in rr]))
            ax.plot(grid,np.median(curves,axis=0),color=color,lw=1.6,label=label)
        ax.set_yscale("log");ax.set_ylim(.001,2);ax.set_yticks([.001,.01,.1,1],labels=["0.001","0.01","0.1","1"]);ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1]);ax.grid(axis="y");ax.set_xlabel("normalized step");ax.set_ylabel("component value");panel(ax,chr(97+j),f"{endpoint} full-run components");ax.legend()
    ax=fig.add_subplot(gs[1,0]);
    for endpoint,color,marker in (("p1",PURPLE,"o"),("p0",SKY,"s")):
        rr=[r for r in diagnostics if r["endpoint"]==endpoint];ax.scatter([100*r["length_delta"] for r in rr],[100*r["syntax_delta"] for r in rr],s=35,color=color,marker=marker,label=endpoint)
        # Raw points remain individually visible; exact seed identities and train
        # deltas are exported in the panel TSV rather than crowded onto the plot.
    ax.axhline(0,color=GRAY,lw=.7);ax.axvline(0,color=GRAY,lw=.7);ax.grid();ax.set_xlabel("length-match Δ (pp)");ax.set_ylabel("syntax-valid Δ (pp)");ax.legend();panel(ax,"c","Strict train fit and output health")
    ax=fig.add_subplot(gs[1,1]);colors={"minimal":PURPLE,"wave2":BLUE,"batch":ORANGE}
    for r in scatter:ax.scatter(r["diffusion_ratio"],100*r["exact_correct_delta"]/r["denominator"],s=28,marker="D" if r["eligible"] else "o",facecolor=colors[r["group"]] if r["eligible"] else "white",edgecolor=colors[r["group"]],lw=.8)
    ax.set_xlim(.4,2.0);ax.set_xticks([.5,1,1.5,2]);ax.axvline(1,color=GRAY,ls="--",lw=.8);ax.axhline(0,color=GRAY,lw=.8);ax.grid();ax.set_xlabel("full/zero tail diffusion ratio (<1 improves)");ax.set_ylabel("development exact delta (pp)");ax.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=k) for k,c in colors.items()]);panel(ax,"d","Shared objective vs strict efficacy")
    figure_title(fig,"S5 · Expanded objective, fit, and output diagnostics","Auxiliary components are shown only within full runs; cross-treatment comparisons use shared diffusion loss.")
    footer(fig,"Total/objective loss is never compared full versus zero. Endpoint diamonds and official minibatch traces are distinct measurements (see Figure 2 TSVs).")
    fig.subplots_adjust(left=.13,right=.97,top=.87,bottom=.10)
    save_figure(fig,out,"supplementS5_objective_fit_diagnostics")


def supplementary6(out: Path, src: Sources) -> tuple[list[dict[str,Any]],list[dict[str,Any]]]:
    contracts=[
        {"campaign":"initial p1","stage":"screen / replication","seeds":"74 / 101,211,307,401","partition":"ID 150 + OOD 100","denominator":"150; rep 600/400","pairing":"full vs zero","status":"no promotion"},
        {"campaign":"initial p0","stage":"screen / replication","seeds":"74 / 101,211,307,401","partition":"ID 150 + OOD 100","denominator":"150; rep 600/400","pairing":"full vs zero","status":"no promotion"},
        {"campaign":"wide p1","stage":"0–3","seeds":"503;509;521/523;541/547/557/563","partition":"reused ID; OOD context","denominator":"150 per run","pairing":"full vs zero","status":"no candidate"},
        {"campaign":"minimal optimizer","stage":"dev / confirm","seeds":"613/617;619/631/641/643","partition":"dev 100 / confirm 50","denominator":"200 each variant","pairing":"full vs zero","status":"failed"},
        {"campaign":"wave-2 optimizer","stage":"dev / confirm","seeds":"757/761;769/773/787/797","partition":"dev 100 / confirm 50","denominator":"200 each variant","pairing":"full vs zero","status":"none passed"},
        {"campaign":"routing/formulation/batch","stage":"development branches","seeds":"branch-specific","partition":"dev 100","denominator":"100 or 200 / variant","pairing":"full vs zero","status":"stopped"},
        {"campaign":"inference reuse","stage":"evaluation only","seeds":"8 checkpoints ×16 draws","partition":"dev 100 reused","denominator":"12,800 repeated draws","pairing":"CRN evaluation","status":"no candidate"},
        {"campaign":"pure p1 / Loopholing","stage":"train-only / dev","seeds":"1009–1033 by stage","partition":"train-only then dev 100","denominator":"200/cell; 4,800 sum","pairing":"plain vs Loopholing","status":"no cell advanced"},
    ]
    hashes=[]
    source_roots={"repo":src.repo_root,**src.roots}
    for key,path in sorted(src.paths.items()):
        matches=[(root_key,path.relative_to(root)) for root_key,root in source_roots.items() if path.is_relative_to(root)]
        require(matches,f"source outside configured roots: {path}")
        root_key,relative=min(matches,key=lambda item:len(item[1].parts))
        hashes.append({"source_id":key,"root_id":root_key,"relative_path":str(relative),"sha256":src.hashes[key],"manifest_verified":True})
    export_panel(out,"supplementS6_evidence_contract",contracts);export_panel(out,"supplementS6_source_hashes",hashes)
    fig=plt.figure(figsize=(7.2,9.1));gs=fig.add_gridspec(2,1,height_ratios=[1.12,1],hspace=.27)
    ax=fig.add_subplot(gs[0]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);panel(ax,"a","Evidence contract: partitions and denominators")
    for i,row in enumerate(contracts):
        y=.92-i*.112
        ax.add_patch(Rectangle((0,y-.077),1,.095,color=PALE if i%2==0 else "white",zorder=-1))
        ax.text(.01,y,row["campaign"],weight="bold",fontsize=6.4,va="top")
        ax.text(.22,y,f"{row['stage']} · seeds {row['seeds']}",fontsize=6.0,va="top")
        ax.text(.22,y-.040,f"{row['partition']} · {row['denominator']} · {row['pairing']}",fontsize=6.0,va="top",color=GRAY)
        ax.text(.99,y,row["status"],fontsize=6.2,va="top",ha="right",color=ORANGE)
    ax=fig.add_subplot(gs[1]);ax.axis("off");ax.set_xlim(0,1);ax.set_ylim(0,1);panel(ax,"b","All 56 sources pinned; claim boundary")
    ax.text(0,.91,"repository validation",weight="bold")
    ax.text(.24,.91,src.hashes["repo_nextlat"][:16]+"…",family="monospace",fontsize=6.3)
    ax.text(.55,.91,"DLMS validation",weight="bold")
    ax.text(.76,.91,src.hashes["repo_dlms"][:16]+"…",family="monospace",fontsize=6.3)
    for i,caveat in enumerate(CONTRACT_CAVEATS):
        y=.81-i*.073
        ax.scatter(.015,y+0.012,s=12,color=ORANGE if i in (0,1,7,9) else BLUE)
        ax.text(.035,y,_wrapped(caveat,112),fontsize=6.0,va="bottom",linespacing=1.05)
    figure_title(fig,"S6 · Evidence contract and immutable provenance","All source root IDs, relative paths, and SHA-256 values are exported in panel TSV and provenance.json; configured absolute roots are recorded separately.")
    footer(fig,"Generator validates the closed manifest, schemas, coverage, paired identities, denominators, and no-successor lifecycle before staging artwork.")
    fig.subplots_adjust(left=.08,right=.97,top=.88,bottom=.06)
    save_figure(fig,out,"supplementS6_evidence_contract_provenance")
    return contracts,hashes


def write_readme(out: Path) -> None:
    text="""# NextLat and pure-p1 wide-sweep conference figures

Generated by `scripts/analysis/plot-nextlat-pure-p1-conference.py` from the canonical 2026-08-08 immutable campaign records. Every figure is provided as vector PDF/SVG and 400-dpi PNG; every panel has an exact TSV. `provenance.json` records source paths, hashes, assertions, and claim boundaries. `SHA256SUMS` seals this directory.

## Figure index and captions

### Figure 1 — Endpoint search and selection attrition
Independent p1, p0, wide-p1, and pure-p1/Loopholing lanes show adaptive narrowing without merging campaigns. The p1 and p0 one-seed size×LR screens print full-minus-zero ID exact-count differences (/150); outlines indicate the independently selected cells. Raw four-seed ID and OOD dumbbells show full (filled purple) and zero (open gray). p0 and p1 are not connected because endpoints and selected architectures differ. OOD is context only.

### Figure 2 — Objective fit and confirmation
For selected initial p1 and p0 replications, shared diffusion loss is shown for all seeds with median traces; official minibatch train exact trajectories and distinct full-train endpoint diamonds remain separate measurements. Candidate stage panels show every seed and exact count/denominator; development and confirmation seeds are not falsely paired. The gate matrix explains why no candidate was authorized. Total/objective loss is not compared between full and zero because only full contains auxiliary terms.

### Figure 3 — Matched pure-p1 versus Loopholing
Stage 0B train-only final loss covers method×batch×optimizer/schedule with both raw seeds and no efficacy claim; throughput detail remains in TSV. Stage 1 shows Loopholing-minus-plain native ancestral exact-count differences across all 24 architecture×system cells, both raw seeds, and fit/throughput gates. Gate markers are explained directly in panel D. Plain totals 149/4,800 versus Loopholing 97/4,800 descriptively; 4,800 reuses the same 100 development examples across models and is not an independent-example experiment.

### Figure 4 — Inference reuse and cross-family synthesis
The speed–quality plane uses family-specific CUDA-p50 speedup and repeated-draw strict accuracy; circle/triangle family shapes are identified in-panel. Mechanism controls directly label identity circles, shuffled squares, and learned diamonds; only 2/8 pass. The synthesis map standardizes sign direction but keeps evidence classes and denominators separate. It is descriptive, not a pooled effect or meta-analysis.

### Supplement S1 — Expanded endpoint surfaces
Within-endpoint p1/p0 full-minus-zero surfaces for train, ID, OOD, token loss, syntax, and length. Seed-74 plain/Loopholing controls appear separately as unmatched context.

### Supplement S2 — Wide-p1 landscape
All 72 Stage-1 pair summaries (including repeat anchors), both raw seeds for all 24 Stage-2 cells, and all four Stage-3 seeds. Stages reuse the same ID test; Stage 2/3 are fresh-seed replications rather than untouched-holdout confirmation.

### Supplement S3 — Optimizer landscape
Minimal and wave-2 optimizer development landscapes show both raw seeds in every cell, followed by four-seed confirmations and explicit SOAP failure/recovery evidence. SOAP's 78 partial successes are never efficacy-ranked.

### Supplement S4 — Routing, formulation, and batch interaction
Routing raw seeds, the 36-cell formulation OA, six fresh-seed formulations, and the full 36-cell batch×optimizer screen. M3 is an ineligible head-only control; M6 uses the canonical corrected positive fit ratio. Formulation Stage 2A remains labeled fresh-seed development.

### Supplement S5 — Expanded objective and fit diagnostics
Auxiliary traces appear only within full runs; cross-treatment objective comparisons use shared diffusion loss. Strict train fit/output health and objective-versus-exact scatter preserve raw campaign cells.

### Supplement S6 — Evidence contract and provenance
Partitions, seeds, denominators, pairing contracts, lifecycle outcomes, canonical hashes, and all non-pooling caveats. No campaign produced an authorized candidate, hosted successor, confirmation successor, or OOD claim.

## Encoding and uncertainty

DejaVu Sans, Okabe–Ito colors, pale derivatives, and neutral ink are used throughout, with marker/fill/line redundancy. Difference heatmaps are zero-centered and print signed values. Exact-accuracy axes are zero-inclusive where absolute accuracy is shown; signed axes include zero. Every training seed required by a panel claim appears as a raw mark or printed raw value; dense exact metadata remains in TSVs. Two-seed campaigns use points and ranges, not boxplots; four-seed campaigns use raw points. All artwork text is at least 6 pt. There are no SEM bars, significance tests, or independent-binomial intervals for reused examples/repeated draws.

## Reproduction

```bash
.venv/bin/python scripts/analysis/plot-nextlat-pure-p1-conference.py \\
  --fsx-root /fsx/mikolaj/runs/one-layer-deeper \\
  --repo-root "$PWD" \\
  --output-dir docs/experiments/figures/nextlat-pure-p1-wide-sweeps-20260808 \\
  --force
.venv/bin/python scripts/analysis/plot-nextlat-pure-p1-conference.py --repo-root "$PWD" --verify-only
(cd docs/experiments/figures/nextlat-pure-p1-wide-sweeps-20260808 && sha256sum -c SHA256SUMS)
```

The generator first validates all 56 pinned sources and renders and validates a sibling staging directory. It installs a fresh suite with an atomic rename. For replacement, it uses a single-syscall atomic directory exchange where the filesystem supports `renameat2(RENAME_EXCHANGE)`; filesystems such as NFS that reject exchange use whole-directory renames with rollback, so no partial suite is installed although the destination name can be absent briefly. Replacing a nonempty suite requires `--force`; foreign directories, symlinks, nested children, and unknown files are refused before any destination mutation. Historical figures and submission/artifact files are never touched.
"""
    (out/"README.md").write_text(text,encoding="utf-8")


def logical_source_path(src: Sources, path: Path) -> tuple[str, str]:
    roots={"repo":src.repo_root,**src.roots}
    matches=[(root_id,path.relative_to(root)) for root_id,root in roots.items() if path.is_relative_to(root)]
    require(matches,f"source outside configured roots: {path}")
    root_id,relative=min(matches,key=lambda item:len(item[1].parts))
    return root_id,str(relative)


def write_provenance(out: Path, src: Sources, contracts: list[dict[str,Any]]) -> None:
    generator=Path(__file__).resolve()
    inputs=[]
    for key,path in sorted(src.paths.items()):
        root_id,relative=logical_source_path(src,path)
        inputs.append({"id":key,"root_id":root_id,"relative_path":relative,"sha256":src.hashes[key],"manifest_verified":True})
    payload={
        "schema_version":2,
        "record_type":"nextlat_pure_p1_wide_sweep_figure_provenance",
        "date":DATE,
        "generator":{
            "path":str(generator.relative_to(src.repo_root)),
            "sha256":sha256(generator),
            "normalized_complete_invocation":[
                ".venv/bin/python",str(generator.relative_to(src.repo_root)),
                "--fsx-root",str(src.fsx_root),"--repo-root",str(src.repo_root),
                "--output-dir","<OUTPUT_DIR>","--force",
            ],
            "output_path_policy":"<OUTPUT_DIR> is deliberately normalized so equivalent renders have identical provenance regardless of destination.",
        },
        "render":{
            "font":"DejaVu Sans","minimum_font_points":6.0,
            "palette":"Okabe-Ito, pale derivatives, and neutral ink",
            "width_inches":7.2,"formats":["PDF vector","SVG vector","PNG 400 dpi"],
            "deterministic_metadata":True,
            "regression_checks":["rendered text canvas boundaries","rendered PNG boundary ink","substantial text-text overlap","minimum artist and serialized SVG font size","format dimensions","one-page PDFs"],
        },
        "source_roots":{"repo":str(src.repo_root),"fsx":str(src.fsx_root),**{key:str(root) for key,root in sorted(src.roots.items())}},
        "canonical_manifest_hashes":{
            "closed_consumed_input_manifest":PINNED_HASHES,
            "initial_and_wide":src.data["repo_nextlat"]["immutable_artifacts"],
            "extended":{campaign["id"]:campaign.get("manifest_sha256",{}) for campaign in src.data["repo_nextlat"]["extended_search_audit"]["campaigns"]},
            "dlms_artifact_manifests":src.data["repo_dlms"]["campaign"]["artifact_manifests"],
            "dlms_immutable_hashes":src.data["repo_dlms"]["campaign"]["immutable_hashes"],
        },
        "inputs":inputs,
        "assertions":{
            "consumed_inputs":56,"manifest_verified_inputs":56,"all_consumed_inputs_manifest_verified":True,
            "schema_validated_inputs":56,"all_consumed_inputs_schema_validated":True,
            "initial_screen_pairs":24,"initial_replication_pairs":8,
            "wide_pairs_by_stage":{"stage1":72,"stage2":48,"stage3":4},
            "extended_training_pairs":195,"dlms_pairs":104,"inference_checkpoints":8,"inference_draws_each":16,
            "any_lifecycle_successor_authorized":False,"no_lifecycle_successor_authorized":True,
        },
        "output_install":{
            "transactional_staging":True,"fresh_install_atomic_rename":True,
            "single_syscall_atomic_exchange_when_supported":True,
            "rollback_whole_directory_fallback_on_unsupported_filesystems":True,
            "force_required_for_nonempty_destination":True,"symlinks_and_foreign_directories_refused":True,
        },
        "contracts":contracts,"caveats":CONTRACT_CAVEATS,
        "omissions":["No total/objective-loss full-vs-zero comparison.","No p0-vs-p1 paired contrast.","No grand effect across adaptive stages/campaigns.","No efficacy ranking of operational Stage 0 or partial SOAP successes.","No independent-binomial interval for reused development examples or inference draws.","No authorized OOD or hosted claim."],
        "conclusions":["Initial p1 screen advantage weakened to +3/600 over four seeds; p0 reversed to -7/600.","Wide p1 replicated at -1/600 in Stage 3.","Minimal, wave-2, and batch candidates failed confirmation gates.","Pure-p1 plain DLMS descriptively exceeded Loopholing 149/4,800 to 97/4,800; no cell advanced.","Inference midpoint was +2/12,800 with about 1.034x CUDA-p50 speedup; mechanism gate failed.","No candidate or successor was authorized."],
    }
    (out/"provenance.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")


def write_checksums(out: Path) -> None:
    paths=sorted(p for p in out.iterdir() if p.is_file() and p.name!="SHA256SUMS")
    lines=[f"{sha256(p)}  {p.name}" for p in paths]
    (out/"SHA256SUMS").write_text("\n".join(lines)+"\n",encoding="utf-8")



def validate_output_directory(out: Path) -> None:
    children=list(out.iterdir())
    require(all(child.is_file() and not child.is_symlink() for child in children), f"staged output contains non-regular child: {out}")
    names={child.name for child in children}
    require(names == EXPECTED_OUTPUT_NAMES, f"output file coverage mismatch: missing={EXPECTED_OUTPUT_NAMES-names}, extra={names-EXPECTED_OUTPUT_NAMES}")
    require(sum(child.suffix==".tsv" for child in children)==33, "panel TSV coverage != 33")
    for stem in FIGURE_STEMS:
        pdf=out/f"{stem}.pdf"
        require(len(re.findall(rb"/Type\s*/Page\b",pdf.read_bytes()))==1,f"PDF is not one page: {pdf.name}")
        svg=out/f"{stem}.svg"
        root=ET.parse(svg).getroot()
        require(root.attrib.get("width")=="518.4pt",f"SVG width mismatch: {svg.name} {root.attrib.get('width')}")
        svg_text=svg.read_text(encoding="utf-8")
        require("DejaVu Sans" in svg_text,f"SVG font missing: {svg.name}")
        serialized_font_sizes=[float(value) for value in re.findall(r"font-size:\s*([0-9.]+)px",svg_text)]
        require(serialized_font_sizes and min(serialized_font_sizes)>=6.0,f"serialized SVG text below 6 pt: {svg.name} {min(serialized_font_sizes,default=float('nan'))}")
        png=out/f"{stem}.png"
        with Image.open(png) as image:
            require(image.width==2880,f"PNG width mismatch: {png.name} {image.width}")
            dpi=image.info.get("dpi",(0,0))
            require(all(abs(float(value)-400)<1 for value in dpi),f"PNG DPI mismatch: {png.name} {dpi}")
            pixels=np.asarray(image.convert("RGB"))
            edge_ink=(np.any(pixels[0,:,:]<250) or np.any(pixels[-1,:,:]<250) or
                      np.any(pixels[:,0,:]<250) or np.any(pixels[:,-1,:]<250))
            require(not edge_ink,f"rendered ink reaches PNG canvas boundary: {png.name}")
    manifest_lines=(out/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    manifest={line.split("  ",1)[1]:line.split("  ",1)[0] for line in manifest_lines}
    expected_manifest=EXPECTED_OUTPUT_NAMES-{"SHA256SUMS"}
    require(set(manifest)==expected_manifest,"SHA256SUMS coverage mismatch")
    require(all(sha256(out/name)==digest for name,digest in manifest.items()),"SHA256SUMS self-check failed")
    provenance_text=(out/"provenance.json").read_text(encoding="utf-8")
    require(str(out) not in provenance_text,"provenance leaked destination path")


def assert_safe_output_path(out: Path, repo_root: Path) -> None:
    require(out.is_absolute(),f"output path is not absolute: {out}")
    require(out != repo_root and out != repo_root.parent and out != Path(out.anchor),f"unsafe output destination: {out}")
    cursor=out
    while True:
        if cursor.exists() or cursor.is_symlink():
            require(not cursor.is_symlink(),f"refusing symlink in output path: {cursor}")
        if cursor == cursor.parent:
            break
        cursor=cursor.parent


def preflight_destination(out: Path, force: bool) -> None:
    if not out.exists():
        return
    require(out.is_dir() and not out.is_symlink(),f"output destination is not a real directory: {out}")
    children=list(out.iterdir())
    # Inspect every child before any render/install operation can mutate the destination.
    unsafe=[child for child in children if child.is_symlink() or not child.is_file()]
    require(not unsafe,f"refusing non-regular output children: {unsafe}")
    unknown={child.name for child in children}-EXPECTED_OUTPUT_NAMES
    require(not unknown,f"refusing unknown files in output directory: {sorted(unknown)}")
    if not children:
        return
    require(force,f"refusing to replace nonempty output without --force: {out}")
    marker=out/"provenance.json"
    require(marker.is_file() and not marker.is_symlink(),f"refusing non-generator directory without regular provenance marker: {out}")
    marker_data=load_json(marker)
    require(marker_data.get("record_type")=="nextlat_pure_p1_wide_sweep_figure_provenance",f"refusing foreign output directory: {out}")


def remove_preflighted_flat_directory(path: Path) -> None:
    children=list(path.iterdir())
    require(all(child.is_file() and not child.is_symlink() for child in children),f"refusing unsafe cleanup: {path}")
    for child in children:
        child.unlink()
    path.rmdir()


def atomic_exchange_directories(left: Path, right: Path) -> bool:
    """Try Linux renameat2(RENAME_EXCHANGE); return False if unsupported."""
    libc=ctypes.CDLL(None,use_errno=True)
    function=getattr(libc,"renameat2",None)
    if function is None:
        return False
    function.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    function.restype=ctypes.c_int
    result=function(-100,os.fsencode(left),-100,os.fsencode(right),2)
    if result == 0:
        return True
    error=ctypes.get_errno()
    if error in {errno.EINVAL,errno.ENOSYS,errno.EOPNOTSUPP}:
        return False
    raise OSError(error,os.strerror(error),f"{left} <-> {right}")


def rollback_replace_directories(stage: Path, out: Path) -> None:
    """Install whole staged directory with rollback when exchange is unavailable."""
    backup=Path(tempfile.mkdtemp(prefix=f".{out.name}.backup-",dir=out.parent))
    backup.rmdir()
    os.replace(out,backup)
    try:
        os.replace(stage,out)
    except BaseException:
        os.replace(backup,out)
        raise
    remove_preflighted_flat_directory(backup)


def install_staged_output(stage: Path, out: Path) -> str:
    if not out.exists():
        os.replace(stage,out)
        return "atomic fresh-directory rename"
    if atomic_exchange_directories(stage,out):
        # stage now names the completely preflighted old destination.
        remove_preflighted_flat_directory(stage)
        return "atomic renameat2 directory exchange"
    rollback_replace_directories(stage,out)
    return "rollback-protected whole-directory rename fallback"


def main() -> None:
    args=parse_args()
    src=Sources(args.fsx_root,args.repo_root)
    src.load_verified()
    screen,reps,traces,controls=endpoint_data(src)
    ext=extended_data(src)
    dlms=dlms_data(src)
    inf=inference_data(src)
    src.assert_complete_manifest()
    if args.verify_only:
        print("verified 56/56 manifest-pinned inputs; endpoint screen pairs=24, rep pairs=8, wide=128, extended=195, DLMS=104; no outputs written")
        return

    repo_root=args.repo_root.resolve()
    candidate=args.output_dir if args.output_dir.is_absolute() else repo_root/args.output_dir
    out=Path(os.path.abspath(candidate))
    assert_safe_output_path(out,repo_root)
    out.parent.mkdir(parents=True,exist_ok=True)
    assert_safe_output_path(out,repo_root)
    preflight_destination(out,args.force)

    stage=Path(tempfile.mkdtemp(prefix=f".{out.name}.stage-",dir=out.parent))
    try:
        setup_style()
        figure1(stage,screen,reps)
        figure2(stage,traces,reps,ext)
        figure3(stage,dlms)
        figure4(stage,inf,ext,dlms,reps)
        supplementary1(stage,screen,controls)
        supplementary2(stage,ext)
        supplementary3(stage,ext)
        supplementary4(stage,ext)
        supplementary5(stage,traces,reps,ext)
        contracts,_=supplementary6(stage,src)
        write_readme(stage)
        write_provenance(stage,src,contracts)
        write_checksums(stage)
        for path in stage.iterdir():
            path.chmod(0o644)
        stage.chmod(0o755)
        validate_output_directory(stage)
        install_method=install_staged_output(stage,out)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    print(f"wrote 66 transactionally validated files to {out} via {install_method} (10 figures × 3 formats, 33 panel TSVs, README, provenance, SHA256SUMS)")


if __name__=="__main__":
    main()
