"""
Validation-only BMID checkpoint selector for corrected MARS.

BMID is a model-selection utility, not part of the trading architecture. It
selects a saved checkpoint using validation metrics only. Do not tune BMID
after looking at test results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_CENTERS = {
    "DJI_2024": {"return": 0.25, "sharpe": 1.80, "drawdown": 0.11},
}


def _get_center(args: argparse.Namespace) -> dict[str, float]:
    center = DEFAULT_CENTERS.get(args.dataset, DEFAULT_CENTERS["DJI_2024"]).copy()
    if args.center_return is not None:
        center["return"] = args.center_return
    if args.center_sharpe is not None:
        center["sharpe"] = args.center_sharpe
    if args.center_drawdown is not None:
        center["drawdown"] = args.center_drawdown
    return center


def load_validation_stats(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "episode",
        "validation_return",
        "validation_sharpe",
        "validation_drawdown",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df.copy()


def select_bmid_checkpoint(
    stats: pd.DataFrame,
    center: dict[str, float],
    weights: dict[str, float],
    checkpoint_root: Path,
    episode_min: int | None = None,
    episode_max: int | None = None,
) -> dict:
    candidates = stats.copy()
    if episode_min is not None:
        candidates = candidates[candidates["episode"] >= episode_min]
    if episode_max is not None:
        candidates = candidates[candidates["episode"] <= episode_max]
    if candidates.empty:
        raise ValueError("No validation checkpoints remain after the episode filters.")

    candidates["bmid_score"] = (
        -weights["return"] * (candidates["validation_return"] - center["return"]).abs()
        -weights["sharpe"] * (candidates["validation_sharpe"] - center["sharpe"]).abs()
        -weights["drawdown"] * (candidates["validation_drawdown"] - center["drawdown"]).abs()
    )
    selected = candidates.sort_values(
        ["bmid_score", "validation_drawdown", "episode"],
        ascending=[False, True, True],
    ).iloc[0]

    episode = int(selected["episode"])
    checkpoint_path = checkpoint_root / f"models_episode_{episode}"
    return {
        "selected_episode": episode,
        "checkpoint_path": str(checkpoint_path),
        "bmid_score": float(selected["bmid_score"]),
        "validation_return": float(selected["validation_return"]),
        "validation_sharpe": float(selected["validation_sharpe"]),
        "validation_drawdown": float(selected["validation_drawdown"]),
        "center": center,
        "weights": weights,
        "uses_test_data": False,
        "checkpoint_exists": checkpoint_path.exists(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a MARS checkpoint using frozen validation-only BMID."
    )
    parser.add_argument("--stats", type=Path, default=Path("result/training_validation_stats.csv"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("result"))
    parser.add_argument("--dataset", default="DJI_2024")
    parser.add_argument("--episode-min", type=int, default=None)
    parser.add_argument("--episode-max", type=int, default=None)
    parser.add_argument("--center-return", type=float, default=None)
    parser.add_argument("--center-sharpe", type=float, default=None)
    parser.add_argument("--center-drawdown", type=float, default=None)
    parser.add_argument("--weight-return", type=float, default=1.0)
    parser.add_argument("--weight-sharpe", type=float, default=0.20)
    parser.add_argument("--weight-drawdown", type=float, default=0.75)
    parser.add_argument("--output-json", type=Path, default=Path("result/bmid_selected_checkpoint.json"))
    args = parser.parse_args()

    stats = load_validation_stats(args.stats)
    center = _get_center(args)
    weights = {
        "return": args.weight_return,
        "sharpe": args.weight_sharpe,
        "drawdown": args.weight_drawdown,
    }
    selected = select_bmid_checkpoint(
        stats=stats,
        center=center,
        weights=weights,
        checkpoint_root=args.checkpoint_root,
        episode_min=args.episode_min,
        episode_max=args.episode_max,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
