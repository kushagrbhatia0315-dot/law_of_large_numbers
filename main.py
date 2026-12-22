"""CLI entry point for the Law of Large Numbers simulation suite."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate classic probability problems to observe the Law of Large Numbers."
        )
    )
    parser.add_argument(
        "--sim",
        choices=("all", "coin", "dice", "pi"),
        default="all",
        help="Which simulation(s) to run (default: all).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10_000,
        help="Number of trials for coin flip and dice roll simulations (default: 10000).",
    )
    parser.add_argument(
        "--pi-samples",
        type=int,
        default=50_000,
        help="Number of random points for Monte Carlo pi estimation (default: 50000).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of independent coin flip runs to overlay (default: 5).",
    )
    parser.add_argument(
        "--p-heads",
        type=float,
        default=0.5,
        help="Theoretical probability of Heads for the coin flip simulation (default: 0.5).",
    )
    parser.add_argument(
        "--sides",
        type=int,
        default=6,
        help="Number of sides on the die (default: 6).",
    )
    parser.add_argument(
        "--target-face",
        type=int,
        default=6,
        help="Die face whose probability convergence is plotted (default: 6).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Directory where PNG plots are saved (default: ./outputs).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots to disk without opening interactive chart windows.",
    )
    return parser.parse_args(argv)


def print_summary(summaries: list[dict[str, Any]]) -> None:
    """Print an experimental-vs-theoretical comparison table with standard-error context."""
    print("\n=== Final Summary (Experimental vs. Theoretical) ===")
    print(
        f"{'Simulation':<24} | {'Trials':>8} | {'Theoretical':>11} | "
        f"{'Experimental':>12} | {'|Error|':>9} | {'Rel Err':>7} | {'σ':>8} | {'z-score':>7}"
    )
    print("-" * 106)
    for item in summaries:
        print(
            f"{item['name']:<24} | {item['n_trials']:>8,} | "
            f"{item['theoretical']:>11.6f} | {item['experimental']:>12.6f} | "
            f"{item['abs_error']:>9.6f} | {item['rel_error_pct']:>6.2f}% | "
            f"{item['std_error']:>8.5f} | {item['z_score']:>+7.2f}"
        )
    print(
        "\nInterpretation note: |z-score| <= 1.96 means the final result falls within "
        "the expected 95% random fluctuation band around the theoretical value."
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)

    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")

    from simulations import (
        run_coin_flip_simulation,
        run_dice_roll_simulation,
        run_monte_carlo_pi_simulation,
    )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    show = not args.no_show
    summaries: list[dict[str, Any]] = []

    # Offset the base seed per simulation so each experiment is independent yet reproducible.
    if args.sim in ("all", "coin"):
        coin_result = run_coin_flip_simulation(
            n_trials=args.trials,
            p_heads=args.p_heads,
            num_runs=args.runs,
            seed=args.seed,
            output_path=output_dir / "coin_flip_convergence.png",
            show=show,
        )
        summaries.append(coin_result)

    if args.sim in ("all", "dice"):
        dice_result = run_dice_roll_simulation(
            n_trials=args.trials,
            sides=args.sides,
            target_face=args.target_face,
            seed=args.seed + 1 if args.seed is not None else None,
            output_path=output_dir / "dice_roll_convergence.png",
            show=show,
        )
        summaries.append(dice_result)
        summaries.append(
            {
                "name": "Dice Roll (Mean Value)",
                "n_trials": dice_result["n_trials"],
                "theoretical": dice_result["theoretical_mean"],
                "experimental": dice_result["experimental_mean"],
                "abs_error": dice_result["mean_abs_error"],
                "rel_error_pct": dice_result["mean_rel_error_pct"],
                "std_error": dice_result["mean_std_error"],
                "z_score": dice_result["mean_z_score"],
            }
        )

    if args.sim in ("all", "pi"):
        pi_result = run_monte_carlo_pi_simulation(
            n_samples=args.pi_samples,
            seed=args.seed + 2 if args.seed is not None else None,
            output_path=output_dir / "monte_carlo_pi.png",
            show=show,
        )
        summaries.append(pi_result)

    print_summary(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
