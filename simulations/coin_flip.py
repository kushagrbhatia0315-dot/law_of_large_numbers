"""Coin flip simulation demonstrating the Law of Large Numbers."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np


def _build_plot_indices(n_trials: int, max_points: int = 2500) -> np.ndarray:
    """Return sorted unique 0-based indices dense near small n and log-spaced later."""
    if n_trials <= max_points:
        return np.arange(n_trials, dtype=int)
    early = np.arange(min(200, n_trials), dtype=int)
    log_spaced = np.geomspace(1, n_trials, num=max_points).astype(int) - 1
    return np.unique(np.concatenate([early, log_spaced, np.array([n_trials - 1])]))


def _milestone_indices(n_trials: int) -> list[int]:
    """Choose readable trial-count milestones up to n_trials."""
    candidates = [10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
    milestones = [m for m in candidates if m < n_trials]
    milestones.append(n_trials)
    return milestones


def simulate_coin_flips(
    n_trials: int = 10_000,
    p_heads: float = 0.5,
    num_runs: int = 5,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Simulate independent coin flip sequences using Python's random module and NumPy.

    Args:
        n_trials: Number of coin flips per run.
        p_heads: Theoretical probability of heads in [0, 1].
        num_runs: Number of independent runs to simulate.
        seed: Optional random seed for reproducibility.

    Returns:
        Dictionary containing trial numbers, running probabilities, errors, and milestones.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    if not 0.0 <= p_heads <= 1.0:
        raise ValueError("p_heads must be between 0 and 1.")
    if num_runs < 1:
        raise ValueError("num_runs must be at least 1.")

    rng = random.Random(seed)
    trials = np.arange(1, n_trials + 1, dtype=np.int64)
    all_running_probs = np.empty((num_runs, n_trials), dtype=np.float64)

    for run_idx in range(num_runs):
        # Model each flip as a Bernoulli(p_heads) trial: 1 = Heads, 0 = Tails.
        # random.random() is uniform on [0, 1), so values < p_heads occur with probability p_heads.
        flips = [1 if rng.random() < p_heads else 0 for _ in range(n_trials)]
        flips_arr = np.asarray(flips, dtype=np.int8)
        # Cast cumulative sum to int64 so large trial counts never overflow int8.
        all_running_probs[run_idx] = np.cumsum(flips_arr, dtype=np.int64) / trials

    primary_probs = all_running_probs[0]
    final_prob = float(primary_probs[-1])
    abs_errors = np.abs(all_running_probs - p_heads)
    mean_abs_error = np.mean(abs_errors, axis=0)
    final_abs_error = float(abs(final_prob - p_heads))
    final_std_err = float(np.sqrt(p_heads * (1.0 - p_heads) / n_trials))
    z_score = (final_prob - p_heads) / final_std_err if final_std_err > 0 else 0.0
    rel_error_pct = (final_abs_error / p_heads * 100.0) if p_heads > 0 else 0.0

    milestones = [
        {
            "n": m,
            "experimental": float(primary_probs[m - 1]),
            "abs_error": float(abs(primary_probs[m - 1] - p_heads)),
        }
        for m in _milestone_indices(n_trials)
    ]

    return {
        "name": "Coin Flip (Heads)",
        "n_trials": n_trials,
        "theoretical": p_heads,
        "experimental": final_prob,
        "abs_error": final_abs_error,
        "rel_error_pct": rel_error_pct,
        "std_error": final_std_err,
        "z_score": float(z_score),
        "heads_count": int(round(final_prob * n_trials)),
        "num_runs": num_runs,
        "trials": trials,
        "all_running_probs": all_running_probs,
        "primary_probs": primary_probs,
        "mean_abs_error": mean_abs_error,
        "milestones": milestones,
    }


def plot_coin_flip_results(
    results: dict[str, Any],
    output_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Plot running probability convergence and absolute error decay for coin flips."""
    import matplotlib.pyplot as plt

    n_trials = results["n_trials"]
    p_heads = results["theoretical"]
    trials = results["trials"]
    all_probs = results["all_running_probs"]
    primary_probs = results["primary_probs"]
    mean_abs_error = results["mean_abs_error"]
    num_runs = results["num_runs"]

    idx = _build_plot_indices(n_trials)
    x = trials[idx]
    std_err = np.sqrt(p_heads * (1.0 - p_heads) / x)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.0), dpi=150)
    fig.suptitle(
        f"Law of Large Numbers — Coin Flip Simulation ({n_trials:,} Trials)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.90,
        (
            f"Shows how the running proportion of Heads fluctuates widely over early flips, "
            f"then converges toward theoretical p = {p_heads:.2f} within the expected 95% spread "
            f"(±1.96σ) as typical error decays like 1/√n."
        ),
        ha="center",
        va="center",
        fontsize=9.2,
        color="#334155",
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "#f8fafc",
            "edgecolor": "#cbd5e1",
            "linewidth": 0.8,
        },
    )

    # Left panel: Running probability convergence.
    if num_runs > 1:
        for run_idx in range(1, num_runs):
            ax1.plot(
                x,
                all_probs[run_idx, idx],
                color="#94a3b8",
                linewidth=0.9,
                alpha=0.55,
                label="Other runs" if run_idx == 1 else None,
            )

    # For Bernoulli(p) trials, the standard error of the sample mean after n flips is sqrt(p(1-p)/n).
    band = 1.96 * std_err
    ax1.fill_between(
        x,
        np.clip(p_heads - band, 0.0, 1.0),
        np.clip(p_heads + band, 0.0, 1.0),
        color="#1f6feb",
        alpha=0.10,
        label="Expected 95% band",
    )
    ax1.plot(
        x,
        primary_probs[idx],
        color="#1f6feb",
        linewidth=1.8,
        label=f"Primary run (final = {results['experimental']:.4f})",
    )
    ax1.axhline(
        p_heads,
        color="#d94848",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical P(Heads) = {p_heads:.4f}",
    )

    ax1.text(
        0.97,
        0.06,
        (
            f"Final diff: {results['experimental'] - p_heads:+.4f} "
            f"({results['z_score']:+.2f}σ)\n"
            "Early swings cancel out as n grows"
        ),
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        color="#1e293b",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.9,
        },
    )

    ax1.set_xscale("log")
    ax1.set_xlim(1, n_trials)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Number of Trials (log scale)")
    ax1.set_ylabel("Experimental Probability of Heads")
    ax1.set_title("Convergence of Experimental Probability")
    ax1.grid(True, which="both", linestyle="--", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    # Right panel: Absolute error decay (log-log).
    primary_err = np.abs(primary_probs[idx] - p_heads)
    # Replace exact zeros with NaN so log-scale plotting skips them without warnings.
    primary_err_plot = np.where(primary_err > 0, primary_err, np.nan)
    mean_err_plot = np.where(mean_abs_error[idx] > 0, mean_abs_error[idx], np.nan)

    ax2.plot(
        x,
        primary_err_plot,
        color="#93c5fd",
        linewidth=1.0,
        alpha=0.7,
        label="Primary run |error|",
    )
    if num_runs > 1:
        ax2.plot(
            x,
            mean_err_plot,
            color="#1f6feb",
            linewidth=1.8,
            label=f"Mean |error| ({num_runs} runs)",
        )
    if 0.0 < p_heads < 1.0:
        ax2.plot(
            x,
            std_err,
            color="#d94848",
            linestyle="--",
            linewidth=1.5,
            label="Theoretical σ = √(p(1-p)/n)",
        )

    ax2.text(
        0.03,
        0.06,
        "Log-log slope ≈ -½:\n4× more trials ≈ 2× smaller error",
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        color="#1e293b",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.9,
        },
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1, n_trials)
    ax2.set_xlabel("Number of Trials (log scale)")
    ax2.set_ylabel("Absolute Error |P_exp - p| (log scale)")
    ax2.set_title("Estimation Error Shrinks as ~1/√n")
    ax2.grid(True, which="both", linestyle="--", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    fig.tight_layout(rect=[0, 0, 1, 0.85])

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def run_coin_flip_simulation(
    n_trials: int = 10_000,
    p_heads: float = 0.5,
    num_runs: int = 5,
    seed: int | None = 42,
    output_path: Path | str | None = "outputs/coin_flip_convergence.png",
    show: bool = True,
) -> dict[str, Any]:
    """Run the coin flip simulation, generate its plot, and print milestones."""
    results = simulate_coin_flips(
        n_trials=n_trials,
        p_heads=p_heads,
        num_runs=num_runs,
        seed=seed,
    )
    saved_path = plot_coin_flip_results(results, output_path=output_path, show=show)
    results["output_path"] = saved_path

    print(f"\n=== Coin Flip Simulation ({n_trials:,} trials, {num_runs} runs) ===")
    print(f"Theoretical P(Heads): {p_heads:.6f}")
    print(f"{'Trials (n)':>12} | {'P_exp(Heads)':>14} | {'|Error|':>10}")
    print("-" * 42)
    for row in results["milestones"]:
        print(f"{row['n']:>12,} | {row['experimental']:>14.6f} | {row['abs_error']:>10.6f}")
    if saved_path is not None:
        print(f"Saved plot: {saved_path}")

    return results


if __name__ == "__main__":
    run_coin_flip_simulation(output_path="outputs/coin_flip_convergence.png", show=True)
