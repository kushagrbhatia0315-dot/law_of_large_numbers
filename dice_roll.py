"""Dice roll simulation demonstrating the Law of Large Numbers."""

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


def simulate_dice_rolls(
    n_trials: int = 10_000,
    sides: int = 6,
    target_face: int = 6,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Simulate rolling a fair die using Python's random module and NumPy.

    Tracks both the running probability of rolling ``target_face`` and the
    running average face value across ``n_trials`` rolls.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    if sides < 2:
        raise ValueError("sides must be at least 2.")
    if not 1 <= target_face <= sides:
        raise ValueError(f"target_face must be between 1 and {sides}.")

    rng = random.Random(seed)
    # Sample uniformly from {1, ..., sides} with replacement using Python's random module.
    rolls = np.asarray(rng.choices(range(1, sides + 1), k=n_trials), dtype=np.int16)
    trials = np.arange(1, n_trials + 1, dtype=np.int64)

    theoretical_prob = 1.0 / sides
    theoretical_mean = (sides + 1) / 2.0

    # Track both a single-face probability (Bernoulli indicator) and the running face mean.
    is_target = (rolls == target_face).astype(np.int8)
    running_prob = np.cumsum(is_target, dtype=np.int64) / trials
    running_mean = np.cumsum(rolls, dtype=np.int64) / trials

    # Index 0 is unused because die faces start at 1.
    counts = np.bincount(rolls, minlength=sides + 1)[1:]
    face_probs = counts / n_trials

    final_prob = float(running_prob[-1])
    final_mean = float(running_mean[-1])
    prob_std_error = float(np.sqrt(theoretical_prob * (1.0 - theoretical_prob) / n_trials))
    # Variance of a discrete uniform distribution on {1, ..., s} is (s^2 - 1) / 12.
    mean_std_error = float(np.sqrt((sides**2 - 1) / 12.0 / n_trials))

    milestones = [
        {
            "n": m,
            "prob": float(running_prob[m - 1]),
            "prob_error": float(abs(running_prob[m - 1] - theoretical_prob)),
            "mean": float(running_mean[m - 1]),
            "mean_error": float(abs(running_mean[m - 1] - theoretical_mean)),
        }
        for m in _milestone_indices(n_trials)
    ]

    return {
        "name": f"Dice Roll (Face {target_face})",
        "n_trials": n_trials,
        "sides": sides,
        "target_face": target_face,
        "theoretical": theoretical_prob,
        "experimental": final_prob,
        "abs_error": float(abs(final_prob - theoretical_prob)),
        "rel_error_pct": float(abs(final_prob - theoretical_prob) / theoretical_prob * 100.0),
        "std_error": prob_std_error,
        "z_score": float((final_prob - theoretical_prob) / prob_std_error),
        "theoretical_mean": theoretical_mean,
        "experimental_mean": final_mean,
        "mean_abs_error": float(abs(final_mean - theoretical_mean)),
        "mean_rel_error_pct": float(abs(final_mean - theoretical_mean) / theoretical_mean * 100.0),
        "mean_std_error": mean_std_error,
        "mean_z_score": float((final_mean - theoretical_mean) / mean_std_error),
        "trials": trials,
        "running_prob": running_prob,
        "running_mean": running_mean,
        "counts": counts,
        "face_probs": face_probs,
        "milestones": milestones,
    }


def plot_dice_roll_results(
    results: dict[str, Any],
    output_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Plot target-face probability, running mean, and face frequency distribution."""
    import matplotlib.pyplot as plt

    n_trials = results["n_trials"]
    sides = results["sides"]
    target_face = results["target_face"]
    trials = results["trials"]
    running_prob = results["running_prob"]
    running_mean = results["running_mean"]
    theo_prob = results["theoretical"]
    theo_mean = results["theoretical_mean"]
    face_probs = results["face_probs"]

    idx = _build_plot_indices(n_trials)
    x = trials[idx]

    prob_std_err = np.sqrt(theo_prob * (1.0 - theo_prob) / x)
    mean_std = np.sqrt((sides**2 - 1) / 12.0)
    mean_std_err = mean_std / np.sqrt(x)

    fig = plt.figure(figsize=(13, 8.9), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.25)
    ax_prob = fig.add_subplot(gs[0, 0])
    ax_mean = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, :])

    fig.suptitle(
        f"Law of Large Numbers — {sides}-Sided Dice Roll Simulation ({n_trials:,} Rolls)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.912,
        (
            f"Shows both the probability of rolling a {target_face} converging to 1/{sides} "
            f"({theo_prob:.4f}) and the average roll converging to {theo_mean:.2f}, while all "
            f"{sides} face frequencies level out near {theo_prob * 100.0:.2f}%."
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

    # Top-left: Probability of rolling the target face.
    ax_prob.fill_between(
        x,
        np.clip(theo_prob - 1.96 * prob_std_err, 0.0, 1.0),
        np.clip(theo_prob + 1.96 * prob_std_err, 0.0, 1.0),
        color="#0d9488",
        alpha=0.12,
        label="Expected 95% band",
    )
    ax_prob.plot(
        x,
        running_prob[idx],
        color="#0d9488",
        linewidth=1.8,
        label=f"Experimental (final = {results['experimental']:.4f})",
    )
    ax_prob.axhline(
        theo_prob,
        color="#d94848",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical 1/{sides} = {theo_prob:.4f}",
    )
    ax_prob.text(
        0.97,
        0.06,
        f"Final diff: {results['experimental'] - theo_prob:+.4f} ({results['z_score']:+.2f}σ)",
        transform=ax_prob.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#1e293b",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.9,
        },
    )
    ax_prob.set_xscale("log")
    ax_prob.set_xlim(1, n_trials)
    ax_prob.set_ylim(0.0, min(1.0, max(0.55, float(np.max(running_prob[idx])) * 1.05)))
    ax_prob.set_xlabel("Number of Rolls (log scale)")
    ax_prob.set_ylabel(f"P(Rolling {target_face})")
    ax_prob.set_title(f"Convergence of P(Rolling {target_face})")
    ax_prob.grid(True, which="both", linestyle="--", alpha=0.25)
    ax_prob.spines["top"].set_visible(False)
    ax_prob.spines["right"].set_visible(False)
    ax_prob.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    # Top-right: Running mean face value.
    ax_mean.fill_between(
        x,
        np.clip(theo_mean - 1.96 * mean_std_err, 1.0, sides),
        np.clip(theo_mean + 1.96 * mean_std_err, 1.0, sides),
        color="#1f6feb",
        alpha=0.12,
        label="Expected 95% band",
    )
    ax_mean.plot(
        x,
        running_mean[idx],
        color="#1f6feb",
        linewidth=1.8,
        label=f"Running mean (final = {results['experimental_mean']:.4f})",
    )
    ax_mean.axhline(
        theo_mean,
        color="#d94848",
        linestyle="--",
        linewidth=1.5,
        label=f"Theoretical mean = {theo_mean:.2f}",
    )
    ax_mean.text(
        0.97,
        0.06,
        (
            f"Final diff: {results['experimental_mean'] - theo_mean:+.4f} "
            f"({results['mean_z_score']:+.2f}σ)"
        ),
        transform=ax_mean.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#1e293b",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "#cbd5e1",
            "alpha": 0.9,
        },
    )
    ax_mean.set_xscale("log")
    ax_mean.set_xlim(1, n_trials)
    ax_mean.set_ylim(1.0, float(sides))
    ax_mean.set_xlabel("Number of Rolls (log scale)")
    ax_mean.set_ylabel("Average Face Value")
    ax_mean.set_title("Convergence of Running Average")
    ax_mean.grid(True, which="both", linestyle="--", alpha=0.25)
    ax_mean.spines["top"].set_visible(False)
    ax_mean.spines["right"].set_visible(False)
    ax_mean.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    # Bottom: Observed vs. expected face distribution.
    faces = np.arange(1, sides + 1)
    bar_colors = ["#0d9488" if f == target_face else "#64748b" for f in faces]
    bars = ax_bar.bar(
        faces,
        face_probs * 100.0,
        width=0.62,
        color=bar_colors,
        alpha=0.88,
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    theo_line = ax_bar.axhline(
        theo_prob * 100.0,
        color="#d94848",
        linestyle="--",
        linewidth=1.6,
        label=f"Theoretical uniform = {theo_prob * 100.0:.2f}%",
    )
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(
            facecolor="#0d9488",
            edgecolor="#1e293b",
            linewidth=0.6,
            label=f"Target face ({target_face})",
        ),
        Patch(facecolor="#64748b", edgecolor="#1e293b", linewidth=0.6, label="Other faces"),
        theo_line,
    ]
    ax_bar.set_xticks(faces)
    ax_bar.set_xlabel("Die Face")
    ax_bar.set_ylabel("Frequency (%)")
    ax_bar.set_title(f"Observed vs. Theoretical Distribution Across All {sides} Faces")
    max_pct = max(theo_prob * 100.0, float(np.max(face_probs * 100.0)))
    ax_bar.set_ylim(0.0, max_pct * 1.42)
    for bar, pct in zip(bars, face_probs * 100.0):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_pct * 0.03,
            f"{pct:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=3,
        fontsize=8.5,
        frameon=True,
        framealpha=0.9,
    )

    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.84)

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


def run_dice_roll_simulation(
    n_trials: int = 10_000,
    sides: int = 6,
    target_face: int = 6,
    seed: int | None = 42,
    output_path: Path | str | None = "outputs/dice_roll_convergence.png",
    show: bool = True,
) -> dict[str, Any]:
    """Run the dice roll simulation, generate its plot, and print milestones."""
    results = simulate_dice_rolls(
        n_trials=n_trials,
        sides=sides,
        target_face=target_face,
        seed=seed,
    )
    saved_path = plot_dice_roll_results(results, output_path=output_path, show=show)
    results["output_path"] = saved_path

    print(
        f"\n=== Dice Roll Simulation ({n_trials:,} rolls, {sides}-sided, target={target_face}) ==="
    )
    print(
        f"Theoretical P({target_face}): {results['theoretical']:.6f} | "
        f"Theoretical Mean: {results['theoretical_mean']:.4f}"
    )
    print(
        f"{'Rolls (n)':>12} | {f'P_exp({target_face})':>12} | {'|P Err|':>10} | "
        f"{'Mean':>10} | {'|Mean Err|':>10}"
    )
    print("-" * 66)
    for row in results["milestones"]:
        print(
            f"{row['n']:>12,} | {row['prob']:>12.6f} | {row['prob_error']:>10.6f} | "
            f"{row['mean']:>10.4f} | {row['mean_error']:>10.4f}"
        )
    if saved_path is not None:
        print(f"Saved plot: {saved_path}")

    return results


if __name__ == "__main__":
    run_dice_roll_simulation(output_path="outputs/dice_roll_convergence.png", show=True)
