"""Monte Carlo estimation of pi demonstrating the Law of Large Numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _build_plot_indices(n_samples: int, max_points: int = 2500) -> np.ndarray:
    """Return sorted unique 0-based indices dense near small n and log-spaced later."""
    if n_samples <= max_points:
        return np.arange(n_samples, dtype=int)
    early = np.arange(min(200, n_samples), dtype=int)
    log_spaced = np.geomspace(1, n_samples, num=max_points).astype(int) - 1
    return np.unique(np.concatenate([early, log_spaced, np.array([n_samples - 1])]))


def _milestone_indices(n_samples: int) -> list[int]:
    """Choose readable sample-count milestones up to n_samples."""
    candidates = [10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
    milestones = [m for m in candidates if m < n_samples]
    milestones.append(n_samples)
    return milestones


def simulate_monte_carlo_pi(
    n_samples: int = 50_000,
    seed: int | None = 42,
    max_scatter_points: int = 5_000,
) -> dict[str, Any]:
    """Estimate pi by sampling uniform random points in [-1, 1] x [-1, 1].

    The ratio of points falling inside the unit circle (x^2 + y^2 <= 1) to total
    sampled points approaches pi / 4, so pi ~= 4 * (inside / total).
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    if max_scatter_points < 1:
        raise ValueError("max_scatter_points must be at least 1.")

    rng = np.random.default_rng(seed)
    # Uniformly sample points in [-1, 1] x [-1, 1] (square area = 4, inscribed unit circle area = pi).
    x = rng.uniform(-1.0, 1.0, size=n_samples)
    y = rng.uniform(-1.0, 1.0, size=n_samples)
    inside = (x * x + y * y) <= 1.0

    # Because P(inside) = pi / 4, multiplying the running hit ratio by 4 estimates pi.
    sample_counts = np.arange(1, n_samples + 1, dtype=np.int64)
    pi_estimates = 4.0 * np.cumsum(inside, dtype=np.int64) / sample_counts
    abs_errors = np.abs(pi_estimates - np.pi)

    final_estimate = float(pi_estimates[-1])
    final_abs_error = float(abs_errors[-1])
    inside_count = int(np.sum(inside))
    # Var(4 * p_hat) = 16 * (pi/4)(1 - pi/4) / n = pi * (4 - pi) / n.
    std_error = float(np.sqrt(np.pi * (4.0 - np.pi) / n_samples))
    z_score = (final_estimate - np.pi) / std_error
    rel_error_pct = final_abs_error / np.pi * 100.0

    scatter_n = min(n_samples, max_scatter_points)
    milestones = [
        {
            "n": m,
            "estimate": float(pi_estimates[m - 1]),
            "abs_error": float(abs_errors[m - 1]),
        }
        for m in _milestone_indices(n_samples)
    ]

    return {
        "name": "Monte Carlo π",
        "n_trials": n_samples,
        "theoretical": float(np.pi),
        "experimental": final_estimate,
        "abs_error": final_abs_error,
        "rel_error_pct": float(rel_error_pct),
        "std_error": std_error,
        "z_score": float(z_score),
        "inside_count": inside_count,
        "sample_counts": sample_counts,
        "pi_estimates": pi_estimates,
        "abs_errors": abs_errors,
        "scatter_x": x[:scatter_n],
        "scatter_y": y[:scatter_n],
        "scatter_inside": inside[:scatter_n],
        "scatter_n": scatter_n,
        "milestones": milestones,
    }


def plot_monte_carlo_pi_results(
    results: dict[str, Any],
    output_path: Path | str | None = None,
    show: bool = True,
) -> Path | None:
    """Plot unit-circle sampling, pi convergence curve, and log-log error decay."""
    import matplotlib.pyplot as plt

    n_samples = results["n_trials"]
    sample_counts = results["sample_counts"]
    pi_estimates = results["pi_estimates"]
    abs_errors = results["abs_errors"]

    sx = results["scatter_x"]
    sy = results["scatter_y"]
    s_inside = results["scatter_inside"]
    scatter_n = results["scatter_n"]

    idx = _build_plot_indices(n_samples)
    n_plot = sample_counts[idx]
    theo_std_err = np.sqrt(np.pi * (4.0 - np.pi) / n_plot)

    fig = plt.figure(figsize=(13.5, 7.0), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], hspace=0.42, wspace=0.26)
    ax_scatter = fig.add_subplot(gs[:, 0])
    ax_conv = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        f"Law of Large Numbers — Monte Carlo Estimation of π ({n_samples:,} Samples)",
        fontsize=14,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.905,
        (
            f"Shows random points in the square [-1, 1]² estimating π via area ratio: "
            f"π ≈ 4 × ({results['inside_count']:,} / {n_samples:,}) = {results['experimental']:.5f}. "
            f"Increasing samples narrows the spread around true π with error shrinking like 1/√n."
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

    # Left panel: Random sampling inside [-1, 1] x [-1, 1].
    point_size = 7 if scatter_n <= 2500 else 4
    ax_scatter.scatter(
        sx[s_inside],
        sy[s_inside],
        s=point_size,
        color="#1f6feb",
        alpha=0.55,
        linewidths=0,
        label="Inside circle (x² + y² ≤ 1)",
    )
    ax_scatter.scatter(
        sx[~s_inside],
        sy[~s_inside],
        s=point_size,
        color="#e67e22",
        alpha=0.55,
        linewidths=0,
        label="Outside circle",
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    ax_scatter.plot(np.cos(theta), np.sin(theta), color="#0f172a", linewidth=1.4)
    ax_scatter.set_aspect("equal", adjustable="box")
    ax_scatter.set_xlim(-1.02, 1.02)
    ax_scatter.set_ylim(-1.02, 1.02)
    ax_scatter.set_xlabel("x")
    ax_scatter.set_ylabel("y")
    scatter_subtitle = (
        f"Unit Circle Sampling ({scatter_n:,} of {n_samples:,} pts)"
        if scatter_n < n_samples
        else f"Unit Circle Sampling ({scatter_n:,} pts)"
    )
    ax_scatter.set_title(scatter_subtitle)
    ax_scatter.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        fontsize=8.5,
        frameon=True,
        markerscale=2.5,
    )

    # Top-right panel: Convergence of pi estimate.
    ax_conv.fill_between(
        n_plot,
        np.pi - 1.96 * theo_std_err,
        np.pi + 1.96 * theo_std_err,
        color="#1f6feb",
        alpha=0.10,
        label="Expected 95% band",
    )
    ax_conv.plot(
        n_plot,
        pi_estimates[idx],
        color="#1f6feb",
        linewidth=1.7,
        label=f"Estimate (final = {results['experimental']:.5f})",
    )
    ax_conv.axhline(
        np.pi,
        color="#d94848",
        linestyle="--",
        linewidth=1.5,
        label=f"True π = {np.pi:.5f}",
    )
    ax_conv.text(
        0.97,
        0.07,
        (
            f"Final diff: {results['experimental'] - np.pi:+.5f} "
            f"({results['z_score']:+.2f}σ)"
        ),
        transform=ax_conv.transAxes,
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
    ax_conv.set_xscale("log")
    ax_conv.set_xlim(1, n_samples)
    ax_conv.set_ylim(2.2, 4.1)
    ax_conv.set_xlabel("Number of Samples (log scale)")
    ax_conv.set_ylabel("Estimated Value of π")
    ax_conv.set_title("Convergence of π Estimate")
    ax_conv.grid(True, which="both", linestyle="--", alpha=0.25)
    ax_conv.spines["top"].set_visible(False)
    ax_conv.spines["right"].set_visible(False)
    ax_conv.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    # Bottom-right panel: Absolute error decay (log-log).
    # Mask exact zeros so log-scale plotting omits them cleanly.
    err_plot = np.where(abs_errors[idx] > 0, abs_errors[idx], np.nan)
    ax_err.plot(
        n_plot,
        err_plot,
        color="#1f6feb",
        linewidth=1.2,
        alpha=0.85,
        label="|π_est - π|",
    )
    ax_err.plot(
        n_plot,
        theo_std_err,
        color="#d94848",
        linestyle="--",
        linewidth=1.5,
        label="Theoretical σ = √(π(4-π)/n)",
    )
    ax_err.text(
        0.03,
        0.07,
        "Log-log slope ≈ -½:\n100× samples ≈ 10× smaller error",
        transform=ax_err.transAxes,
        ha="left",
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
    ax_err.set_xscale("log")
    ax_err.set_yscale("log")
    ax_err.set_xlim(1, n_samples)
    ax_err.set_xlabel("Number of Samples (log scale)")
    ax_err.set_ylabel("Absolute Error (log scale)")
    ax_err.set_title("Error Shrinks Roughly as 1/√n")
    ax_err.grid(True, which="both", linestyle="--", alpha=0.25)
    ax_err.spines["top"].set_visible(False)
    ax_err.spines["right"].set_visible(False)
    ax_err.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.13, top=0.83)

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


def run_monte_carlo_pi_simulation(
    n_samples: int = 50_000,
    seed: int | None = 42,
    max_scatter_points: int = 5_000,
    output_path: Path | str | None = "outputs/monte_carlo_pi.png",
    show: bool = True,
) -> dict[str, Any]:
    """Run the Monte Carlo pi simulation, generate its plot, and print milestones."""
    results = simulate_monte_carlo_pi(
        n_samples=n_samples,
        seed=seed,
        max_scatter_points=max_scatter_points,
    )
    saved_path = plot_monte_carlo_pi_results(results, output_path=output_path, show=show)
    results["output_path"] = saved_path

    print(f"\n=== Monte Carlo Estimation of π ({n_samples:,} samples) ===")
    print(f"True π: {np.pi:.6f} | Points inside circle: {results['inside_count']:,}")
    print(f"{'Samples (n)':>12} | {'π Estimate':>12} | {'|Error|':>10}")
    print("-" * 40)
    for row in results["milestones"]:
        print(f"{row['n']:>12,} | {row['estimate']:>12.6f} | {row['abs_error']:>10.6f}")
    if saved_path is not None:
        print(f"Saved plot: {saved_path}")

    return results


if __name__ == "__main__":
    run_monte_carlo_pi_simulation(output_path="outputs/monte_carlo_pi.png", show=True)
