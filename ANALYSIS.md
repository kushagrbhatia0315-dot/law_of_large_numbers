# Simulation Analysis — Law of Large Numbers

This analysis interprets the default reproducible run (`python main.py --no-show`, base seed `42`, offset to `43` for dice and `44` for Monte Carlo π so all three experiments are statistically independent).

## Summary Comparison: Experimental vs. Theoretical

| Simulation | Trials (`n`) | Theoretical | Experimental | Absolute Error | Relative Error | Theoretical `σ` | `z`-score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coin Flip (Heads) | 10,000 | 0.500000 | 0.499000 | 0.001000 | 0.20% | 0.00500 | -0.20 |
| Dice Roll (Face 6) | 10,000 | 0.166667 | 0.167300 | 0.000633 | 0.38% | 0.00373 | +0.17 |
| Dice Roll (Mean Value) | 10,000 | 3.500000 | 3.506600 | 0.006600 | 0.19% | 0.01708 | +0.39 |
| Monte Carlo π | 50,000 | 3.141593 | 3.138560 | 0.003033 | 0.10% | 0.00734 | -0.41 |

Every primary result lands well inside the expected 95% fluctuation band (`|z| ≤ 1.96`), matching theoretical predictions closely.

---

## 1. Coin Flip Simulation

![Coin Flip Convergence Plot](outputs/coin_flip_convergence.png)

- **Comparison:** Across 10,000 fair coin flips (`seed = 42`), the primary run produced **4,990 Heads** (`0.499000`) versus the theoretical probability of **`0.500000`** — an error of `-0.001000` (`0.20%` relative error, `-0.20σ`).
- **What the milestones reveal:**
  - `n = 10`: `0.600000` (`|error| = 0.100000`)
  - `n = 50`: `0.500000` (`|error| = 0.000000`)
  - `n = 100`: `0.500000` (`|error| = 0.000000`)
  - `n = 1,000`: `0.480000` (`|error| = 0.020000`)
  - `n = 5,000`: `0.494400` (`|error| = 0.005600`)
  - `n = 10,000`: `0.499000` (`|error| = 0.001000`)
- **Interpretation:** A single run does **not** converge monotonically. Here, the primary run hit `0.5000` exactly at `n = 50` and `n = 100` purely by chance, then drifted down to `0.4800` at `n = 1,000` before settling near `0.4990`. Looking across all 5 independent runs gives the clearer statistical picture:
  - Final probabilities for the 5 runs: `0.4990`, `0.4941`, `0.5074`, `0.5032`, and `0.5036` (all within `±1.48σ` of `0.5000`).
  - Average absolute error across the 5 runs fell steadily: `0.1600` (`n = 10`) → `0.0160` (`n = 100`) → `0.0098` (`n = 1,000`) → `0.00422` (`n = 10,000`), closely tracking the theoretical `σ = √(p(1-p)/n) = 0.5 / √n` curve on the log-log error plot.
- **Did it match expectations?** Yes. It shows both that the proportion converges to `0.5` and that typical error shrinks proportionally to `1/√n` — meaning halving the error requires roughly **4× more flips**.

---

## 2. Dice Roll Simulation

![Dice Roll Convergence Plot](outputs/dice_roll_convergence.png)

- **Comparison:** Across 10,000 rolls of a fair 6-sided die (`seed = 43`):
  - **Target face (`6`):** `1,673` occurrences (`0.167300`) vs. theoretical `1/6 ≈ 0.166667` — error `+0.000633` (`0.38%` relative, `+0.17σ`).
  - **Average face value:** `3.5066` vs. theoretical `3.5000` — error `+0.0066` (`0.19%` relative, `+0.39σ`).
- **Observed distribution across all 6 faces (expected count = `1,666.7` or `16.67%` per face):**

  | Face | 1 | 2 | 3 | 4 | 5 | 6 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Count | 1,647 | 1,664 | 1,674 | 1,679 | 1,663 | 1,673 |
  | Frequency | 16.47% | 16.64% | 16.74% | 16.79% | 16.63% | 16.73% |

- **Interpretation:** Early rolls were heavily skewed — at `n = 10`, zero 6s had appeared (`0.000000`) and the average roll was only `3.0000`, which could easily trick an observer into thinking the die was unfair. By `n = 5,000` and `n = 10,000`, those early gaps were diluted by thousands of balanced rolls: every single face settled between `16.47%` and `16.79%` (at most `19.7` rolls away from `1,666.7`, or `0.20` percentage points). This also illustrates that the Law of Large Numbers governs **averages and proportions**, not just single events — the entire empirical distribution flattens toward the theoretical uniform distribution.
- **Did it match expectations?** Yes. Both `P(rolling 6)` and the sample mean stayed inside their theoretical 95% confidence envelopes once `n` grew past a few hundred rolls, and all six faces closely matched `16.67%`.

---

## 3. Monte Carlo Estimation of π

![Monte Carlo Pi Plot](outputs/monte_carlo_pi.png)

- **Comparison:** Sampling `50,000` uniform random points inside `[-1, 1] × [-1, 1]` (`seed = 44`) placed **`39,232`** points inside the inscribed unit circle (`x² + y² ≤ 1`). Because `Area(circle) / Area(square) = π / 4`:
  - `π ≈ 4 × (39,232 / 50,000) = 3.138560` vs. true `π ≈ 3.141593`.
  - Absolute error: `0.003033` (`0.10%` relative error, `-0.41σ` for `σ = √(π(4 - π)/n) ≈ 0.00734`).
- **How accuracy improved with sample size:**
  - `n = 10`: `2.800000` (`|error| = 0.341593`)
  - `n = 500`: `3.080000` (`|error| = 0.061593`)
  - `n = 1,000`: `3.068000` (`|error| = 0.073593`)
  - `n = 5,000`: `3.134400` (`|error| = 0.007193`)
  - `n = 10,000`: `3.135600` (`|error| = 0.005993`)
  - `n = 50,000`: `3.138560` (`|error| = 0.003033`)
- **Interpretation:** This simulation shows how probability can compute a purely geometric constant (`π`) without trigonometry or calculus — just counting random hits in a shape. However, the log-log error panel also reveals a key **limitation** of Monte Carlo methods: error shrinks slowly as `~1/√n` (`σ ≈ 1.642 / √n`). Gaining one extra reliable decimal digit of accuracy requires roughly **`100×` more random samples**. Even achieving `σ ≈ 0.005` takes about `(1.642 / 0.005)² ≈ 108,000` points. So while Monte Carlo is inefficient for calculating `π` itself, the exact same idea shines in high-dimensional integrals where traditional grid methods become intractable.
- **Did it match expectations?** Yes. The final estimate (`3.138560`) matched `π` to within `0.10%` (`-0.41σ`), and the absolute error followed the theoretical `1/√n` slope over more than four orders of magnitude in `n`.

---

## Key Concept: LLN ≠ Gambler's Fallacy

A common counterintuitive trap is thinking that after a streak of Heads (or ten rolls without a `6`), the opposite outcome becomes "due." These simulations do **not** self-correct by changing probabilities of future trials — every flip and roll remains completely independent. Instead, the Law of Large Numbers works by **dilution**: as `n` grows, an early imbalance (like missing a `6` in the first 10 rolls) becomes a tiny fraction of the total sample, pulling the running average and proportion steadily closer to theory.
