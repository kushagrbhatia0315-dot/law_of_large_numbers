# Law of Large Numbers

A Python project that simulates classic probability experiments to demonstrate the **Law of Large Numbers (LLN)**: as the number of independent trials increases, experimental results converge toward their theoretical values.

## Simulations Included

1. **Coin Flip (`simulations/coin_flip.py`)**
   - Uses Python's `random` module and `numpy` to simulate fair (or biased) coin flips.
   - Plots the running experimental probability of Heads converging to the theoretical probability (`p = 0.5`) across multiple independent runs, alongside a log-log absolute error curve.

2. **Dice Roll (`simulations/dice_roll.py`)**
   - Uses Python's `random` module and `numpy` to simulate rolling a fair 6-sided die.
   - Tracks both the probability of rolling a target face (default: `6`, theoretical `1/6 ≈ 0.1667`) and the running average face value (theoretical `3.5`), plus an observed-vs-theoretical distribution bar chart for faces 1–6.

3. **Monte Carlo Estimation of π (`simulations/monte_carlo_pi.py`)**
   - Uses `numpy` to sample uniformly random points in the square `[-1, 1] × [-1, 1]` and checks how many fall inside the inscribed unit circle (`x² + y² ≤ 1`).
   - Estimates π via `π ≈ 4 × (points inside circle / total points)` and plots the scatter diagram, the convergence of the estimate to `π`, and how the absolute error decreases roughly like `1 / √n`.

## Project Structure

```text
law_of_large_numbers/
├── main.py
├── requirements.txt
├── README.md
├── ANALYSIS.md            # Experimental vs. theoretical comparison & interpretation
├── simulations/
│   ├── __init__.py
│   ├── coin_flip.py
│   ├── dice_roll.py
│   └── monte_carlo_pi.py
└── outputs/               # Generated PNG plots (created on run)
```

## Analysis

See [ANALYSIS.md](ANALYSIS.md) for the full experimental-vs-theoretical comparison, milestone tables, and interpretation of convergence rate (`1/√n`) and random fluctuations for all three simulations.

## Setup

Install dependencies (NumPy and Matplotlib; `random` is in the Python standard library):

```bash
pip install -r requirements.txt
```

## Usage

Run all three simulations (saves charts to `outputs/` and opens plot windows):

```bash
python main.py
```

Common options:

```bash
# Save charts without opening interactive GUI windows
python main.py --no-show

# Run a single simulation
python main.py --sim coin
python main.py --sim dice
python main.py --sim pi

# Customize sample counts, number of overlaid coin runs, seed, and output folder
python main.py --trials 50000 --pi-samples 100000 --runs 8 --seed 42 --output-dir outputs --no-show
```

Each simulation module can also be executed directly:

```bash
python simulations/coin_flip.py
python simulations/dice_roll.py
python simulations/monte_carlo_pi.py
```
