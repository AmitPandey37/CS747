# **CS747 — Reinforcement Learning (2025)**

## **Programming Assignments**

This repository contains my solutions and reports for **CS747 (Reinforcement Learning)**, 2025 offering.

* **Assignment 1:** Multi-armed bandits — UCB, KL-UCB, Thompson Sampling; costly set-bandit; ε-greedy study
* **Assignment 2:** MDP Planning — Howard’s Policy Iteration & Linear Programming; Icy Gridworld encoding/decoding
* **Assignment 3:** Optimal Driving Control — policy design for high-speed racetrack driving (with optional CMA-ES)

> Each assignment is self-contained with its own environment & runner scripts. Please use the specified Python version per assignment.

---

## Repository layout

```
Assignment1/
  ├─ autograder.py       # visible tests for Task 1 & 2
  ├─ simulator.py        # plotting/simulation helpers
  ├─ bernoulli_bandit.py # bandit env
  ├─ set_bandit.py       # costly set-bandit env
  ├─ task1.py            # implement: UCB, KL-UCB, Thompson
  ├─ task2.py            # implement: costly bandit algorithm
  ├─ task3.py            # implement: ε-greedy + sweep & plots
  ├─ virtual-env.txt     # venv setup instructions
  └─ (any plots & report assets)
Assignment2/
  ├─ planner.py          # implement: HPI / LP (PuLP), policy eval
  ├─ encoder.py          # gridworld → MDP encoder
  ├─ decoder.py          # (MDP, Vπ/π*) + test snapshots → actions
  ├─ autograder.py       # visible checks for tasks 1 & 2
  ├─ data/               # mdp instances, solutions, gridworlds, tests
  ├─ requirements.txt    # includes PuLP==2.4
  └─ virtual-env.txt
Assignment3/
  ├─ main.py             # implement: policy(), (optional) CMA-ES hooks
  ├─ autograder.py       # grades across tracks & seeds
  ├─ requirements.txt    # uses Python 3.12.0
  ├─ highway_env/        # envs/racetrack_env.py, config, helpers
  └─ videos/             # recorded evaluations (when --render)
README.md
```

---

## Quickstart

### Python & environments

Use **separate virtual environments**:

* **Assignment 1 & 2:** Python **3.9.6** (see each `virtual-env.txt`)
* **Assignment 3:** Python **3.12.0**

Example (macOS/Linux):

```bash
# Assignment 1
cd Assignment1
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt 2>/dev/null || true  # if provided; else stdlib only
# (follow virtual-env.txt if present)

# Assignment 2
cd ../Assignment2
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Assignment 3
cd ../Assignment3
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Assignment 1 — Bandits

**Tasks**

* **Task 1 (4 marks):** Implement **UCB**, **KL-UCB**, **Thompson Sampling** in `task1.py`.
* **Task 2 (6 marks):** Costly **set-bandit** (query a set S, pay cost 1/|S|) in `task2.py`. Maximise **net reward** = reward − cost.
* **Task 3 (2 marks):** ε-greedy study for arms `[0.7, 0.6, 0.5, 0.4, 0.3]`, horizon `30000`, sweep ε ∈ \[0,1] step 0.01, average over ≥50 runs; implement in `task3.py` + plotting helpers in `simulator.py`.

**Run**

```bash
# Task 1: simulate & plots (uncomment final lines in simulator.py as needed)
python simulator.py

# Task 1: visible autograder cases
python autograder.py --task 1 --algo all
# or one at a time:
python autograder.py --task 1 --algo ucb
python autograder.py --task 1 --algo kl_ucb
python autograder.py --task 1 --algo thompson

# Task 2: get total net reward from simulator
python simulator.py  # prints/plots as configured

# Task 3: your sweep & plot (implement single_sim_task3(), simulate_task3(), task3())
python simulator.py  # after wiring task3() or:
python -c "from simulator import task3; task3()"
```

**Deliverables (A1)**
`task1.py`, `task2.py`, `task3.py`, `report.pdf` (+ plots), `references.txt`
Autograder runtime per testcase must be **< 5 minutes**.

---

## Assignment 2 — MDP Planning & Icy Gridworld

**Task 1 (5 marks):** In `planner.py`:

* Implement **Howard’s Policy Iteration (hpi)** and **Linear Programming (lp)** with **PuLP==2.4**.
* Provide **default** algorithm if `--algorithm` not supplied.
* Support `--policy pol.txt` for **policy evaluation** (print V^π, action per state).
* Input format: `--mdp <path>` (see `data/mdp/*`).
* Output: exactly **S lines**: `V(s)\tπ(s)` with ≥6 decimals; **stdout only**.

**Task 2 (5 marks):** **Icy Gridworld → MDP → Actions**

* `encoder.py --gridworld <path>` → print MDP (same format as Task 1).
* Solve with `planner.py` to get value/policy file.
* `decoder.py --mdp <mdp> --value-policy <out> --gridworld <test>` → print 5 space-separated integers (optimal actions for each snapshot).
* Follow the **stochastic movement & turning** rules exactly (see PDF), and handle **key**/**door** logic.

**Run**

```bash
# Visible checks
python autograder.py --task 1                # default algorithm on provided MDPs
python autograder.py --task 1 --algorithm all
python autograder.py --task 2                # gridworld encode/solve/decode pipeline
```

**Deliverables (A2)**
`planner.py`, `encoder.py`, `decoder.py`, `report.pdf`, `references.txt` (plus any helper files required to run).

> Notes:
>
> * Use **PuLP** for LP; write your own **HPI** (policy improvement logic by you).
> * Respect **stdout format** strictly; extra prints → autograder failure.

---

## Assignment 3 — Optimal Driving Control (Racetrack)

**Goal**: Write a policy in `policy()` (inside `main.py`) to maximise distance before termination across 6 tracks. Controls are **\[acceleration, steering] ∈ \[-1,1]²**; env provides a **13×13** binary “lane centre” grid (`obs[0]`) plus `info["speed"]`, `info["distance_covered"]`, `info["on_road"]`.
Optional: use provided **CMA-ES** skeleton to learn parameters; store learned params in `cmaes_params.json`.

**Run (no CMA-ES)**

```bash
python main.py --render
python main.py --numTracks 3 --seed 619
python main.py                   # all 6 tracks, default seed
python autograder.py             # grades (6 tracks × 2 seeds)
```

**Run (with CMA-ES)**

```bash
python main.py --train                   # learns params → cmaes_params.json
python main.py --eval --numTracks 3
python autograder.py --cmaes             # uses saved params
```

**Constraints**

* Use **Python 3.12.0** with libs from `requirements.txt`.
* **Do not** change env configs except `config["track"]`.
* Full autograder (6 tracks × 2 seeds) must finish in **≤ 6 minutes**.

**Deliverables (A3)**
`main.py`, `report.pdf`, `references.txt`, and if applicable `cmaes_params.json`.

---

## Reports & Plots

* **A1 report:** 4 plots total — 3 from Task 1 (one per algorithm) and 1 for Task 3 (regret vs ε). Discuss methods and findings; for Task 2, explain your **query-set strategy** & cost handling.
* **A2 report:** design choices in **HPI/LP**, output formatting, and your **Gridworld MDP** formulation.
* **A3 report:** features, control mapping, design iterations; if using CMA-ES, state **num\_gen**, **pop\_size**, **num\_policy\_params**, and your **fitness** definition.

---

## Reproducibility & Runtime

* Keep seeds/configs where relevant.
* Ensure all scripts run within the stated **time limits**; otherwise the grader assigns zero for those cases.
* All outputs must match the **specified formats** (especially for A2).

---

## Academic Honesty

This repository follows the course’s Academic Honesty policy. See `references.txt` in each assignment for any external resources consulted.

---

### Maintainers

* **Amit Pandey** — `amitpandey@cse.iitb.ac.in`

If you hit environment issues or autograder formatting errors, open an issue with:

* OS, Python version, command run, and a short log snippet.
