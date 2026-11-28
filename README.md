# Self-Modelling Hopfield Network

**Complementary research codebase for the MSc dissertation**  

**Standalone Hopfield-network reproduction — dissertation Chapter 5.3**  

This repository contains a standalone implementation of the self-modelling Hopfield-network experiment used in the dissertation *Natural Induction in Gene Regulatory Networks: Conditions for Transfer from Self-Modelling Networks*.

The implementation explores how repeated network relaxation and changes to the interaction structure can produce self-modelling behaviour. It is maintained separately from the main GRN induction model.

## Model overview

A Hopfield-style network consists of a state vector and an interaction/weight matrix. During relaxation, nodes are updated asynchronously **with replacement**: at each update step, one node is selected uniformly at random and updated. The same node may therefore be selected more than once before every other node has been selected.

This asynchronous-with-replacement protocol is the update procedure used for the dissertation's reported results.

```mermaid
flowchart TD
    A[Initialise network state and weights] --> B[Begin relaxation]
    B --> C[Choose one node uniformly at random]
    C --> D[Update selected node]
    D --> E{Continue relaxation?}
    E -- Yes --> C
    E -- No --> F[Record final state and measurements]
    F --> G[Apply self-modelling update, where enabled]
    G --> H[Next relaxation / experiment stage]
```

## Repository structure

| File/folder | Purpose |
|---|---|
| `self_modelling.py` | Shared self-modelling network implementation |
| `globals.py` | Shared/global experiment settings |
| `experiment1.py` | Experiment 1 entry point |
| `experiment2.py` | Experiment 2 entry point |
| `requirements.txt` | Python dependencies |
| `Experiment1A_run1`–`Experiment1B_run3` | Experiment 1 run output folders |
| `Experiment2A`, `Experiment2B` | Experiment 2 output folders |

The run folders contain the outputs associated with the dissertation experiments.

## Requirements

The repository's `requirements.txt` lists:

- `numpy`
- `matplotlib`

## Installation

```bash
git clone https://github.com/Josh999999/Self-Modelling-Hopefield-Network.git
cd Self-Modelling-Hopefield-Network

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the experiments

The repository provides two experiment entry points:

```bash
python experiment1.py
python experiment2.py
```

Check the configuration in `globals.py` and the experiment scripts before execution. The repository includes run-specific output folders, so running the scripts may create or overwrite generated results depending on the paths configured in the source.

## Update protocol and reproducibility

When reproducing the dissertation results, preserve the asynchronous update rule:

1. Select one node uniformly at random.
2. Update that node.
3. Repeat, allowing selection with replacement.

Do not substitute a synchronous update or an asynchronous sweep without replacement; these are different update protocols and would not reproduce the procedure described in the dissertation.

Record the random seed, experiment settings, and code revision for every new run.

## Dissertation relationship

This repository contains the standalone implementation discussed in §5.3. The dissertation identifies the asynchronous-with-replacement update protocol as the protocol used for all reported results in that chapter.

## References

The dissertation's theoretical background discusses Hopfield networks and self-modelling complex adaptive systems. Add the precise bibliographic reference(s) used for the implementation here if this repository is developed further.
