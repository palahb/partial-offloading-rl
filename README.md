# Learning-Based Partial Task Offloading for IoT Edge Computing

CMP764 (Next Generation IoT Applications, Hacettepe University, Fall 2026) term project.

A simulation study of partial task offloading with a constrained hybrid action:
each IoT task is split between the device and several edge servers (the shares
must sum to one), and the device also picks its own CPU frequency. A TD3 agent
with a softmax output head is compared with four non-learning baselines. The
setting follows D3PG (Ale et al., IEEE IoT-J 2022), simplified for a one-person
course project.

## Setup

PyTorch stopped publishing Intel macOS wheels after 2.2.2, which supports up to
Python 3.12, so the project pins that version. On Linux, Apple Silicon or Colab
any recent PyTorch also works.

```bash
git clone https://github.com/palahb/partial-offloading-rl.git
cd partial-offloading-rl
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

```
offload_sim/env.py        Gymnasium environment (devices, servers, channel, queues)
offload_sim/baselines.py  local only, best server, random split, greedy
offload_sim/evaluate.py   episode runner and evaluation seeds
agents/td3.py             TD3 with softmax or post-hoc normalisation head
configs/default.yaml      all environment parameters
configs/<scenario>.yaml   stable, fluctuating, more_devices, server_failure
configs/td3.yaml          agent hyperparameters
scripts/run_baselines.py  evaluate baselines on all scenarios
scripts/train.py          train TD3 on one scenario and seed
scripts/make_plots.py     summary tables and figures
scripts/inspect_policy.py what a trained agent does (splits, frequency) vs greedy
tests/test_env.py         sanity checks for the environment
results/                  CSV results and PNG figures
docs/                     reference paper
```

## Reproducing the results

```bash
python -m pytest tests                                   # environment checks
python scripts/run_baselines.py --seeds 0 1 2 --episodes 10
for s in 0 1 2; do
  python scripts/train.py --config configs/stable.yaml --head softmax   --seed $s --steps 150000 &
  python scripts/train.py --config configs/stable.yaml --head normalize --seed $s --steps 150000 &
done; wait
python scripts/make_plots.py
```

On a 6-core laptop CPU (i7-9750H) the six training runs take about 33 minutes
in parallel (one thread each). No GPU is needed; the networks are small MLPs.

## Environment in short

- N devices (default 5) and M heterogeneous edge servers (default 3, at 2.5, 4
  and 5.5 GHz). One task arrives per slot (0.25 s) from a random device.
  An episode is 200 slots.
- Task: data size 4 to 40 Mbit, 0.2 to 2 Gcycles, deadline 0.5 to 1.5 s.
- Action: split over [local, server 1..M] (non-negative, sums to 1) and the
  local CPU frequency as a fraction of the device maximum (1 GHz).
- Local piece delay: device queue + share * C / f. Server piece delay:
  max(server queue, upload time) + share * C / f_server. Upload rate from
  Shannon's formula with path loss 128.1 + 37.6 log10(d) dB and Rayleigh fading
  resampled every slot. The task succeeds if its slowest piece meets the deadline.
- Servers also get random background work from other users (60% load on average).
- Energy is device-side only: kappa * f^2 * local cycles + transmit power * upload time.
- Reward: success - 0.3 * energy / (energy of a full local run) - 0.5 * min(delay / deadline, 2).

Scenarios: `stable`; `fluctuating` (background load and task cycles follow a
sine wave with period 100 slots); `more_devices` (10 devices, tasks twice as
frequent); `server_failure` (the fastest server goes down at slot 100).

## Evaluation

Deadline success rate, average delay and average device energy per task.
Each seed is the mean over 10 evaluation episodes; tables report mean and
standard deviation over 3 seeds. Baselines and agents are evaluated on exactly
the same episode seeds (see `offload_sim/evaluate.py`).

## Reference

L. Ale, S. A. King, N. Zhang, A. R. Sattar and J. Skandaraniyam, "D3PG: Dirichlet
DDPG for Task Partitioning and Offloading With Constrained Hybrid Action Space in
Mobile-Edge Computing," IEEE Internet of Things Journal, vol. 9, no. 19,
pp. 19260-19272, 2022.
