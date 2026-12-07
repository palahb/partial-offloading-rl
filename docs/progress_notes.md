# Notes for the progress report (state on 27 Nov 2026)

Every number below comes from files in `results/`. Rerun `scripts/make_plots.py`
after any new experiment and recheck these numbers before they go into the report.

Code: https://github.com/palahb/partial-offloading-rl (first push 28 Nov 2026, commit 6a1104b)

## What is done

- Gymnasium environment `offload_sim/env.py` with 4 scenarios (configs/*.yaml).
- 13 sanity tests pass (`python -m pytest tests`): hand-computed local and server
  delay/energy, split normalisation, queue draining, episode length, server failure,
  greedy optimality over its own candidates, determinism under a fixed seed.
- 4 baselines on 4 scenarios x 3 seeds x 10 episodes (`results/baselines/`).
- TD3 with softmax head and TD3 with post-hoc normalisation head, stable scenario,
  3 seeds x 150k steps each (`results/train/`), about 33 min per run, 6 runs in parallel
  on a laptop CPU (i7-9750H), one thread each.

## Main results, stable scenario (mean ± std over 3 seeds)

See `results/summary.md` for all scenarios.

| Policy | Success | Delay (s) | Energy (J) |
|---|---|---|---|
| Local only | 0.116 ± 0.013 | 3.400 ± 0.215 | 1.102 ± 0.015 |
| Best server | 0.026 ± 0.005 | 10.679 ± 0.165 | 0.058 ± 0.005 |
| Random split | 0.135 ± 0.042 | 5.259 ± 4.047 | 0.157 ± 0.013 |
| Greedy | 0.899 ± 0.008 | 0.528 ± 0.013 | 0.198 ± 0.005 |
| TD3 + softmax | 0.951 ± 0.001 | 0.597 ± 0.086 | 0.153 ± 0.026 |
| TD3 + normalize | 0.958 ± 0.002 | 0.545 ± 0.050 | 0.160 ± 0.012 |

## Observations worth discussing

1. Both TD3 variants pass greedy after about 50k steps: about 5 points higher
   success rate and about 20% less device energy. Greedy has a slightly lower average delay.
2. Why TD3 beats a greedy policy that knows the model exactly
   (`results/policy_behaviour.txt`): greedy picks from only 7 coarse candidate
   splits and always runs the device at full clock. TD3 splits most tasks into
   3 or 4 pieces with fine-grained shares and runs the local CPU at about 70%
   of its max clock when it uses it. So part of the gap comes from greedy's small
   candidate set. A stronger greedy (finer grid or a small optimiser per task)
   is a fair next baseline and could close the gap. Say this in the report.
3. Best server collapses (2.6% success) because sending everything to one
   server builds an unbounded queue. This shows why queue-aware splitting matters.
4. Softmax vs post-hoc normalisation: no clear difference in our setting
   (0.951 vs 0.958). D3PG reports that plain TD3 with forced normalisation does
   poorly. Possible reasons: our env is smaller (4 split dims vs more in the
   paper), our normalize head uses sigmoid before normalising (bounded and
   smooth), and our exploration noise acts on raw outputs before the head. This
   is a preliminary result with 3 seeds on one scenario only.
5. Average delay is sensitive to rare queue blow-ups (see random split std),
   so the success rate is the more reliable headline metric. A median or
   95th percentile delay could be added later.

## Design differences from D3PG (state them as deliberate simplifications)

- The agent controls the device CPU frequency, not the server frequencies, and
  energy is device-side only.
- Fixed 200-step episodes instead of ending when a server overloads.
- Linear normalised reward terms instead of log terms.
- Server background load from other users is added explicitly.
- Shares below 1% are dropped before execution.
- Smaller networks (256x256) than the paper (256-512-256), chosen after timing
  both on the laptop (about 2.5x faster).

## Not done yet (plan until 28 Dec)

- TD3 on the other three scenarios (baselines there are done).
- Dirichlet head (D3PG-style) as a stretch goal.
- Stronger greedy baseline; reward weight sensitivity; more seeds if time allows.
- Demo video, final report.

## Candidate references (all real, check each before citing)

- Ale et al., D3PG, IEEE IoT-J 9(19), 2022 (docs/D3PG_Ale2022.pdf)
- Lillicrap et al., Continuous control with deep RL (DDPG), ICLR 2016
- Fujimoto, van Hoof, Meger, Addressing function approximation error in
  actor-critic methods (TD3), ICML 2018
- Ale et al., Delay-aware and energy-efficient computation offloading in MEC
  using DRL, IEEE TCCN 7(3), 2021
- Wu et al., Dynamic RAN slicing for service-oriented vehicular networks via
  constrained learning, IEEE JSAC 39(7), 2021 (softmax for proportional actions)
- Hausknecht and Stone, Deep RL in parameterized action space, ICLR 2016
- Mao et al., A survey on mobile edge computing: the communication perspective,
  IEEE COMST 19(4), 2017
- Huang et al., hybrid action space DRL for offloading in SAGINs, IEEE JSAC 42(5):1029-1043, 2024,
  doi 10.1109/JSAC.2024.3365899 (metadata from Crossref, abstract from arXiv 2401.01140)
- Wang et al., multi-agent RL with hybrid decision space in MEC, Ad Hoc Networks 166:103671, 2025,
  doi 10.1016/j.adhoc.2024.103671 (metadata from Crossref; content from a search snippet, read the abstract)
- Jin et al., multi-server edge offloading in industrial Internet, Scientific Reports 14:27813, 2024,
  doi 10.1038/s41598-024-79464-2 (metadata from Crossref; content from a search snippet, read the abstract)

## Final experiments (3-4 Dec 2026)

All numbers from `results/summary.csv` (mean over 3 seeds, 10 test episodes per seed).
New pieces: Greedy+ and Greedy+ give-up baselines (`offload_sim/baselines.py`),
95th percentile delay per episode (`offload_sim/evaluate.py`), Dirichlet head
(`agents/td3.py`), TD3 on all four scenarios, re-evaluation of all agents with
`scripts/eval_agents.py`.

Deadline success rate / p95 delay (s):

| Policy | Stable | Fluctuating | More devices | Server failure |
|---|---|---|---|---|
| Greedy | 0.899 / 0.94 | 0.608 / 2.5 | 0.516 / 1.6 | 0.722 / 1.4 |
| Greedy+ | 0.954 / 0.82 | 0.642 / 2.1 | 0.539 / 1.4 | 0.785 / 1.3 |
| Greedy+ give-up | 0.957 / 4.4 | 0.733 / 144 | 0.639 / 80 | 0.815 / 62 |
| TD3 + softmax | 0.951 / 0.81 | 0.659 / 166 | 0.835 / 17 | 0.764 / 31 |
| TD3 + normalize | 0.958 / 0.80 | 0.619 / 149 | 0.769 / 30 | 0.852 (std 0.087) / 3.6 |
| TD3 + Dirichlet | 0.947 / 0.81 | 0.636 / 59 | 0.744 / 66 | 0.752 / 30 |

Findings:

1. Stable: Greedy+ (per-task equal-finish split, device speed chosen from 10
   levels) matches TD3 on deadlines (0.954) with about half the energy (0.084 J
   vs 0.15-0.16 J). So TD3's lead over the old greedy came from greedy's seven
   coarse candidates, as suspected in the progress report.
2. Harder scenarios: TD3 learned to give up on some tasks. Checked with an
   episode trace: every task with delay > 10 s was run fully local at the lowest
   speed (0.1), so device queues grow to minutes. Those tasks miss anyway, cost
   almost no energy and leave the servers free. The reward caps the delay
   penalty at 2x deadline, which makes this cheap. Average and p95 delay explode.
3. Greedy+ give-up applies the same rule by hand (if no option meets the
   deadline, run local at minimum speed). It beats TD3 on fluctuating (0.733 vs
   0.659) but TD3 softmax is clearly better on more devices (0.835 vs 0.639).
   Server failure: TD3 normalize 0.852 but one seed is at 0.752, so no clear win.
4. Heads: softmax, normalize and Dirichlet are close on stable; on the harder
   scenarios neither softmax nor normalize wins everywhere.
5. More devices training curves are still rising at 150k steps.

Possible reading for the report: whether "giving up" is acceptable depends on
the application; a deadline-only metric rewards it. A delay cap closer to the
deadline or a penalty on queue length would discourage it (not tested).

Dirichlet on all scenarios (6 Dec 2026): 9 more runs (3 scenarios x 3 seeds,
150k steps). Dirichlet is never the best head. Fluctuating 0.636 +- 0.076
(softmax 0.659, normalize 0.619), more devices 0.744 +- 0.023 (softmax 0.835),
server failure 0.752 +- 0.023 (normalize 0.852 +- 0.087). No head wins
everywhere, so the D3PG claim that avoiding normalisation helps is not
reproduced here (small setting, 3 seeds).
