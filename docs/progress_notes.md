# Notes for the progress report (state on 27 Nov 2026)

Every number below comes from files in `results/`. Rerun `scripts/make_plots.py`
after any new experiment and recheck these numbers before they go into the report.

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
