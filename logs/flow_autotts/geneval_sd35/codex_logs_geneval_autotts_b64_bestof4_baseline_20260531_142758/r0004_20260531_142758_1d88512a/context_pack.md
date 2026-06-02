# Flow AutoTTS Context Pack

Read this file first. It is the intended context budget for this round.

## Allowed First-Pass Reads

- `flow_tts_controller_implementation_spec.md`
- `flow_autotts/controllers/optimal.py`
- `flow_autotts/controllers/baselines.py`
- `flow_autotts/core/state.py`
- `flow_autotts/core/errors.py`
- `flow_autotts/experiments/geneval_sd35/harness.py`
- `flow_autotts/experiments/geneval_sd35/env.py`
- recent round summaries listed below

## Write Boundary

- Edit only `flow_autotts/controllers/optimal.py`.
- Do not edit the harness, environment, dataset loader, workflow, tests, logs, model directories, or datasets.
- Keep the controller self-contained. The workflow resets it from the template before every round.

## Context Discipline

- Do not run broad repository scans such as `find .` or unconstrained `rg` from repo root.
- Do not bulk-read raw `history.json`, raw event logs, datasets, `SD_3.5_med/`, `flow_grpo/`, `.git/`, or `logs/`.
- If a compact summary points to a concrete anomaly, inspect only the relevant small snippet from that round.
- Prefer targeted reads of the files listed above.

## Template

- `flow_autotts/controllers/optimal.template.py`

## Baseline References

These compact baseline files are injected by the workflow so the proposer can compare by nearest NFE.

### `logs/flow_autotts/geneval_sd35/train_bestof4_ode_b64_compact_baseline/aggregate_summary.json`

```json
[
  {
    "action_statistics": {
      "answer": 4.0,
      "forward": 8.0,
      "mean_nfe": 8.0,
      "spawn": 4.0
    },
    "behavior_summary": "best-of-4 deterministic ODE (spawn=4.00, forward=8.00, nfe=8.00, single_ode_nfe=2)",
    "beta": 0.0,
    "nfe": 8.0,
    "reward": 0.012,
    "reward_per_nfe": 0.0015
  },
  {
    "action_statistics": {
      "answer": 4.0,
      "forward": 20.0,
      "mean_nfe": 20.0,
      "spawn": 4.0
    },
    "behavior_summary": "best-of-4 deterministic ODE (spawn=4.00, forward=20.00, nfe=20.00, single_ode_nfe=5)",
    "beta": 0.25,
    "nfe": 20.0,
    "reward": 0.6731666666666667,
    "reward_per_nfe": 0.03365833333333333
  },
  {
    "action_statistics": {
      "answer": 4.0,
      "forward": 36.0,
      "mean_nfe": 36.0,
      "spawn": 4.0
    },
    "behavior_summary": "best-of-4 deterministic ODE (spawn=4.00, forward=36.00, nfe=36.00, single_ode_nfe=9)",
    "beta": 0.5,
    "nfe": 36.0,
    "reward": 0.8046666666666666,
    "reward_per_nfe": 0.022351851851851852
  },
  {
    "action_statistics": {
      "answer": 4.0,
      "forward": 48.0,
      "mean_nfe": 48.0,
      "spawn": 4.0
    },
    "behavior_summary": "best-of-4 deterministic ODE (spawn=4.00, forward=48.00, nfe=48.00, single_ode_nfe=12)",
    "beta": 0.75,
    "nfe": 48.0,
    "reward": 0.7965,
    "reward_per_nfe": 0.01659375
  },
  {
    "action_statistics": {
      "answer": 4.0,
      "forward": 64.0,
      "mean_nfe": 64.0,
      "spawn": 4.0
    },
    "behavior_summary": "best-of-4 deterministic ODE (spawn=4.00, forward=64.00, nfe=64.00, single_ode_nfe=16)",
    "beta": 1.0,
    "nfe": 64.0,
    "reward": 0.8118333333333333,
    "reward_per_nfe": 0.012684895833333333
  }
]
```

## Beta Target Curve

Use the first injected baseline as the beta-matched reward reference for this run.
The target NFE schedule is fixed for this experiment rather than inferred from whatever baseline row happens to be loaded.
For each beta, treat the listed target NFE as a strong alignment reference rather than the optimization target itself.
The real goal is still to push reward above the beta-matched baseline; target NFE is there to keep compute comparable.
Only beta=1.0 has a hard compute limit here: NFE must never exceed 64.

| beta | target_nfe | target_reward | baseline_behavior |
| ---: | ---: | ---: | --- | --- |
| 0.000 | 10.000 | 0.012000 | best-of-4 deterministic ODE (spawn=4.00, forward=8.00, nfe=8.00, single_ode_nfe=2) |
| 0.250 | 20.000 | 0.673167 | best-of-4 deterministic ODE (spawn=4.00, forward=20.00, nfe=20.00, single_ode_nfe=5) |
| 0.500 | 36.000 | 0.804667 | best-of-4 deterministic ODE (spawn=4.00, forward=36.00, nfe=36.00, single_ode_nfe=9) |
| 0.750 | 48.000 | 0.796500 | best-of-4 deterministic ODE (spawn=4.00, forward=48.00, nfe=48.00, single_ode_nfe=12) |
| 1.000 | 64.000 | 0.811833 | best-of-4 deterministic ODE (spawn=4.00, forward=64.00, nfe=64.00, single_ode_nfe=16) |

## Action Semantics And Likely Effects

| action | immediate NFE cost | typical use | what it changes | failure mode |
| --- | ---: | --- | --- | --- |
| `spawn(n)` | 0 | create width cheaply | more active particles at `t=0` | spawning too many weak branches that cannot be advanced or previewed |
| `forward(pid, target_time, solver)` | number of step advances | spend budget to move a branch toward cleaner states | raises time, often improves preview reliability, consumes most of the budget | blindly finishing weak branches without preview evidence |
| `preview(pid)` | 1 | buy a score/uncertainty/drift observation | creates an anchor and evidence for ranking or refinement, but does not advance time | previewing too early or too often without acting on the signal |
| `backward(anchor_id, ...)` | 0 immediate | local refinement or diversity around a promising anchor | creates new children that later need forward/preview budget | branching from weak anchors or creating children that cannot be evaluated |
| `prune(ids)` | 0 | save future budget by removing losers | permanently drops active particles | pruning too aggressively and collapsing diversity |
| `answer(rule='best_preview_score')` | 0 | terminate using best observed anchor | ends the episode without extra rollout cost | answering before enough evidence exists |
| `answer(rule='latest_active')` | auto-forward cost if needed | force-complete the deepest active branch | may spend leftover NFE to reach `t=1` | accidental budget overshoot via implicit final forward steps |

Controller design implication:
- `forward(..., solver=...)` can legally use either `euler` or `sde`; both are available controller choices.
- `forward` and `preview` are the only actions that directly spend NFE in the common path.
- `preview` is the only way to observe score/uncertainty/drift; without it, pruning and backward are evidence-poor.
- `backward` is only useful if the selected anchor is already promising enough to justify spending later NFE on its children.
- If a beta target is being underspent, the safest extra compute is usually selective late `preview`, one more `forward`, or a small local `backward` refinement that can still be evaluated before answering.

## Historical Best Near Beta Target

| beta | target_nfe | best_round | best_nfe | best_reward | delta_vs_beta_target |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0.000 | 10.000 | r0001 | 10.000 | 0.578000 | 0.566000 |
| 0.250 | 20.000 | r0003 | 20.000 | 0.645833 | -0.027333 |
| 0.500 | 36.000 | r0003 | 36.000 | 0.786333 | -0.018333 |
| 0.750 | 48.000 | r0001 | 48.000 | 0.807833 | 0.011333 |
| 1.000 | 64.000 | r0001 | 64.000 | 0.836833 | 0.025000 |

## Recent Round Frontier Comparison

| round | beta | mean_nfe | target_nfe | nfe_gap | nfe_status | reward | beta_target_reward | delta_to_beta_target | nearest_baseline_nfe | delta_to_nearest | actions |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| r0003 | 0.000 | 10.000 | 10.000 | 0.000 | on target | 0.557167 | 0.012000 | 0.545167 | 8.000 | 0.545167 | single-root preview (spawn=1.00, preview=4.00, nfe=10.00) |
| r0003 | 0.250 | 20.000 | 20.000 | 0.000 | on target | 0.645833 | 0.673167 | -0.027333 | 20.000 | -0.027333 | single-root preview (spawn=1.00, preview=5.00, prune=0.79, nfe=20.00) |
| r0003 | 0.500 | 36.000 | 36.000 | 0.000 | on target | 0.786333 | 0.804667 | -0.018333 | 36.000 | -0.018333 | preview-guided backward refinement (spawn=1.00, preview=10.00, backward=1.00, prune=1.35, nfe=36.00) |
| r0003 | 0.750 | 47.864 | 48.000 | -0.136 | under -0.1 | 0.810833 | 0.796500 | 0.014333 | 48.000 | 0.014333 | preview-guided backward refinement (spawn=1.00, preview=13.48, backward=0.97, prune=1.45, nfe=47.86) |
| r0003 | 1.000 | 63.976 | 64.000 | -0.024 | under -0.0 | 0.843000 | 0.811833 | 0.031167 | 64.000 | 0.031167 | preview-guided backward refinement (spawn=1.00, preview=17.72, backward=0.99, prune=1.53, nfe=63.98) |
| r0001 | 0.000 | 10.000 | 10.000 | 0.000 | on target | 0.578000 | 0.012000 | 0.566000 | 8.000 | 0.566000 | single-root preview (spawn=1.00, preview=4.00, nfe=10.00) |
| r0001 | 0.250 | 20.000 | 20.000 | 0.000 | on target | 0.645833 | 0.673167 | -0.027333 | 20.000 | -0.027333 | single-root preview (spawn=1.00, preview=5.00, prune=1.38, nfe=20.00) |
| r0001 | 0.500 | 36.000 | 36.000 | 0.000 | on target | 0.769500 | 0.804667 | -0.035167 | 36.000 | -0.035167 | single-root preview (spawn=1.00, preview=9.00, prune=1.48, nfe=36.00) |
| r0001 | 0.750 | 48.000 | 48.000 | 0.000 | on target | 0.807833 | 0.796500 | 0.011333 | 48.000 | 0.011333 | preview-guided backward refinement (spawn=1.00, preview=13.05, backward=0.18, prune=1.38, nfe=48.00) |
| r0001 | 1.000 | 64.000 | 64.000 | 0.000 | on target | 0.836833 | 0.811833 | 0.025000 | 64.000 | 0.025000 | preview-guided backward refinement (spawn=1.00, preview=15.29, backward=1.28, prune=1.62, nfe=64.00) |
| r0000 | 0.000 | 10.000 | 10.000 | 0.000 | on target | 0.298667 | 0.012000 | 0.286667 | 8.000 | 0.286667 | single-root preview (spawn=1.00, preview=4.00, prune=1.00, nfe=10.00) |
| r0000 | 0.250 | 20.000 | 20.000 | 0.000 | on target | 0.618667 | 0.673167 | -0.054500 | 20.000 | -0.054500 | single-root preview (spawn=1.00, preview=6.00, prune=1.52, nfe=20.00) |
| r0000 | 0.500 | 36.000 | 36.000 | 0.000 | on target | 0.768833 | 0.804667 | -0.035833 | 36.000 | -0.035833 | preview-guided backward refinement (spawn=1.00, preview=9.00, backward=1.00, prune=1.50, nfe=36.00) |
| r0000 | 0.750 | 48.000 | 48.000 | 0.000 | on target | 0.803167 | 0.796500 | 0.006667 | 48.000 | 0.006667 | preview-guided backward refinement (spawn=1.00, preview=13.08, backward=1.65, prune=1.41, nfe=48.00) |
| r0000 | 1.000 | 64.000 | 64.000 | 0.000 | on target | 0.824833 | 0.811833 | 0.013000 | 64.000 | 0.013000 | preview-guided backward refinement (spawn=1.00, preview=15.19, backward=2.78, prune=1.29, nfe=64.00) |

## Beta Opportunities

Focus first on beta regions that are still below the beta-matched baseline reward.
Use target NFE as a reference for comparability: if a beta is far below the reference compute, that may explain why it still trails baseline.

| beta | latest_round | latest_nfe | target_nfe | latest_reward | latest_vs_beta_target | near_target_best_round | near_target_best_reward | note |
| ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.250 | r0003 | 20.000 | 20.000 | 0.645833 | -0.027333 | r0003 | 0.645833 | near reference NFE but still below baseline reward |
| 0.500 | r0003 | 36.000 | 36.000 | 0.786333 | -0.018333 | r0003 | 0.786333 | near reference NFE but still below baseline reward |
| 0.750 | r0003 | 47.864 | 48.000 | 0.810833 | 0.014333 | r0003 | 0.810833 | already at/above beta-matched baseline |
| 1.000 | r0003 | 63.976 | 64.000 | 0.843000 | 0.031167 | r0003 | 0.843000 | already at/above beta-matched baseline |
| 0.000 | r0003 | 10.000 | 10.000 | 0.557167 | 0.545167 | r0001 | 0.578000 | already at/above beta-matched baseline |

## Regression Ledger

| beta | latest_round | latest_nfe | latest_reward | prev_round | prev_nfe | prev_reward | reward_delta | nfe_delta | beta_target_reward |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.000 | r0003 | 10.000 | 0.557167 | r0001 | 10.000 | 0.578000 | -0.020833 | 0.000 | 0.012000 |
| 0.250 | r0003 | 20.000 | 0.645833 | r0001 | 20.000 | 0.645833 | 0.000000 | 0.000 | 0.673167 |
| 0.500 | r0003 | 36.000 | 0.786333 | r0001 | 36.000 | 0.769500 | 0.016833 | 0.000 | 0.804667 |
| 0.750 | r0003 | 47.864 | 0.810833 | r0001 | 48.000 | 0.807833 | 0.003000 | -0.136 | 0.796500 |
| 1.000 | r0003 | 63.976 | 0.843000 | r0001 | 64.000 | 0.836833 | 0.006167 | -0.024 | 0.811833 |

Use this ledger to avoid repairing one weak beta by silently regressing a previously stronger one.
If a beta already beats or nearly matches its target baseline, prefer protecting it unless the gain elsewhere is clearly larger.

## Rejected Round Lessons

### Rejected `r0002` vs incumbent `r0001`

- rejected round: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0002_20260531_142758_1d88512a`
- incumbent reference: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0001_20260531_142758_1d88512a`
- rejection reason: candidate did not beat incumbent on fixed-target frontier score

| beta | cand_reward | inc_reward | delta_reward | cand_nfe | inc_nfe | cand_status | main_action_shift | likely lesson |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 0.000 | 0.499333 | 0.578000 | -0.078667 | 10.000 | 10.000 | aligned | forward -1.00, preview +1.00 | more preview budget did not translate into better ranking/refinement |
| 0.500 | 0.758333 | 0.769500 | -0.011167 | 36.000 | 36.000 | aligned | backward +0.78, forward -0.66, preview +0.66 | behavior change hurt reward-vs-NFE, but the exact mechanism is ambiguous |

Treat these rejected-round notes as negative evidence: avoid repeating the same action-shift pattern unless another beta clearly needs it.

## Historical Action Effects

Optimization target remains reward-NFE tradeoff; the notes below are hindsight correlations from prior controller changes, not the objective itself.
Use them to understand which action adjustments previously spent more NFE and whether that spend was productive.

| action | when increased | when decreased |
| --- | --- | --- |
| `spawn` | none | none |
| `forward` | 1 cases; mean action +1.00; mean Δreward=+0.027167; mean Δnfe=+0.00 | 3 cases; mean action -1.34; mean Δreward=+0.008667; mean Δnfe=-0.05 |
| `preview` | 2 cases; mean action +1.72; mean Δreward=+0.011500; mean Δnfe=-0.01 | 1 cases; mean action -1.00; mean Δreward=+0.027167; mean Δnfe=+0.00 |
| `backward` | 2 cases; mean action +0.89; mean Δreward=+0.009917; mean Δnfe=-0.07 | 3 cases; mean action -1.32; mean Δreward=+0.005778; mean Δnfe=+0.00 |
| `prune` | none | 2 cases; mean action -0.79; mean Δreward=+0.139667; mean Δnfe=+0.00 |

By-beta action effect summaries:

| beta | action | direction | cases | mean_action_delta | mean_delta_reward | mean_delta_nfe |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0.000 | `prune` | decrease | 1 | -1.00 | 0.279333 | 0.000 |
| 0.250 | `forward` | increase | 1 | 1.00 | 0.027167 | 0.000 |
| 0.250 | `preview` | decrease | 1 | -1.00 | 0.027167 | 0.000 |
| 0.250 | `prune` | decrease | 1 | -0.58 | 0.000000 | 0.000 |
| 0.500 | `backward` | decrease | 1 | -1.00 | 0.000667 | 0.000 |
| 0.500 | `backward` | increase | 1 | 1.00 | 0.016833 | 0.000 |
| 0.500 | `forward` | decrease | 1 | -1.00 | 0.016833 | 0.000 |
| 0.500 | `preview` | increase | 1 | 1.00 | 0.016833 | 0.000 |
| 0.750 | `backward` | decrease | 1 | -1.47 | 0.004667 | 0.000 |
| 0.750 | `backward` | increase | 1 | 0.78 | 0.003000 | -0.136 |
| 0.750 | `forward` | decrease | 1 | -0.57 | 0.003000 | -0.136 |
| 1.000 | `backward` | decrease | 1 | -1.50 | 0.012000 | 0.000 |
| 1.000 | `forward` | decrease | 1 | -2.46 | 0.006167 | -0.024 |
| 1.000 | `preview` | increase | 1 | 2.43 | 0.006167 | -0.024 |

Recent concrete examples:

| change | beta | action_delta | delta_reward | delta_nfe | note |
| --- | ---: | --- | ---: | ---: | --- |
| r0000->r0001 | 0.750 | backward -1.47 | 0.004667 | 0.000 | isolated main action change |
| r0000->r0001 | 1.000 | backward -1.50 | 0.012000 | 0.000 | isolated main action change |
| r0001->r0003 | 0.250 | prune -0.58 | 0.000000 | 0.000 | isolated main action change |
| r0001->r0003 | 0.500 | forward -1.00 | 0.016833 | 0.000 | preview +1.0, backward +1.0 |
| r0001->r0003 | 0.500 | preview +1.00 | 0.016833 | 0.000 | forward -1.0, backward +1.0 |
| r0001->r0003 | 0.500 | backward +1.00 | 0.016833 | 0.000 | forward -1.0, preview +1.0 |
| r0001->r0003 | 0.750 | forward -0.57 | 0.003000 | -0.136 | backward +0.8 |
| r0001->r0003 | 0.750 | backward +0.78 | 0.003000 | -0.136 | forward -0.6 |
| r0001->r0003 | 1.000 | forward -2.46 | 0.006167 | -0.024 | preview +2.4 |
| r0001->r0003 | 1.000 | preview +2.43 | 0.006167 | -0.024 | forward -2.5 |

## Recent History

### `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0003_20260531_142758_1d88512a`

- controller snapshot: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0003_20260531_142758_1d88512a/flow_autotts/controllers/optimal.py`
- compact summary: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0003_20260531_142758_1d88512a/proposal_results/summary.json`

```json
{
  "betas": [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0
  ],
  "budget": 64,
  "evaluated_sample_size": 500,
  "experiment": "geneval_sd35",
  "num_shards": 4,
  "rounds": [
    {
      "beta_sweep": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.5571666666666667,
          "reward_per_nfe": 0.05571666666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 15.0,
            "mean_nfe": 20.0,
            "preview": 5.0,
            "prune": 0.794,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=5.00, prune=0.79, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6458333333333334,
          "reward_per_nfe": 0.03229166666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.0,
            "forward": 26.0,
            "mean_nfe": 36.0,
            "preview": 10.0,
            "prune": 1.352,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=10.00, backward=1.00, prune=1.35, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7863333333333333,
          "reward_per_nfe": 0.02184259259259259
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.966,
            "forward": 34.382,
            "mean_nfe": 47.864,
            "preview": 13.482,
            "prune": 1.452,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.48, backward=0.97, prune=1.45, nfe=47.86)",
          "beta": 0.75,
          "nfe": 47.864,
          "reward": 0.8108333333333333,
          "reward_per_nfe": 0.016949179292929294
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.994,
            "forward": 46.258,
            "mean_nfe": 63.976,
            "preview": 17.718,
            "prune": 1.526,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=17.72, backward=0.99, prune=1.53, nfe=63.98)",
          "beta": 1.0,
          "nfe": 63.976,
          "reward": 0.843,
          "reward_per_nfe": 0.013177604166666667
        }
      ],
      "controller": "optimal",
      "controller_name": "OptimalController",
      "pareto_frontier": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.5571666666666667,
          "reward_per_nfe": 0.05571666666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 15.0,
            "mean_nfe": 20.0,
            "preview": 5.0,
            "prune": 0.794,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=5.00, prune=0.79, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6458333333333334,
          "reward_per_nfe": 0.03229166666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.0,
            "forward": 26.0,
            "mean_nfe": 36.0,
            "preview": 10.0,
            "prune": 1.352,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=10.00, backward=1.00, prune=1.35, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7863333333333333,
          "reward_per_nfe": 0.02184259259259259
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.966,
            "forward": 34.382,
            "mean_nfe": 47.864,
            "preview": 13.482,
            "prune": 1.452,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.48, backward=0.97, prune=1.45, nfe=47.86)",
          "beta": 0.75,
          "nfe": 47.864,
          "reward": 0.8108333333333333,
          "reward_per_nfe": 0.016949179292929294
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.994,
            "forward": 46.258,
            "mean_nfe": 63.976,
            "preview": 17.718,
            "prune": 1.526,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=17.72, backward=0.99, prune=1.53, nfe=63.98)",
          "beta": 1.0,
          "nfe": 63.976,
          "reward": 0.843,
          "reward_per_nfe": 0.013177604166666667
        }
      ],
      "round_id": 0
    }
  ],
  "sample_seed": 42,
  "sample_size": 500,
  "shard_index": null
}
```

### `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0001_20260531_142758_1d88512a`

- controller snapshot: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0001_20260531_142758_1d88512a/flow_autotts/controllers/optimal.py`
- compact summary: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0001_20260531_142758_1d88512a/proposal_results/summary.json`

```json
{
  "betas": [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0
  ],
  "budget": 64,
  "evaluated_sample_size": 500,
  "experiment": "geneval_sd35",
  "num_shards": 4,
  "rounds": [
    {
      "beta_sweep": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.578,
          "reward_per_nfe": 0.057800000000000004
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 15.0,
            "mean_nfe": 20.0,
            "preview": 5.0,
            "prune": 1.376,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=5.00, prune=1.38, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6458333333333334,
          "reward_per_nfe": 0.03229166666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 27.0,
            "mean_nfe": 36.0,
            "preview": 9.0,
            "prune": 1.484,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=9.00, prune=1.48, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7695,
          "reward_per_nfe": 0.021374999999999998
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.182,
            "forward": 34.952,
            "mean_nfe": 48.0,
            "preview": 13.048,
            "prune": 1.378,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.05, backward=0.18, prune=1.38, nfe=48.00)",
          "beta": 0.75,
          "nfe": 48,
          "reward": 0.8078333333333333,
          "reward_per_nfe": 0.01682986111111111
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.278,
            "forward": 48.714,
            "mean_nfe": 64.0,
            "preview": 15.286,
            "prune": 1.618,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=15.29, backward=1.28, prune=1.62, nfe=64.00)",
          "beta": 1.0,
          "nfe": 64,
          "reward": 0.8368333333333333,
          "reward_per_nfe": 0.013075520833333333
        }
      ],
      "controller": "optimal",
      "controller_name": "OptimalController",
      "pareto_frontier": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.578,
          "reward_per_nfe": 0.057800000000000004
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 15.0,
            "mean_nfe": 20.0,
            "preview": 5.0,
            "prune": 1.376,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=5.00, prune=1.38, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6458333333333334,
          "reward_per_nfe": 0.03229166666666667
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 27.0,
            "mean_nfe": 36.0,
            "preview": 9.0,
            "prune": 1.484,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=9.00, prune=1.48, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7695,
          "reward_per_nfe": 0.021374999999999998
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 0.182,
            "forward": 34.952,
            "mean_nfe": 48.0,
            "preview": 13.048,
            "prune": 1.378,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.05, backward=0.18, prune=1.38, nfe=48.00)",
          "beta": 0.75,
          "nfe": 48,
          "reward": 0.8078333333333333,
          "reward_per_nfe": 0.01682986111111111
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.278,
            "forward": 48.714,
            "mean_nfe": 64.0,
            "preview": 15.286,
            "prune": 1.618,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=15.29, backward=1.28, prune=1.62, nfe=64.00)",
          "beta": 1.0,
          "nfe": 64,
          "reward": 0.8368333333333333,
          "reward_per_nfe": 0.013075520833333333
        }
      ],
      "round_id": 0
    }
  ],
  "sample_seed": 42,
  "sample_size": 500,
  "shard_index": null
}
```

### `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0000_20260531_142758_1d88512a`

- controller snapshot: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0000_20260531_142758_1d88512a/flow_autotts/controllers/optimal.py`
- compact summary: `logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758/r0000_20260531_142758_1d88512a/proposal_results/summary.json`

```json
{
  "betas": [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0
  ],
  "budget": 64,
  "evaluated_sample_size": 500,
  "experiment": "geneval_sd35",
  "num_shards": 4,
  "rounds": [
    {
      "beta_sweep": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "prune": 1.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, prune=1.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.2986666666666667,
          "reward_per_nfe": 0.029866666666666666
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 14.0,
            "mean_nfe": 20.0,
            "preview": 6.0,
            "prune": 1.522,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=6.00, prune=1.52, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6186666666666667,
          "reward_per_nfe": 0.030933333333333334
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.0,
            "forward": 27.0,
            "mean_nfe": 36.0,
            "preview": 9.0,
            "prune": 1.496,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=9.00, backward=1.00, prune=1.50, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7688333333333334,
          "reward_per_nfe": 0.02135648148148148
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.648,
            "forward": 34.924,
            "mean_nfe": 48.0,
            "preview": 13.076,
            "prune": 1.41,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.08, backward=1.65, prune=1.41, nfe=48.00)",
          "beta": 0.75,
          "nfe": 48,
          "reward": 0.8031666666666667,
          "reward_per_nfe": 0.016732638888888887
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 2.78,
            "forward": 48.806,
            "mean_nfe": 64.0,
            "preview": 15.194,
            "prune": 1.292,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=15.19, backward=2.78, prune=1.29, nfe=64.00)",
          "beta": 1.0,
          "nfe": 64,
          "reward": 0.8248333333333333,
          "reward_per_nfe": 0.012888020833333333
        }
      ],
      "controller": "optimal",
      "controller_name": "OptimalController",
      "pareto_frontier": [
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 6.0,
            "mean_nfe": 10.0,
            "preview": 4.0,
            "prune": 1.0,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=4.00, prune=1.00, nfe=10.00)",
          "beta": 0.0,
          "nfe": 10,
          "reward": 0.2986666666666667,
          "reward_per_nfe": 0.029866666666666666
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "forward": 14.0,
            "mean_nfe": 20.0,
            "preview": 6.0,
            "prune": 1.522,
            "spawn": 1.0
          },
          "behavior_summary": "single-root preview (spawn=1.00, preview=6.00, prune=1.52, nfe=20.00)",
          "beta": 0.25,
          "nfe": 20,
          "reward": 0.6186666666666667,
          "reward_per_nfe": 0.030933333333333334
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.0,
            "forward": 27.0,
            "mean_nfe": 36.0,
            "preview": 9.0,
            "prune": 1.496,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=9.00, backward=1.00, prune=1.50, nfe=36.00)",
          "beta": 0.5,
          "nfe": 36,
          "reward": 0.7688333333333334,
          "reward_per_nfe": 0.02135648148148148
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 1.648,
            "forward": 34.924,
            "mean_nfe": 48.0,
            "preview": 13.076,
            "prune": 1.41,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=13.08, backward=1.65, prune=1.41, nfe=48.00)",
          "beta": 0.75,
          "nfe": 48,
          "reward": 0.8031666666666667,
          "reward_per_nfe": 0.016732638888888887
        },
        {
          "action_statistics": {
            "answer": 1.0,
            "backward": 2.78,
            "forward": 48.806,
            "mean_nfe": 64.0,
            "preview": 15.194,
            "prune": 1.292,
            "spawn": 1.0
          },
          "behavior_summary": "preview-guided backward refinement (spawn=1.00, preview=15.19, backward=2.78, prune=1.29, nfe=64.00)",
          "beta": 1.0,
          "nfe": 64,
          "reward": 0.8248333333333333,
          "reward_per_nfe": 0.012888020833333333
        }
      ],
      "round_id": 0
    }
  ],
  "sample_seed": 42,
  "sample_size": 500,
  "shard_index": null
}
```

