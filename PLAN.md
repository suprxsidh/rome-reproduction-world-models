# PLAN: rewriting the rules of a learned world model

**Spec card**
- NORTH STAR: reproduce the ROME paper on world models (same method, metrics, baselines). Everything else is reference.
- Question: can one rank-one weight edit (ROME) change a world rule? Does a local rule (a wall) behave differently from a global law (gravity)? Does model size matter?
- Minimum by Sunday 2026-11-29: full ROME replication on GPT-2 small, plus 2 worlds x 2 model sizes, traced, edited with ROME, measured.
- Stretch, in order: (a) fine-tuning baseline, (b) activation-steering baseline, (c) a middle model size, (d) multi-layer edit (MEMIT-style).
- Compute: laptop only (M3 MacBook Pro, shared). No process over 6 GB. Every run resumable, logs to files.
- Audience: Suprasidh and applications. Publish only if results earn it.
- Open questions:
  1. Is the deadline Sunday 2026-11-29 for the whole minimum? Recommended: yes, and the write-up may slip to the next week.
  2. Hours per day, Thursday to Sunday? Example: 1, 1, 4, 4. Recommended: at least 4 on each weekend day.

## Status

| # | Step | Status |
|---|---|---|
| E1 | Causal tracing on GPT-2 small | Done (17 facts): MLP repair works only at layer 0 |
| E2 | ROME on GPT-2 small, full replication | Done. Layer 0, 500 cases: S 84.1, ES 100.0, PS 99.0 (±0.6), NS 64.2 (±2.9). Paper XL: 89.2/100/96.4/75.4 |
| E3 | Toy worlds and 4 trained models | Done: all 4 models 100% next-state; 50-step dreams 99.6-100% error-free |
| E4 | Locate the rules in the 4 models | Done: complex grid wall at MLP L4-5, complex ball spread L3-5; simple models attention-only. See NOTES.md |
| E5 | Edit the rules | Done: every edit lands (1.00) and harms nothing, but changes ONE transition only (generalisation 0.00 wall, <0.01 gravity) |
| E6 | Method ladder (reference only) + paper baselines FT, FT+L | Done: grid ROME S 100 beats FT; ball FT beats ROME on paraphrase (see NOTES) |
| E7 | Write-up | Not started |

## E2: full GPT-2 replication

- Method as in the paper: key averaged over random text prefixes, plus a KL term that keeps the subject's other properties.
- Data: CounterFact (from the ROME authors). Run on 300 to 500 edits as an unattended overnight job.
- Metrics, each on its own: efficacy (the edit prompt prefers the new answer), paraphrase (reworded prompts prefer it), specificity (neighbour facts keep their old answer).
- Report our numbers next to the paper's GPT-2 XL numbers. The size difference goes in the notes.

## E3: worlds and models

**Worlds (all tokens, no pixels; fixed seeds)**
- Gridworld: one fixed 10x10 maze, 20 walls (13 inner), 80 free cells. A fixed maze puts the walls in the weights. 10x10 gives about 20 editable walls for error bars. Sequence: position, action, position, and so on. Built: `worlds/gridworld.py`.
- Bouncing ball: 32x32 grid, gravity 1 cell/step², reflecting walls. 81,787 distinct states in 20k episodes, too many to memorise, so gravity must be learned as a rule. Sequence: (x, y, vx, vy) per step. Built: `worlds/ball.py`.
- One visualiser that renders a sequence as a GIF.

**Models (same code, two sizes)**

| | Simple | Complex |
|---|---|---|
| Layers / width / heads | 2 / 64 / 4 | 6 / 256 / 8 |
| Weights | about 0.1 M | about 5 M |

- Gate: each model reaches at least 99% next-state accuracy on held-out data before E4. A model that fails is retrained or reported as failed, never compared.
- Also check dreamed rollouts: the model runs on its own predictions for 50 steps. Make real-vs-dreamed GIFs.

## E4: locate

- Causal tracing as in E1, adapted: corrupt the state tokens, repair one layer at a time.
- Linear probes (a small classifier that reads a fact out of the hidden state): "is there a wall at cell X", "vertical velocity".
- Question: is the wall in one place, and gravity spread out? Same answer for both sizes?

## E5: edit

- Wall: key = the state next to the wall. Target = the agent moves through it.
- Gravity: key = a mid-air state. Target = upward acceleration.
- Edit at the located layer. Also sweep all layers, as in the GPT-2 sweep.

## Metrics (E5, both sizes, many start states, mean with error bars)

| Metric | Wall | Gravity |
|---|---|---|
| Efficacy | Passes the edited cell from the edited state | Accelerates up from the edited state |
| Generalisation | Works from all directions and positions | Works from all positions and velocities |
| Specificity | Other walls still block | Bounces and sideways motion unchanged |
| Coherence | 50-step dreams stay valid under the new rule | 50-step dreams stay consistent |
| Suppress vs overwrite | Probe still sees the old wall? | Probe still sees down-gravity? |

## Schedule (draft, assumes about 1 h on weekdays and 4 h per weekend day)

| Day | Work | Runs unattended overnight |
|---|---|---|
| Wed 25 | This plan. E2 harness (CounterFact, faithful method) | E2 full eval |
| Thu 26 | E2 results. E3 gridworld + ball simulators, visualiser | - |
| Fri 27 | E3 model code; train simple models | Train complex models |
| Sat 28 | E3 gate check. E4 tracing + probes on all 4 | - |
| Sun 29 | E5 edits + metrics | - |
| Next week | E7 write-up; stretch goals | - |

## Risks

- Time is the main risk, not compute. If behind on Saturday, cut in this order: probes, the complex ball model, the E2 sample size.
- A world model fails the 99% gate: shrink the world or train longer.
- Nothing locates cleanly: train with weight decay, which gives cleaner internals.
