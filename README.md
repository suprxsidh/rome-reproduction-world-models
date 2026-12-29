# ROME on small world models

## What this is

This repo tests whether the ROME method (Meng et al. 2022) works on small transformer world models. ROME finds where a model stores a fact and edits it with a rank-one weight change. We train tiny transformers on three simulated worlds: a grid, a bouncing ball, and a lane-crossing game. We then run the four checks from the paper on each world. Pass marks were fixed after the first seed and before the multi-seed runs and the lanes world. Everything runs on a laptop. Checkpoints and data are not in the repo.

## Results (larger 6-layer models, 3 seeds)

Pass marks: R1 MLP repair at least 50%. R2 best edit layer within 1 of traced layer. R3 ES >= 95, PS >= 90, NS >= 95. R4 ROME beats FT on every seed.

| World | R1 MLP site | R2 traced = best layer | R3 ES/PS/NS | R4 ROME vs FT |
|---|---|---|---|---|
| grid | pass, 92% repair at L5 | fail, best L2 | pass, 100/100/100 | pass |
| ball | pass, 66% at L5 | fail, best L0-1 | pass, 100/95/100 | pass at best layer only |
| lanes | pass, 98% at L5 | fail, best L1-3 | pass, 98/96/100 | fail |

Repair % counts how much of the correct answer an MLP restores after noise. Scores are percent of cases.

![Best edit layer across seeds for each world](results/figs/fig_seeds_layer.png)

*Best edit layer per seed, by world.*

## Paper check on GPT-2 small

We also reimplemented ROME from the paper and ran it on GPT-2 small (500 CounterFact edits, layer 0). ES is edit success, PS is success on paraphrases, NS is neighbouring facts left correct, and S is their harmonic mean.

| Model | S | ES | PS | NS |
|---|---|---|---|---|
| GPT-2 small, unedited | 33.6 | 25.2 | 28.1 | 71.0 |
| GPT-2 small, ROME (ours) | 84.1 | 100.0 | 99.0 | 64.2 |
| GPT-2 XL, ROME (paper) | 89.2 | 100.0 | 96.4 | 75.4 |

Edits land and carry over to paraphrases, but neighbouring facts suffer more than in the paper. Tracing also differs: on 17 facts, single-layer MLP repair worked only at layer 0, not in the middle layers. We did not run the paper's fluency and consistency metrics.

## Findings

1. Rules are computed at the prediction token. In lanes, attention in layers 1-3 moves the facts to that token. MLPs in layers 3-5 then decide. MLPs at the water token do nothing.
2. Fine-tuning (FT) harms little in small world models: about 5% neighbourhood damage, against about 60% in the paper. This removes ROME's edge.

One-line claim: ROME's localisation and specificity transfer to world models. Its overall edge over fine-tuning does not, because small world models are robust to fine-tuning.

Small 2-layer models fail R1 in grid and ball. Attention does the work there.

## Not tested

- MEMIT or other batch editing methods.
- World models larger than 6 layers and 256 dimensions.
- FT+L (fine-tuning with a norm limit) in lanes. We ran it on grid and ball only.
- More than 3 seeds.
- Other worlds, or language models larger than GPT-2 small.

The lanes world is modelled on Crossy Road, not from the paper. Its results are less well checked than grid and ball.

## How to rerun

Needs Python, PyTorch, numpy and matplotlib. Run one job at a time. Training uses a lot of CPU.

```
python experiments/train_world.py --world grid --size complex --seed 0 --steps 5000
python experiments/train_world.py --world lanes --size complex --seed 0 --steps 5000 --bs 32 --mps_frac 0.25
python experiments/e4_trace.py results/ckpt/grid_complex_s0.pt
python experiments/e5_edit.py results/ckpt/grid_complex_s0.pt rome
python experiments/e5_edit.py results/ckpt/grid_complex_s0.pt ft
python experiments/e5_edit.py results/ckpt/ball_complex_s1.pt rome 20
zsh experiments/run_seeds.sh
zsh experiments/run_e8.sh
zsh experiments/run_e8b.sh
python rome/rome_full.py --layers 0 --n 500 --tag rerun
python analysis/seed_table.py
python analysis/e8_table.py
```

The shell runners assume a `.venv` in the repo root.

## Repo layout

- `worlds/`: grid, ball and lanes simulators.
- `models/gpt.py`: the small GPT.
- `experiments/`: training, tracing, edit runs, runners.
- `rome/`: ROME and tracing code for GPT-2 (paper check).
- `analysis/`: scripts that build the result tables and figures.
- `results/e4`, `e5`, `e8`: result JSON. `results/e5/seed_table.md` and `results/e8/e8_table.md` are the locked tables.
- `NOTES.md`: full results log. `E8_SPEC.md`: lanes design.

## How Claude was used

I built this project with Claude Code, and the commits credit it as co-author.

- **My part:** the goal of testing ROME on world models instead of a language model, comparing a small and a larger model on each world, the full GPT-2 replication, the lanes world idea, and the scope at each step.
- **Claude's part:** it wrote the code, ran the experiments and drafted the notes, under my direction.
- **Checks:** multiple seeds, unedited baselines and pass marks. A separate Claude review of the code found deviations from the paper. They were fixed or documented, and the GPT-2 run was repeated with the same scores. See the code review section in `NOTES.md`.

## Citations

- Meng, K., Bau, D., Andonian, A., Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. NeurIPS. arXiv:2202.05262.
- Hase, P., Bansal, M., Kim, B., Ghandeharioun, A. (2023). Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models. NeurIPS. arXiv:2301.04213.
