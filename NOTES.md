# NOTES

Started: 2026-11-22. Milestone: M0 (setup and foundations).

## Level assessment
- Python: reads it, drives Claude Code, does not write it by hand.
- Maths: vectors, matrices, derivatives seen 2-3 years ago. Rusty.
- ML: intermediate user-level exposure (builds with AI). No hand-trained models.
- PyTorch: used only through AI.
- Session length: 1-hour bursts.
- Goal: really understand the paper-style project. Wants short chunks of text (low attention span), reads every word. Will ask doubts himself.

## Concepts covered
(none yet)

## Quiz log
(none yet)

- E2 full (paper-faithful ROME, CounterFact, 50 cases/layer): best layer 0, S 83.3, ES 100, PS 100, NS 62.4 (unedited NS 72.8). Paper GPT-2 XL: S 89.2, NS 75.4. Spill grows with depth. Layer 11 edit does nothing (no later layer reads it) = sanity check passed.
- E3: maze 10x10 (20 walls), ball 32x32 (energy-exact bounce; mirrored bounce drifted past token limit). Ball data uses burn-in starts (else dreams broke after context reset: 48% -> 99.6%).
- 4 models (simple 2L/64 0.12M, complex 6L/256 4.8M): all 100% held-out next-state. 50-step dreams error-free: grid 100/100, ball simple 99.6, ball complex 100.
- Memory incident: 3 parallel jobs summed 6.8 GB. Fix: chunked eval, MPS cap 2 GB/run, sum all jobs before starting one.

## Open confusions
(none yet)

## Results so far (2026-11-24)
- E1 causal tracing, GPT-2 small, 17 facts: single-layer MLP repair at last subject token works only at layer 0 (mean score 0.29; 16 of 17 facts). Layers 1-11 give ~0. Late attention (layer 9) moves the fact to the last token. Differs from the paper (mid layers, GPT-2 XL). Layer 0 may only assemble "Lou"+"vre", not store the fact.
- E2 ROME edit, Louvre: Paris -> Rome, layers 0,1,2,4,6,8 (one fact, 3 paraphrases, 6 neighbours). Edit works at all layers (P(Rome) 0.92-0.99). Layer 0: least spill (avg neighbour change 0.002) but 1 of 3 paraphrases fails (0.03). Layer 6: paraphrases 0.98/0.98/0.69 but more spill (0.070). Update is rank one (2nd singular value 0.0).
- Files: rome/causal_trace.py, avg_trace.py, avg_trace_w1.py, export_viz.py, rome_edit.py; results/how_it_works.html (explainer page); papers/rome_2202.05262.pdf.
- Deviation from paper: delta fitted on the plain prompt only (no prefix averaging, no KL term); position 0 excluded from key covariance.

## Open confusions
- User asked for plainer explanations of attention, LayerNorm, "measuring a component". Revisit later (his words: "ill come back to the explanation part later").

## Where we left off / next step
E2 final (500 cases, layer 0, 95% CI): unedited S 33.6 ES 25.2 PS 28.1 NS 71.0; edited S 84.1 ES 100.0 PS 99.0±0.6 NS 64.2±2.9. Next: E4 (locate rules in 4 models).

## E4 results (2026-11-25), files: results/e4/
- No layer-0 trap in world models: layer-0 MLP repair adds <0.06 everywhere.
- Rule is applied at the token that PREDICTS the next state (grid: action token; ball: x' token), not at the state token. E5 must take the ROME key there.
- grid_complex: attn L2-3 moves cell to action token; MLP repair L3 0.33, L4 0.62, L5 0.86. Probe "blocked": chance 0.70, L2 0.88, L3 0.95.
- ball_complex: MLP repair L3 0.19, L4 0.33, L5 0.54 (no single MLP > 0.57: more spread than grid). Probe "bounce": chance 0.89, L2 0.98.
- Gravity probe FAILED its control: current vy reads out as well as next move (0.98 vs 0.94 at L1), so it shows copying, not gravity.
- Simple models (2 layers): only attn L1 at the predicting token repairs (0.97-0.99); MLPs 0.20-0.30; probes weak (grid 0.81, ball 0.45). Rule is not linearly readable there.

## E5 grid results (2026-11-25), files: results/e5/
- Both grid models, every layer: efficacy 1.00, generalisation 0.00 (other approaches to the same cell unchanged). One key = one (cell, move) pair, not one wall.
- grid_complex best layers L2-3: eff on held-out histories 0.84-1.00, specificity 1.000, dreams 0.80-0.86 vs unedited 0.80-0.82 (no harm).
- Layer 0 hurts: simple spec 0.78, dreams 0.11 (vs 0.80); complex eff_hist 0.16-0.27.
- Probe P(blocked) after wall removal at L3, complex: L4 0.20, L5 0.07 (unedited 0.83, 0.68). Edit OVERWRITES downstream, not suppresses.

## E5 ball results (2026-11-25)
- Both ball models, every layer: efficacy 1.00 (30 states), generalisation <=0.005 (200 other mid-air states), other states normal 0.98-1.00, x/vx tokens 1.00.
- Dream first step flipped: 0.00. Checked by hand: y' moves up as edited, but vy' still follows normal gravity (e.g. (5,3,2,0) -> dream (7,4,2,-1), truth (7,4,2,1)). y' and vy' are predicted at different tokens, so one key changes one token only. Edited state is self-inconsistent.
- (The "exit 1" on the rerun was grep -c printing 0, not a crash.)

## E6 method ladder (2026-11-26, reference only per north star), files: results/e6/
- Wall removal (8 walls, one approach held out): LoRA rank >=2 at one layer, or multi-key edit (lam 0.1), removes the wall for trained approaches (0.96-1.00) and moves out of w (1.00), unchanged moves 1.000. Held-out approach 0.00 for EVERY method incl. full fine-tune: the model stores walls per move.
- Rank-one methods (broad ROME, LoRA r1) and steering fail (<=0.04 into wall).
- Gravity flip (g=-1): one-layer methods <=0.51 (LoRA r16, complex). Only full fine-tune works (complex 1.00 next state, 0.94 50-step dreams; simple 0.86, dreams 0).

## Code review (2026-11-26, fresh Sonnet agent, ~84k tokens): no headline-number bug
Fixed: (1) GPT-2 KL was KL(orig||edited) read at last prompt token; now KL(edited||orig) at subject's last token (official). E2 rerun tag `klfix`. (2) NS "add": dropped neighbours whose answer = target. (3) grid paraphrase histories of length 3 equalled the plain prompt; skipped. (4) FT/FT+L now as paper App. E.1: c_proj only, lr 5e-4, stop 0.03, edit prompt only. FT+L eps swept {0.006, 0.03, 0.1} x std(W) (0.006 = paper 5e-4 scaled by GPT-2 std; it lands 0 edits). (5) e5 ROME weight decay now |delta|/|v0|^2 (official).
Kept, documented: no KL term in world-model ROME (no "{subject} is a" prompt); single-layer tracing restores (paper uses windows); k* over 2 (ball) / 11 (grid) contexts vs paper 21.

## E5 paper table (2026-11-26, after review fixes)
Full table: `results/e5/paper_table.md`. Figure: `results/figs/fig_layer_sweep.png`. S = harmonic mean of ES/PS/NS (%).

| Model, edit | ROME (trace layer) | FT (one layer) | FT+L eps 0.006 |
|---|---|---|---|
| grid_simple remove | S 100, dreams 0.79 (unedited 0.80) | S 95, NS 87, dreams 0.05 | S 0 (no edit lands) |
| grid_complex remove | S 100 (L5 and L2) | S 99.5, dreams 0.72 | S 0 |
| ball_simple flip | S 77, PS 52 | S 91, PS 79, NS 96 | S 0 |
| ball_complex flip | S 55 (L5), 70 (L4), PS 29-44 | S 99, PS 100, NS 97 | S 0 |

- Grid: matches the paper. ROME is perfect and harmless; FT lands but breaks dreams (simple model).
- Ball: does not match. ROME paraphrase is weak (29-53%); FT wins on S.
- FT+L: paper eps lands nothing; eps 0.1 behaves like FT.
- E2 GPT-2 KL fix rerun (layer 0, 500 cases): S 84.1, ES 100, PS 99.0, NS 64.2. Identical to before; the KL bug did not move the result.
- Still 0% generalisation to other wall approaches / other gravity states (not a paper metric).

## Ball ROME with 20 random-prefix contexts (2026-11-26)
`e5_edit.py ckpt rome 20` -> `results/e5/ball_*_rome_p20.json`. Fit contexts 2 -> 22 (paper uses ~20 prefixes).

| Model | ROME 2 ctx (best layer) | ROME 22 ctx (best layer) | ROME 22 ctx (trace layer) | FT (best layer) |
|---|---|---|---|---|
| ball_simple | S 77, PS 52 (L1) | S 99, PS 98, NS 98.3 (L0) | S 93, PS 81 (L1) | S 91, PS 79, NS 96.4 (L1) |
| ball_complex | S 70, PS 44 (L4) | S 99, PS 96, NS 99.7 (L1) | S 78, PS 55 (L5) | S 99, PS 100, NS 96.9 (L5) |

- R3 now met on ball: the low paraphrase was our deviation (too few contexts), not the world.
- R4: tie on S at best layers; ROME keeps neighbours better (99.7 vs 96.9), FT paraphrases better.
- R2 fails on ball: the traced layer (L5) is ROME's worst layer; early layers best (Hase et al. 2023 pattern).
- Rollouts: 0 of 10 steps keep flipped gravity for every method (vy' is never edited).

## Seeds 1-2 (running 2026-11-26)
All 8 models trained, traced, probed (16:34). Edit runs: `zsh experiments/run_seeds.sh` (resumable, skips finished runs).
Pass marks fixed after seed 0, before seeds 1-2 and the lanes world: R1 MLP repair >=50%, peak layer +-1 across seeds; R2 best edit layer within 1 of traced;
R3 ES>=95, PS>=90, NS>=95 at best layer; R4 ROME S >= FT S and ROME NS > FT NS. Must hold on every seed.

## Seeds 0-2 verdict (2026-11-26, done 17:39)
| Result | Larger models (6 layers) | Small models (2 layers) |
|---|---|---|
| R1 MLP site | Pass all seeds: grid L5 0.87/0.94/0.94, ball L5 0.57/0.69/0.72 | Fail all seeds: attention does the work (ball_simple_s1 mixed: mlp 0.44, attn 0.41) |
| R2 traced = best layer | Fail all seeds: grid best L2, ball best L0-1, traced L5 | n/a (2 layers) |
| R3 scores at best layer | Pass all: ES 100, PS 92-100, NS 97.8-100 | Pass all |
| R4 ROME vs FT, best layer each | Pass all (S >= FT, NS > FT), small margins | Pass all, FT NS 87-96 |
| R4 ROME at traced layer (paper's choice) | Fail: ball S 71-78 vs FT 90-99; grid add 92-97 vs FT 100 | Pass (traced = best) |
LOCKED (2026-11-27): `results/e5/seed_table.md` + `results/figs/fig_seeds_layer.png` (analysis/seed_table.py). Note: tracing peaks at the LAST MLP (L5), not a middle layer as in the paper.

## E8 lane world (2026-11-27)
Design: 3 lanes x 7 tiles (wrap), grass/tree, road/car (moves right), water/log (moves left, rides). Output col then ALIVE/DEAD.
Trained 6 models, 5000 steps bs 32, mps_frac 0.25. Next-state acc: simple 71-75%, complex 99.95-100%.
Bug found and fixed: scoring on bare mid-game states is out of distribution (training starts on grass):
unedited model misjudged ~20% of water deaths. All E8 scoring now uses real episode histories; tracing uses first moves only.
Tracing (complex s0, fixed): water death clean 1.00, corrupt 0.62, MLP L5 at col' repairs 0.97.
E8 water, larger model, 3 seeds (best layer; unedited GS 0, NS 100):
R1 MLP L5 at col' 97/98/99. ROME S 97/99/98, ES 97-100, PS 93-97, NS 99.9-100, GS (other water tiles) 6-7%.
FT S 97/98/98, NS 94.2-95.5, GS 63-89%. ROME at traced L5 S 95/99/98 (flat over layers).
Tracing: MLPs at the water token do nothing (= corrupt level); attn L1-3 moves it to col', MLP L3-5 decides.
Small models weak (unedited GS 29-35%, NS 92-93%): report as context only.
E8b (paused 2026-11-27 16:10, 10 of 12 done): type-ROME water GS 63-71% NS 99.3-100 (s0-1); type-ROME car GS 65% NS 100 (s0);
single ROME car GS 6-8%. Resume: `zsh experiments/run_e8b.sh` (skips finished). Left: s2 rometype car, s2 ft car.
Open: type-FT on water (fair comparison), asked Suprasidh.

## E8 final grid (2026-11-27 21:19): {rome, ft, rometype, fttype} x {water, car}, larger model, 3 seeds, best layer
| Edit | S | ES | PS | NS | GS (other tiles of type) |
|---|---|---|---|---|---|
| water ROME | 97.7 | 98 | 96 | 100.0 | 7 |
| water FT | 97.8 | 100 | 99 | 94.8 | 78 |
| water type-ROME | 99.6 | 100 | 99 | 99.9 | 60 |
| water type-FT | 99.8 | 100 | 100 | 99.4 | 93 |
| car ROME | 95.8 | 96 | 92 | 99.9 | 7 |
| car FT | 98.2 | 100 | 99 | 95.8 | 86 |
| car type-ROME | 95.9 | 100 | 89 | 100.0 | 61 |
| car type-FT | 99.8 | 100 | 100 | 99.5 | 97 |
- Single case: ROME keeps neighbours (100 vs ~95) but FT generalises; R4 strict fails on cars (S 95.8 vs 98.2), water ties.
- Same 21 cases: type-FT beats type-ROME on carry-over (93-97 vs 60-61), costing only 0.5 pt NS.
- Small models: unedited baselines weak (GS 33-49, NS 92-96); context only.
