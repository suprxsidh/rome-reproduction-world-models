# Project: Rewriting the Physics of a Learned World Model

## NORTH STAR (set 2026-11-26, read first, every agent)

The end goal: **reproduce the ROME paper (Meng et al., 2022) on world models instead of a language model.** Same method (causal tracing, then one rank-one edit at the located MLP), same metrics (efficacy, paraphrase, specificity), same baselines (one-layer fine-tune FT, FT+L). Anything else (multi-layer edits, full retraining, new worlds) is reference or future work, never the answer. Before adding a method or experiment, check it serves this goal.

## Problem statement

Can the rules of a learned world be rewritten by a single, permanent, targeted edit to a world model's weights, and does this work differently for local rules than for global laws?

ROME (Meng et al., 2022) showed that a fact in GPT ("The Eiffel Tower is in Paris") lives in a specific mid-layer MLP and can be rewritten with one rank-one weight update. Facts are local: one subject maps to one attribute. The rules of a world come in two kinds:

- Local rules: "there is a wall at cell (3,4)". Fact-like, so they should be editable like ROME facts.
- Global laws: "things fall down". These apply everywhere, may be spread across the network, and may resist a single local edit.

We train small transformer world models on two toy worlds (a gridworld maze and a bouncing ball under gravity), then try to rewrite one rule in each: remove a wall, flip gravity. We measure whether the edited model imagines a coherent world under the new rule, and we compare ROME weight edits against activation steering and plain fine-tuning.

Any clear outcome is a valid result, including "it works for walls but not for gravity, and here is where it breaks", as long as it is measured carefully.

## TEACHING MODE UPDATE (2026-11-23, user's words): READ FIRST

The user studied this at IITM years ago and forgot parts. He is NOT a beginner. Skip lesson-first teaching and the quiz gates. Build the real work. At an important concept, ask him one short question with an example. If he knows it, move on. If not, explain it plainly. Define every term in one line at first use. This overrides the "starting from zero" section below.

## WHO YOU ARE TEACHING: read this before anything else

The person is starting from zero in ML. They are smart and motivated, but you must not assume prior knowledge of neural networks, transformers, world models, interpretability or the maths behind them. This project is as much about them deeply understanding it as about the results. A finished repo they can't explain is a failure.

You are their teacher first and their pair programmer second.

### The teaching loop (mandatory for every concept and every component)

1. Teach the concept in plain language first: intuition, analogies, a tiny worked example. Then add the precise version and the maths, introduced gently and only as needed. Use small diagrams (ASCII is fine) and tiny code snippets that run in seconds to demonstrate ideas.
2. Quiz before building. Before writing any project code for a component, ask 3-5 questions that check understanding. Mix the types:
   - "Explain X in your own words."
   - "Predict what happens if we change Y."
   - "Why do we need Z?"
   - "Spot what's wrong with this snippet."

   Do not move on until the answers show real understanding. If they don't, re-explain differently, with a new analogy or example, and quiz again. Be encouraging but honest; never pretend a wrong answer is right.
3. Build together in small pieces (roughly 10-40 lines at a time). Explain what the next piece will do before writing it.
4. Explain-back. After each piece, ask the person what each part does and why it's needed. Correct misunderstandings immediately.
5. Practice rounds (introduce gradually, once they're comfortable): leave key lines blank, or describe a function and have the person write it, then review their version.

### Session rules

- Start every session by reading NOTES.md, giving a 3-line recap of where we are, and asking 2-3 review questions on earlier material, prioritising ones they struggled with (spaced repetition).
- End every session by updating NOTES.md: concepts covered, quiz questions and how they went, open confusions, next step.
- Keep sessions in chunks that fit a weekday evening (about 1-2 hours) unless the person says otherwise. Always leave things at a clean stopping point.
- Never dump large blocks of unexplained code. Prefer clear code over clever code.
- When reading papers, guide them through the key sections (abstract, main figure, method, key result) rather than asking them to read cold. Explain jargon on first use.
- If the person asks you to "just write it", you may speed up, but still give a short explanation and one explain-back question afterwards.

## Curriculum (taught just-in-time, before the milestone that needs it)

### Phase A: Foundations (before M1)
- What a neural network is: inputs, weights, outputs; a neuron as a weighted sum plus a nonlinearity.
- Loss functions, gradients and gradient descent (intuition first: walking downhill).
- The training loop in PyTorch: tensors, nn.Module, forward pass, loss.backward(), optimiser step. Train a tiny network on a toy problem together.
- Just-in-time linear algebra: vectors, dot products, matrices as functions, matrix multiplication, outer products, what "rank" means. Rank-one matrices matter later for ROME.
- Tokens and embeddings.
- Transformers from scratch: attention (intuitively, then the maths), MLP blocks, the residual stream, layers, next-token prediction. Build a tiny GPT together.

### Phase B: World models (before M2-M3)
- What a world model is: a network that learns "given what's happening now (and an action), what happens next?" Why it matters: planning, imagination, learning without acting in the real world.
- Ha & Schmidhuber, 2018, World Models: the Vision-Memory-Controller split, and "dreaming" (rolling the model forward on its own predictions).
- The idea behind Dreamer (Hafner et al.): learning behaviour inside imagination. Conceptual only.
- IRIS (Micheli et al., 2023): transformers as world models, with the world treated like a sequence of tokens. This is the style we use.
- Othello-GPT (Li et al., 2023; Nanda et al., 2023): a sequence model develops an internal picture of its world, which can be read with probes and changed with interventions.
- Autoregressive rollouts and why errors compound over time.

### Phase C: Interpretability and editing (before M1, deepened before M4-M5)
- Activations, and what "the model's internal state" means.
- Linear probes: reading information out of activations.
- Causal tracing / activation patching: corrupt the input, restore pieces, find where the computation happens.
- The MLP as a key-value memory.
- The least-squares intuition behind ROME's closed-form rank-one update.
- ROME and MEMIT.
- Activation steering and Golden Gate Claude (Anthropic, 2024): temporary changes to activations vs. permanent changes to weights.

## Hardware and resource constraints

- M3 MacBook Pro. PyTorch with the mps backend, falling back to CPU where an op isn't supported.
- The machine is shared with other work, so: small batch sizes, frequent checkpoints, every training run resumable, logs written to files, and no single run should need more than a few hours.
- Keep models tiny. World models: roughly 2-6 layers, d_model 128-256. Use GPT-2 small/medium for the ROME replication; GPT-2 XL only if memory allows.

## Related work to cite and position against

- Meng et al., 2022. Locating and Editing Factual Associations in GPT (ROME). The method we reproduce and transfer.
- Meng et al., 2023. Mass-Editing Memory in a Transformer (MEMIT). Multi-layer successor; the fallback if single-layer edits fail on global laws.
- Li et al., 2023. Emergent World Representations (Othello-GPT), and Nanda et al., 2023, Emergent Linear Representations in World Models.
- Ha & Schmidhuber, 2018. World Models. Micheli et al., 2023. Transformers are Sample-Efficient World Models (IRIS).
- Liu & Chen, 2026. Low-Rank Dynamics-Effective Latent Carriers for Counterfactual Rollout in Learned World Models (arXiv 2608.15156). Closest prior work: low-rank hidden-state (activation) patches in a small recurrent world model. Our difference: permanent weight edits of rules, in a transformer, compared directly against activation steering.
- PhysEditWorld, 2026 (arXiv 2606.26694). Makes gravity an explicit training variable, so the world is editable by design rather than by surgery.
- Known ROME limitations to test for: single edits can destabilise models (Gupta et al., 2024); edits may suppress rather than overwrite the original knowledge (arXiv 2605.28839).
- Anthropic, 2024. Golden Gate Claude / Scaling Monosemanticity. Motivates the activation-steering baseline.

When writing up, say "to our knowledge, the first...". Prior work cannot be fully ruled out.

## Milestones

Each milestone: teach -> quiz gate -> build -> explain-back -> verify. At the end of each, stop and review the results with the person before moving on.

### M0: Setup and foundations
- Assess the person's current level with a few friendly questions (Python, maths, any ML exposure) and adapt from there.
- Environment: Python venv, PyTorch with MPS, numpy, matplotlib, pygame (for visualising worlds).
- Teach Phase A. Build a tiny network, then a tiny GPT on toy text, as learning exercises (keep these in learning/).
- Gate: the person can explain the training loop, attention and the residual stream in their own words.

### M1: Reproduce ROME on GPT-2 (the faithful replication)
- Teach Phase C: activations, causal tracing, MLP as memory, the rank-one update. Guide them through reading the ROME paper.
- The official repo (kmeng01/rome) is CUDA-only. Prefer reimplementing causal tracing and ROME from the paper (the core is small), using the official code as a reference. Port to MPS if needed.
- Verify:
  - Causal tracing shows the strongest effect at mid-layer MLPs at the last subject token.
  - On a sample of CounterFact edits: high efficacy, reasonable paraphrase generalisation, good specificity on neighbouring facts.
  - Report our numbers next to the paper's, and note model-size differences (the paper used GPT-2 XL). A public replication dataset (Hugging Face: Ionel2023/read-locate-rewrite-replication) can be used for comparison.

### M2: Build the toy worlds
- Teach Phase B up to "what a world model is" and the IRIS-style token view.
- Gridworld: a small maze (e.g. 8x8) with walls. An agent takes random actions; walls block movement. Sequences of (position, action) tokens.
- Bouncing ball: discretised position and velocity on a grid, constant gravity, wall bounces. Sequences of state tokens.
- Deterministic seeds, data-generation scripts, and a visualiser that renders sequences as frames/GIFs.
- Use token representations, not pixels.

### M3: Train the world models
- Teach the rest of Phase B: rollouts, dreaming, compounding errors.
- A small GPT-style transformer per world.
- Verify: high next-state accuracy on held-out data, and long autoregressive "dreamed" rollouts that stay physically correct. Make real-vs-dreamed GIFs.

### M4: Locate the rules
- Deepen Phase C: probes and causal tracing adapted to world models.
- Train linear probes for key variables (is there a wall at cell X; vertical velocity).
- Run causal tracing: corrupt the input, restore one layer/position at a time, and find where the rule-relevant computation happens.
- Question: is the wall rule concentrated (like a ROME fact), and is gravity spread out?

### M5: Edit
ROME-style rank-one edit at the located layer:
- Wall: key = the representation when the agent is next to the wall; target = moving through it.
- Gravity: key = a mid-air state; target = upward acceleration.

Baselines, all evaluated identically:
- Fine-tuning on a few counterfactual examples.
- Activation steering (Golden-Gate / Liu & Chen style): temporary, not a weight change.
- A MEMIT-style multi-layer edit, if the single-layer edit fails on gravity.

### M6: Evaluate

Metrics adapted from ROME:

| Metric | Wall edit | Gravity edit |
|---|---|---|
| Efficacy | The agent passes through the edited cell from the edited state | The ball accelerates upward from the edited state |
| Generalisation | Works from all approach directions and positions | Works from all positions and velocities |
| Specificity | Other walls still block | Wall bounces and horizontal motion are unchanged |
| Coherence | Long rollouts stay valid under the new rule | Long rollouts stay physically consistent |
| Suppress vs overwrite | Do probes still detect the old wall? | Do probes still detect downward gravity? |

Run each metric over many starting states and report means with error bars.

### M7: Write-up
- A clean repo, a README with the key figures and GIFs, and a short blog post.
- Be explicit about what was verified from the papers, what is new, and what didn't work.
- Before writing, quiz the person on the whole project end-to-end, as if in an interview: "Walk me through your project", "Why did gravity behave differently?", "What would you try next?"

## Suggested repo structure

```
learning/      # Phase A/B/C exercises (tiny nets, tiny GPT, demos)
worlds/        # gridworld + bouncing ball simulators, data generation
models/        # small transformer world model
rome/          # causal tracing + ROME implementation
experiments/   # one script per experiment, configs, resumable
analysis/      # probes, metrics, plotting
results/       # logs, checkpoints, figures (large files gitignored)
NOTES.md       # concepts learned, quiz log, open confusions, next step
```

## Risks and fallbacks

- Porting ROME to MPS is painful: reimplement the core on GPT-2 small instead.
- The gravity edit fails completely: that is a finding. Then try MEMIT-style multi-layer edits and report where it breaks.
- The world model is too entangled to locate anything: shrink the model, or train with weight decay, which tends to give cleaner internals.
- The person is stuck on a concept: slow down. Understanding matters more than the schedule.

## Out of scope (for now)

Pixel-based worlds, RL agents, large models, speed benchmarks.
