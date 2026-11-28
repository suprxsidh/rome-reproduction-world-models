# Future plans (ideas, not scheduled)

- GPT-2 medium ROME run (about 2-3 h, about 3 GB). Deferred by Suprasidh until the world-model work is done.
- Rules as inputs, not weights: train the world model with the wall map or the gravity sign in the context. Then "rewriting a rule" = changing an input token. Tests whether editability must be designed in.
- Train on varied mazes / gravities, then edit: a model that has seen many mazes may store "wall at cell w" as one reusable fact, which one edit could change.
- Edit both gravity tokens (y' and vy') with two coordinated ROME edits.
- Middle model size (4 layers, 128 wide), stretch (c).
- Train seeds 1-2 for all 4 models (about 20 min) and rerun E5 table, to show results are not luck of seed 0.
- E8 idea (2026-11-27, Suprasidh): lane world in the Crossy Road genre (our own sim, not a copy). Rows of grass/road/water/logs generate ahead. Edit "water kills" to "water is safe" with ROME. Point: a rule about a TILE TYPE seen at every position, like the paper's subject. Our walls/gravity are tied to one cell or state, so edits never carried over (0%).
  - Keep it simple (Suprasidh 2026-11-27): basic lane world, few tile types, output alive/dead.
