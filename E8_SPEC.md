# E8 spec: lane world

Goal: test ROME on a rule about a tile type that appears at many positions. The edit is "water kills" to "water is safe", or "car kills" to "car is safe". Results are in `results/e8/e8_table.md`. Code: `worlds/lanes.py`, `experiments/e8_lanes.py`.

## World

- Lanes are 7 tiles wide and wrap around. The view shows 3 rows and scrolls when the player moves up.
- Lane types: grass (grass or tree), road (road or car), water (water or log).
- Actions: up, left, right, stay. A tree blocks a move.
- Each step, cars move 1 tile right and logs move 1 tile left. A player on a log rides it 1 tile left.
- The player dies on a car, on water without a log, or off the left edge.
- A new random lane appears on top after each up move. The episode ends at death.

## Tokens

Each state has 23 tokens: `[col, status, row0, row1, row2]`. Row0 is the player's lane, with 7 tiles per row. The status is ALIVE or DEAD.

The column comes first, so the model works out where it lands before it writes the status. An episode is BOS, state, then 6 steps of `[action, state]`. Padding follows a death.

## Models

The GPT code has two sizes: simple (2 layers) and complex (6 layers). Seeds 0 to 2. Training: 5000 steps, batch 32.

## Experiments

1. Tracing: noise on the tile token under the player. Restore one residual, MLP or attention output per layer at the tile, action or col' token.
2. ROME edit at each layer. The key sits at the col' token, which predicts the status.
3. Methods: ROME, FT, type-ROME and type-FT. Type methods fit on 21 cases of one tile type.
4. Scores, as in the paper (new answer beats old answer):
   - ES: the edit case, with its own history.
   - PS: the same move after 10 new random prefixes.
   - NS: 200 other transitions keep their answers.
   - GS: other water or car cases flip too. This measures carry-over to the tile type.
5. All scoring uses real episode histories. Bare mid-game states are out of distribution.
6. Pass marks: the same R1 to R4 marks as in `NOTES.md`.
