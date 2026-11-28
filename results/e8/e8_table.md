Locked result, E8 lanes, seeds 0-2 (mean over seeds, best layer per seed, scores in %).

## complex model

R1 trace repair (MLP at col' token, best layer, water death): s0 0.97 (L5), s1 0.98 (L5), s2 0.99 (L5)

| Edit | Method | S | ES | PS | NS | GS | best layer per seed |
|---|---|---|---|---|---|---|---|
| water | ROME | 97.7 | 97.8 | 95.6 | 100.0 | 6.9 | L1/L3/L2 |
| water | FT | 97.8 | 100.0 | 98.9 | 94.8 | 77.8 | L5/L5/L5 |
| water | type-ROME | 99.6 | 100.0 | 98.9 | 99.9 | 59.9 | L5/L4/L3 |
| water | type-FT | 99.8 | 100.0 | 100.0 | 99.4 | 93.2 | L2/L3/L3 |
| car | ROME | 95.8 | 95.6 | 92.2 | 99.9 | 7.1 | L5/L5/L2 |
| car | FT | 98.2 | 100.0 | 98.9 | 95.8 | 86.1 | L5/L5/L5 |
| car | type-ROME | 95.9 | 100.0 | 88.9 | 100.0 | 61.3 | L4/L4/L5 |
| car | type-FT | 99.8 | 100.0 | 100.0 | 99.5 | 97.4 | L3/L3/L3 |

R4 per seed (single-case edit, ROME vs FT; pass = ROME S >= FT S and ROME NS > FT NS):

| Edit | Seed | ROME S / NS | FT S / NS | R4 |
|---|---|---|---|---|
| water | 0 | 96.6 / 99.9 | 97.0 / 94.6 | fail |
| water | 1 | 98.9 / 100.0 | 98.0 / 94.2 | pass |
| water | 2 | 97.8 / 100.0 | 98.5 / 95.5 | fail |
| car | 0 | 96.6 / 99.9 | 97.9 / 97.0 | fail |
| car | 1 | 95.4 / 99.8 | 98.5 / 95.5 | fail |
| car | 2 | 95.4 / 100.0 | 98.2 / 94.9 | fail |

## simple model

R1 trace repair (MLP at col' token, best layer, water death): s0 0.89 (L1), s1 0.93 (L1), s2 0.94 (L1)

| Edit | Method | S | ES | PS | NS | GS | best layer per seed |
|---|---|---|---|---|---|---|---|
| water | ROME | 97.2 | 100.0 | 98.9 | 93.0 | 49.6 | L0/L1/L1 |
| water | FT | 96.1 | 100.0 | 95.6 | 93.1 | 67.7 | L0/L1/L1 |
| water | type-ROME | 96.9 | 100.0 | 98.9 | 92.2 | 92.5 | L0/L1/L1 |
| water | type-FT | 97.2 | 100.0 | 100.0 | 92.1 | 99.1 | L0/L0/L0 |
| car | ROME | 98.6 | 100.0 | 100.0 | 95.8 | 64.2 | L1/L1/L0 |
| car | FT | 97.2 | 100.0 | 96.7 | 95.0 | 77.5 | L1/L1/L1 |
| car | type-ROME | 97.5 | 100.0 | 98.9 | 93.9 | 95.1 | L1/L1/L0 |
| car | type-FT | 97.7 | 100.0 | 100.0 | 93.3 | 99.5 | L1/L0/L0 |

R4 per seed (single-case edit, ROME vs FT; pass = ROME S >= FT S and ROME NS > FT NS):

| Edit | Seed | ROME S / NS | FT S / NS | R4 |
|---|---|---|---|---|
| water | 0 | 97.4 / 92.6 | 97.6 / 93.2 | fail |
| water | 1 | 96.8 / 93.8 | 94.4 / 93.7 | pass |
| water | 2 | 97.4 / 92.6 | 96.2 / 92.3 | pass |
| car | 0 | 98.3 / 95.0 | 96.8 / 94.0 | pass |
| car | 1 | 98.5 / 95.7 | 96.0 / 95.0 | pass |
| car | 2 | 98.9 / 96.8 | 98.6 / 95.8 | pass |
