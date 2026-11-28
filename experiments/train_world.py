"""Train a world model. Resumable: rerun the same command and it continues from the last checkpoint.

python experiments/train_world.py --world grid --size simple --steps 5000

Loss and accuracy only count tokens the world decides (not the random actions, not the random start state).
Next-state accuracy (teacher-forced, held-out data): grid = next cell right; ball = all 4 tokens of the next state right.
"""
import argparse, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.gpt import GPT, SIZES  # noqa: E402

torch.set_num_threads(4)
VOCAB = {"grid": 105, "ball": 97, "lanes": 21}
PAD_LANES = 20


def target_mask(world, T):
    """Mask over target positions j (target = seq[j+1]) that the world determines."""
    j = torch.arange(T)
    if world == "grid":
        return (j % 2 == 0) & (j >= 2)  # next cells p1..p31; skip p0 and actions
    if world == "lanes":                # t = j+1; after state0, blocks of 24: action, col, status, row0, row1, row2
        off = (j + 1 - 24) % 24         # predict col, status, row0, row1 (row2 is random after "up")
        return (j + 1 >= 24) & (off >= 1) & (off <= 16)
    return j >= 4                       # every state after the first


def state_acc(world, logits, y, mask):
    ok = (logits.argmax(-1) == y) | ~mask
    if world == "grid":
        return ok[:, mask].float().mean().item()
    if world == "lanes":
        ok = ok | (y == PAD_LANES)
        real = (y[:, 23:].reshape(y.shape[0], -1, 24)[:, :, 0] != PAD_LANES)
        st = ok[:, 23:].reshape(ok.shape[0], -1, 24).all(-1)
        return (st & real).sum().item() / real.sum().item()
    return ok[:, 4:].reshape(ok.shape[0], -1, 4).all(-1).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["grid", "ball", "lanes"], required=True)
    ap.add_argument("--size", choices=list(SIZES), required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mps_frac", type=float, default=0.15)  # lanes needs 0.25 (about 3.4 GB)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "mps":  # hard cap on GPU memory for this process (shared laptop, 6 GB total budget)
        torch.mps.set_per_process_memory_fraction(a.mps_frac)
    name = f"{a.world}_{a.size}_s{a.seed}"
    os.makedirs(f"{ROOT}/results/ckpt", exist_ok=True)
    os.makedirs(f"{ROOT}/results/logs", exist_ok=True)
    ck, logf = f"{ROOT}/results/ckpt/{name}.pt", f"{ROOT}/results/logs/{name}.log"

    tr = torch.from_numpy(np.load(f"{ROOT}/data/{a.world}/train.npy"))
    va = torch.from_numpy(np.load(f"{ROOT}/data/{a.world}/val.npy")).to(dev)
    T = tr.shape[1] - 1
    mask = target_mask(a.world, T).to(dev)
    torch.manual_seed(a.seed)
    model = GPT(VOCAB[a.world], T, **SIZES[a.size]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    start = 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["step"]
    n_par = sum(p.numel() for p in model.parameters())
    log = open(logf, "a")
    print(f"{name}: {n_par/1e6:.3f}M params, device {dev}, resuming at step {start}", file=log, flush=True)
    g = torch.Generator().manual_seed(a.seed * 1000 + start)
    t0 = time.time()
    for step in range(start, a.steps):
        lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        b = tr[torch.randint(0, len(tr), (a.bs,), generator=g)].to(dev)
        x, y = b[:, :-1], b[:, 1:]
        logits = model(x)
        mb = mask & (y != PAD_LANES) if a.world == "lanes" else mask.expand_as(y)
        loss = F.cross_entropy(logits[mb], y[mb])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step + 1 == a.steps:
            model.eval()
            with torch.no_grad():  # chunked: one 2000-episode batch held GBs in the MPS cache
                accs = [state_acc(a.world, model(c[:, :-1]), c[:, 1:], mask) * len(c) for c in va.split(250)]
                acc = sum(accs) / len(va)
            model.train()
            if dev == "mps":
                torch.mps.empty_cache()
            print(f"step {step+1} loss {loss.item():.4f} val_state_acc {acc:.4f} lr {lr:.2e} "
                  f"elapsed {time.time()-t0:.0f}s", file=log, flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1,
                        "cfg": model.cfg, "world": a.world, "size": a.size, "val_acc": acc}, ck)
    print(f"done {name}: val_state_acc {acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
