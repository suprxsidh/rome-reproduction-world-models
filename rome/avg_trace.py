"""E1b: causal tracing averaged over many facts (resumable).

For each fact GPT-2 small knows, run the repair test (see causal_trace.py) for resid/mlp/attn.
Score = (P_repaired - P_corrupted) / (P_clean - P_corrupted): 0 = nothing came back, 1 = fully back.
Saves results/avg_trace.json after every fact, so a rerun skips finished facts.
"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from causal_trace import trace, tok, model  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/avg_trace.json"
KINDS = ["resid", "mlp", "attn"]
WANT = 20
MIN_P = 0.10  # keep only facts the model clearly knows

C = [  # (prompt, subject, answer). The answer never appears inside the prompt.
    ("The Louvre is located in the city of", "Louvre", "Paris"),
    ("The iPhone is a product created by", "iPhone", "Apple"),
    ("The Eiffel Tower is located in the city of", "Eiffel Tower", "Paris"),
    ("Windows Media Player, a product created by", "Windows Media Player", "Microsoft"),
    ("Danielle Darrieux's mother tongue is", "Danielle Darrieux", "French"),
    ("The Colosseum is located in the city of", "Colosseum", "Rome"),
    ("The Kremlin is located in the city of", "Kremlin", "Moscow"),
    ("The Taj Mahal is located in the city of", "Taj Mahal", "Agra"),
    ("Buckingham Palace is located in the city of", "Buckingham Palace", "London"),
    ("The Brandenburg Gate is located in the city of", "Brandenburg Gate", "Berlin"),
    ("The Sagrada Familia is located in the city of", "Sagrada Familia", "Barcelona"),
    ("The Xbox is a product created by", "Xbox", "Microsoft"),
    ("The Walkman is a product created by", "Walkman", "Sony"),
    ("The PlayStation is a product created by", "PlayStation", "Sony"),
    ("The Mustang is a product created by", "Mustang", "Ford"),
    ("The Kindle is a product created by", "Kindle", "Amazon"),
    ("Gmail is a product created by", "Gmail", "Google"),
    ("YouTube is a product created by", "YouTube", "Google"),
    ("Photoshop is a product created by", "Photoshop", "Adobe"),
    ("Mount Fuji is located in the country of", "Mount Fuji", "Japan"),
    ("The Great Wall is located in the country of", "Great Wall", "China"),
    ("Machu Picchu is located in the country of", "Machu Picchu", "Peru"),
    ("Angkor Wat is located in the country of", "Angkor Wat", "Cambodia"),
    ("Victor Hugo's mother tongue is", "Victor Hugo", "French"),
    ("Goethe's mother tongue is", "Goethe", "German"),
    ("Tolstoy's mother tongue is", "Tolstoy", "Russian"),
    ("Cervantes's mother tongue is", "Cervantes", "Spanish"),
    ("Dante's mother tongue is", "Dante", "Italian"),
    ("Akira Kurosawa's mother tongue is", "Akira Kurosawa", "Japanese"),
    ("Jean-Paul Sartre's mother tongue is", "Jean-Paul Sartre", "French"),
    ("Pablo Picasso's mother tongue is", "Pablo Picasso", "Spanish"),
    ("Albert Einstein's mother tongue is", "Albert Einstein", "German"),
    ("The Acropolis is located in the city of", "Acropolis", "Athens"),
    ("The Parthenon is located in the city of", "Parthenon", "Athens"),
    ("The Alhambra is located in the city of", "Alhambra", "Granada"),
    ("Times Square is located in the city of", "Times Square", "New"),
    ("The Golden Gate Bridge is located in the city of", "Golden Gate Bridge", "San"),
    ("Harvard University is located in the city of", "Harvard University", "Cambridge"),
    ("The Rialto Bridge is located in the city of", "Rialto Bridge", "Venice"),
    ("Red Square is located in the city of", "Red Square", "Moscow"),
    ("Notre Dame is located in the city of", "Notre Dame", "Paris"),
    ("The Reichstag is located in the city of", "Reichstag", "Berlin"),
    ("The Prado is located in the city of", "Prado", "Madrid"),
    ("The Uffizi is located in the city of", "Uffizi", "Florence"),
    ("The Bolshoi Theatre is located in the city of", "Bolshoi Theatre", "Moscow"),
    ("The Macintosh is a product created by", "Macintosh", "Apple"),
    ("The iPad is a product created by", "iPad", "Apple"),
    ("The iPod is a product created by", "iPod", "Apple"),
    ("Safari is a product created by", "Safari", "Apple"),
    ("The Surface is a product created by", "Surface", "Microsoft"),
    ("Excel is a product created by", "Excel", "Microsoft"),
    ("PowerPoint is a product created by", "PowerPoint", "Microsoft"),
    ("Internet Explorer is a product created by", "Internet Explorer", "Microsoft"),
    ("Android is a product created by", "Android", "Google"),
    ("Chrome is a product created by", "Chrome", "Google"),
    ("The Prius is a product created by", "Prius", "Toyota"),
    ("The Civic is a product created by", "Civic", "Honda"),
    ("The Model S is a product created by", "Model S", "Tesla"),
    ("Super Mario is a product created by", "Super Mario", "Nintendo"),
    ("Pokemon is a product created by", "Pokemon", "Nintendo"),
    ("The Beetle is a product created by", "Beetle", "Volkswagen"),
    ("Mount Kilimanjaro is located in the country of", "Mount Kilimanjaro", "Tanzania"),
    ("The Matterhorn is located in the country of", "Matterhorn", "Switzerland"),
    ("Petra is located in the country of", "Petra", "Jordan"),
    ("The Leaning Tower of Pisa is located in the country of", "Leaning Tower of Pisa", "Italy"),
    ("Chichen Itza is located in the country of", "Chichen Itza", "Mexico"),
    ("The Great Barrier Reef is located in the country of", "Great Barrier Reef", "Australia"),
    ("Victoria Falls is located in the country of", "Victoria Falls", "Zimbabwe"),
    ("Moliere's mother tongue is", "Moliere", "French"),
    ("Pushkin's mother tongue is", "Pushkin", "Russian"),
    ("Kafka's mother tongue is", "Kafka", "German"),
    ("Beethoven's mother tongue is", "Beethoven", "German"),
    ("Mozart's mother tongue is", "Mozart", "German"),
    ("Napoleon's mother tongue is", "Napoleon", "French"),
    ("Haruki Murakami's mother tongue is", "Haruki Murakami", "Japanese"),
    ("Leonardo da Vinci's mother tongue is", "Leonardo da Vinci", "Italian"),
    ("Confucius's mother tongue is", "Confucius", "Chinese"),
    ("Sigmund Freud's mother tongue is", "Sigmund Freud", "German"),
]


def knows(prompt, answer):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        p = model(ids).logits[0, -1].softmax(-1)
    t = tok(" " + answer).input_ids[0]
    return p[t].item() >= MIN_P and p.argmax().item() == t, p[t].item()


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    kept = []
    for f in C:
        ok, p = knows(f[0], f[2])
        print(f"{'KEEP' if ok else 'skip'} P={p:.2f} {f[0]} -> {f[2]}", flush=True)
        if ok:
            kept.append(f)
        if len(kept) == WANT:
            break
    for i, (prompt, subj, ans) in enumerate(kept):
        if prompt in res:
            continue
        rec = {}
        for kind in KINDS:
            clean, corr, g, toks, (s0, s1) = trace(prompt, subj, ans, kind)
            norm = ((g - corr) / (clean - corr)).clamp(-1, 2)
            rec[kind] = {"last_subject": norm[s1 - 1].tolist(), "last_token": norm[-1].tolist()}
            rec["clean"], rec["corrupted"] = clean, corr
        res[prompt] = rec
        json.dump(res, open(OUT, "w"))
        print(f"[{i+1}/{len(kept)}] done {prompt!r}", flush=True)
    plot(res)


def plot(res):
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, pos, title in zip(axes, ["last_subject", "last_token"],
                              ["last SUBJECT token", "last PROMPT token"]):
        for kind in KINDS:
            m = np.mean([r[kind][pos] for r in res.values()], axis=0)
            ax.plot(range(12), m, marker="o", label=kind)
        ax.set_title(f"mean recovery at {title} (n={len(res)})")
        ax.set_xlabel("layer")
        ax.set_ylabel("score (0 none, 1 full)")
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/avg_trace.png", dpi=110)
    print("\nBest layer per fact, MLP at last subject token:")
    best = [int(np.argmax(r["mlp"]["last_subject"])) for r in res.values()]
    print({l: best.count(l) for l in range(12) if best.count(l)})
    m = np.mean([r["mlp"]["last_subject"] for r in res.values()], axis=0)
    print("mean MLP score by layer:", [round(float(x), 2) for x in m])


if __name__ == "__main__":
    main()
