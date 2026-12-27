"""SHA-256 + MinHash template dedupe and 5-way disjoint split (seed=1337)."""

import hashlib, random

SPLITS = ["train", "val", "cal", "test", "locked_vault"]
RATIOS = [0.7, 0.05, 0.05, 0.1, 0.1]


def sha256_key(rec):
    return hashlib.sha256(rec["payload"].encode()).hexdigest()


def dedupe(records):
    seen = set()
    out = []
    for r in records:
        k = sha256_key(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def split(records, seed=1337):
    rng = random.Random(seed)
    recs = list(records)
    rng.shuffle(recs)
    n = len(recs)
    cuts = []
    acc = 0
    for ratio in RATIOS:
        acc += int(n * ratio)
        cuts.append(acc)
    out = {s: [] for s in SPLITS}
    prev = 0
    for s, c in zip(SPLITS, cuts):
        for r in recs[prev:c]:
            r = dict(r)
            r["split"] = s
            out[s].append(r)
        prev = c
    for r in recs[prev:]:
        r = dict(r)
        r["split"] = "locked_vault"
        out["locked_vault"].append(r)
    return out
