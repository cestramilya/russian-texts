"""Build the human-check package: 30 test documents with baseline, variant and
reference summaries, plus a rating sheet.

Sampling: stratified by source length quartile (test split), 30 documents in total,
fixed seed, so the sample is reproducible and covers short and long books.

Usage:
    python scripts/34_human_sample.py --split test --n 30
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
from brifly import data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "human_check"


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    docs = list(data.load_split(a.split))
    base = load_preds(ROOT / f"runs/ext_hierext/{a.split}/seed42/predictions.jsonl")
    var = load_preds(ROOT / f"runs/ext_hierext_ranknb/{a.split}/seed42/predictions.jsonl")
    docs = [d for d in docs if d.id in base and d.id in var]

    docs.sort(key=lambda d: len(data.doc_sentences(d)))
    q = len(docs) // 4
    strata = [docs[:q], docs[q:2 * q], docs[2 * q:3 * q], docs[3 * q:]]
    per = [a.n // 4 + (1 if i < a.n % 4 else 0) for i in range(4)]
    rng = random.Random(a.seed)
    sample = []
    for s, k in zip(strata, per):
        sample.extend(rng.sample(s, min(k, len(s))))
    sample = sample[:a.n]

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"human_check_{a.split}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "authors", "src_words", "ref_words",
                    "baseline_summary", "variant_summary", "reference_summary"])
        for d in sample:
            sents = data.doc_sentences(d)
            w.writerow([d.id, d.title, "; ".join(d.authors or []),
                        sum(len(s.split()) for s in sents), len(d.summary.split()),
                        base[d.id]["summary"], var[d.id]["summary"], d.summary])

    rows = []
    for i, d in enumerate(sample, 1):
        rows.append(f"| {i} | {d.id} |  |  |  |  |  |  |  |")
    sheet = f"""# Human check — {a.split}, {len(sample)} documents

Sample: stratified by source length quartile, seed {a.seed}. Summaries are in
`human_check_{a.split}.csv` (columns: baseline, variant, reference). Rate each system
blind to its identity: rename columns A/B before opening, keep the key in a separate file.

Criteria (1–5 each, LongEval-style):
1. **Factual consistency** — nothing contradicts the source; names and events correct.
2. **Coverage of main events** — the central plot and the ending are present.
3. **Coherence** — the summary reads as a continuous narrative, no dangling references.
4. **Fluency** — grammatical, no broken sentences.

Also record **preference** (A / B / tie) and one sentence on **what is missing**.

| # | doc id | A: consistency | A: coverage | A: coherence | A: fluency | B: consistency | B: coverage | B: coherence | B: fluency | preference | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"
    (OUT / f"sheet_{a.split}.md").write_text(sheet, encoding="utf-8")
    print(f"{len(sample)} documents -> {csv_path}")
    print(f"rating sheet -> {OUT / f'sheet_{a.split}.md'}")
    print("length quartiles:", [len(s) for s in strata])


if __name__ == "__main__":
    main()
