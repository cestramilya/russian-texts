"""Figures for the paper: position profile, name-miss by rank, compression quartiles.

Baseline = HierExt (seed 42, test), variant = ranking objective + selection without
the trigram block (seed 42, test). Reference positions come from
results/reference_stats_test.json, the oracle quartile curve from
results/error_analysis/A2_compression_quartiles.csv.

Usage:
    python scripts/33_figures.py --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from brifly import coverage, data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def positions(preds: dict[str, dict], n_sents: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    P, W = [], []
    for i, r in preds.items():
        idx = r.get("sentence_indices") or []
        n = n_sents.get(i, 0)
        if not idx or n < 2:
            continue
        P.extend(np.asarray(idx, dtype=float) / (n - 1))
        W.extend([1.0 / len(idx)] * len(idx))
    return np.asarray(P), np.asarray(W)


def figure_positions(split: str) -> dict:
    docs = list(data.load_split(split))
    n_sents = {ex.id: len(data.doc_sentences(ex)) for ex in docs}
    base = load_preds(ROOT / f"runs/ext_hierext/{split}/seed42/predictions.jsonl")
    var = load_preds(ROOT / f"runs/ext_hierext_ranknb/{split}/seed42/predictions.jsonl")
    ref_stats = json.loads((ROOT / f"results/reference_stats_{split}.json").read_text(encoding="utf-8"))
    import csv as _csv

    b0 = ROOT / "results/error_analysis/B0_reference_sentences.csv"
    ref_p, ref_ids = [], []
    with open(b0, encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            if row["split"] != split or not row.get("pos_block"):
                continue
            ref_p.append(float(row["pos_block"]))
            ref_ids.append(row["id"])
    ref_p = np.asarray(ref_p)
    ids, counts = np.unique(ref_ids, return_counts=True)
    per_doc = dict(zip(ids.tolist(), counts.tolist()))
    ref_w = np.asarray([1.0 / per_doc[i] for i in ref_ids])

    pb, wb = positions(base, n_sents)
    pv, wv = positions(var, n_sents)

    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for p, w, lab, style in ((pb, wb, "HierExt (baseline)", "-"), (pv, wv, "rank loss + no block", "--"),
                             (ref_p, ref_w, "human reference", ":")):
        h, _ = np.histogram(p, bins=bins, weights=w)
        centres = (bins[:-1] + bins[1:]) / 2
        ax.plot(centres, 100 * h / h.sum(), style, marker="o", ms=3, lw=1.6, label=lab)
    ax.set_xlabel("relative position in the source (0 = start, 1 = end)")
    ax.set_ylabel("share of selected sentences, %")
    ax.set_title(f"Where sentences are taken from ({split}, {len(pb) + len(pv)} selections)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / f"fig1_positions_{split}.png")
    plt.close(fig)

    def tail(p, w):
        return float(100 * np.average(p >= 0.9, weights=w))

    def mean(p, w):
        return float(np.average(p, weights=w))

    return {"baseline_mean": mean(pb, wb), "variant_mean": mean(pv, wv), "reference_mean": mean(ref_p, ref_w),
            "baseline_tail10": tail(pb, wb), "variant_tail10": tail(pv, wv), "reference_tail10": tail(ref_p, ref_w),
            "baseline_first10": float(100 * np.average(pb < 0.1, weights=wb)),
            "variant_first10": float(100 * np.average(pv < 0.1, weights=wv))}


def figure_name_miss(split: str) -> dict:
    docs = list(data.load_split(split))
    base = load_preds(ROOT / f"runs/ext_hierext/{split}/seed42/predictions.jsonl")
    var = load_preds(ROOT / f"runs/ext_hierext_ranknb/{split}/seed42/predictions.jsonl")
    rows = []
    for ex in docs:
        if ex.id not in base or ex.id not in var:
            continue
        sents = data.doc_sentences(ex)
        ents = coverage.doc_name_entities(split, ex.id, sents)
        ranks = coverage.entity_ranks(ents)
        if not ranks:
            continue
        src = metrics.SourceIndex.from_example(ex)
        src_names = src.names
        ref_names = metrics.proper_names(ex.summary)
        b_lemmas = data.lemmatize(base[ex.id]["summary"])
        v_lemmas = data.lemmatize(var[ex.id]["summary"])
        mb = metrics.NameMatcher(b_lemmas, base[ex.id]["summary"])
        mv = metrics.NameMatcher(v_lemmas, var[ex.id]["summary"])
        for name in ref_names:
            if not src_names.lenient(name):
                continue
            key = coverage._ent_key(data.lemma(name.lower()))
            r = ranks.get(key)
            if r is None:
                continue
            rows.append({"rank": r, "miss_b": 0.0 if mb.strict(name) else 1.0,
                         "miss_v": 0.0 if mv.strict(name) else 1.0})
    bins = [("1–3", 1, 3), ("4–10", 4, 10), ("11–30", 11, 30), (">30", 31, 10 ** 9)]
    out = {}
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    xs, mb, mv, ns, labs = [], [], [], [], []
    for i, (lab, lo, hi) in enumerate(bins):
        sub = [r for r in rows if lo <= r["rank"] <= hi]
        if not sub:
            continue
        xs.append(len(xs))
        labs.append(lab)
        mb.append(100 * np.mean([r["miss_b"] for r in sub]))
        mv.append(100 * np.mean([r["miss_v"] for r in sub]))
        ns.append(len(sub))
        out[lab] = {"n": len(sub), "baseline_miss": mb[-1], "variant_miss": mv[-1]}
    ax.bar([x - 0.2 for x in xs], mb, width=0.4, label="HierExt (baseline)")
    ax.bar([x + 0.2 for x in xs], mv, width=0.4, label="rank loss + no block")
    ax.set_xticks(xs, [f"{l}\n(n={n})" for l, n in zip(labs, ns)])
    ax.set_ylabel("share of reference names missed, %")
    ax.set_xlabel("name rank by frequency in the source")
    ax.set_title(f"Character coverage by name rank ({split})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / f"fig2_name_miss_{split}.png")
    plt.close(fig)
    return out


def figure_compression(split: str) -> dict:
    ref_stats = json.loads((ROOT / f"results/reference_stats_{split}.json").read_text(encoding="utf-8"))
    cr = np.asarray([d["cr"] for d in ref_stats["per_doc"]])
    edges = np.quantile(cr, [0, 0.25, 0.5, 0.75, 1.0])
    labels = [f"Q{i + 1}" for i in range(4)]

    def per_quartile(path: Path) -> list[float]:
        m = json.loads(path.read_text(encoding="utf-8"))
        vals = [[] for _ in range(4)]
        for d in m["per_doc"]:
            q = int(np.searchsorted(edges[1:-1], d["cr"], side="right"))
            q = min(max(q, 0), 3)
            vals[q].append(d["rouge2_lemma_f"])
        return [float(np.mean(v)) if v else float("nan") for v in vals]

    base = per_quartile(ROOT / f"runs/ext_hierext/{split}/seed42/metrics.json")
    var = per_quartile(ROOT / f"runs/ext_hierext_ranknb/{split}/seed42/metrics.json")

    oracle = [float("nan")] * 4
    a2 = ROOT / "results/error_analysis/A2_compression_quartiles.csv"
    if a2.exists():
        import csv as _csv
        with open(a2, encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                if row["sys"] == "oracle" and row["level"].startswith("Q"):
                    oracle[int(row["level"][1]) - 1] = float(row["R2"])
        # A2 orders quartiles by reference/source ratio (ascending), i.e. the reverse of
        # cr = source/reference words used here; remap so the bars are comparable.
        oracle = list(reversed(oracle))

    # Match the convention of Table 3 in the paper: Q1 is the most compressed quartile.
    base, var, oracle = base[::-1], var[::-1], oracle[::-1]
    labels = [f"Q{i + 1}" for i in range(4)]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    x = np.arange(4)
    ax.bar(x - 0.27, base, width=0.27, label="HierExt (baseline)")
    ax.bar(x, var, width=0.27, label="rank loss + no block")
    ax.bar(x + 0.27, oracle, width=0.27, label="extractive oracle")
    ax.set_xticks(x, labels)
    ax.set_ylabel("ROUGE-2 F (lemma)")
    ax.set_xlabel("compression quartile (Q1 = most compressed, Q4 = least compressed)")
    ax.set_title(f"Performance by compression ratio ({split})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / f"fig3_compression_{split}.png")
    plt.close(fig)
    return {"edges": edges.tolist(), "baseline": base, "variant": var, "oracle": oracle}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"split": a.split, "positions": figure_positions(a.split),
           "name_miss": figure_name_miss(a.split), "compression": figure_compression(a.split)}
    (OUT / f"figure_numbers_{a.split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
