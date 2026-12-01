"""Tune the unsupervised extractive baselines on `validation` (SPEC §3 tuning protocol, §5 grids).

  python scripts/11_tune_extractive.py --method all            # lead, random, textrank, lexrank
  python scripts/11_tune_extractive.py --method textrank --limit 20

Each configuration is scored with rouge_ru.rouge(norm="lemma"); the winner maximises
mean ROUGE-2 F (tie-break ROUGE-L). Writes runs/ext_<method>/tuning.json with every
configuration's R1/R2/RL/RLsum lemma means and prints the winner. The oracle is not
tuned (run scripts/10_run_extractive.py --method oracle --budget ratio|oracle).
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))

from brifly import data, extractive as E  # noqa: E402

BUDGET_MODES = ("ratio", "fixed")


def grid(method: str) -> list[dict]:
    if method == "lead":
        return ([{"budget_mode": "ratio", "ratio": r} for r in (0.06, 0.081, 0.10)]
                + [{"budget_mode": "fixed"}])
    if method == "random":
        return [{"budget_mode": b, **({"ratio": 0.081} if b == "ratio" else {}), "seed": s}
                for b in BUDGET_MODES for s in data.SEEDS]
    if method == "textrank":
        return [{"budget_mode": b, **({"ratio": 0.081} if b == "ratio" else {}),
                 "sim_floor": f, "min_len": m, "use_lemmas": u, "damping": 0.85}
                for f, m, u, b in itertools.product((0.0, 0.05, 0.1), (3, 6), (True, False), BUDGET_MODES)]
    if method == "lexrank":
        return [{"budget_mode": b, **({"ratio": 0.081} if b == "ratio" else {}),
                 "threshold": t, "min_len": E.LEXRANK_MIN_LEN}
                for t, b in itertools.product(("continuous", 0.1, 0.2), BUDGET_MODES)]
    raise ValueError(method)


def tune(method: str, limit, workers: int):
    exs = data.load_split("validation", limit=limit)
    cfgs = grid(method)
    t0 = time.time()
    print(f"[{method}] {len(cfgs)} configurations x {len(exs)} validation documents", flush=True)
    res = E.run_docs(exs, method, cfgs, workers=workers)
    t_sel = time.time() - t0
    refs = {e.id: e.summary for e in exs}
    pairs = [(r["results"][k]["summary"], refs[r["id"]]) for k in range(len(cfgs)) for r in res]
    t1 = time.time()
    scores = E.score_pairs(pairs, norms=("lemma",), workers=workers)
    t_score = time.time() - t1
    n = len(res)
    rows = []
    for k, cfg in enumerate(cfgs):
        sc = scores[k * n:(k + 1) * n]
        m = E.mean_scores(sc)
        rows.append({"config": cfg,
                     "rouge1": 100 * m["rouge1_lemma"], "rouge2": 100 * m["rouge2_lemma"],
                     "rougeL": 100 * m["rougeL_lemma"], "rougeLsum": 100 * m["rougeLsum_lemma"],
                     "mean_words": sum(r["results"][k]["words"] for r in res) / n,
                     "selection_seconds_per_doc": sum(r["results"][k]["seconds"] for r in res) / n,
                     "n_empty": sum(1 for r in res if not r["results"][k]["sentence_indices"])})
    # candidates for the winner: random -> mean over seeds per budget mode
    if method == "random":
        cands = []
        for b in BUDGET_MODES:
            rs = [r for r in rows if r["config"]["budget_mode"] == b]
            agg = {k: sum(r[k] for r in rs) / len(rs) for k in ("rouge1", "rouge2", "rougeL", "rougeLsum", "mean_words")}
            sd = (sum((r["rouge2"] - agg["rouge2"]) ** 2 for r in rs) / (len(rs) - 1)) ** 0.5
            cands.append({"config": {"budget_mode": b, **({"ratio": 0.081} if b == "ratio" else {})},
                          **agg, "rouge2_sd_over_seeds": sd, "seeds": list(data.SEEDS)})
    else:
        cands = rows
    best = max(cands, key=lambda r: (round(r["rouge2"], 6), round(r["rougeL"], 6)))
    out = {
        "experiment": f"ext_{method}", "split": "validation", "n_docs": n,
        "criterion": "mean lemma ROUGE-2 F (rouge_ru.rouge norm='lemma'), tie-break ROUGE-L; scores x100",
        "grid": cfgs, "configurations": rows,
        **({"aggregated_over_seeds": cands} if method == "random" else {}),
        "winner": best["config"], "winner_scores": {k: best[k] for k in ("rouge1", "rouge2", "rougeL", "rougeLsum", "mean_words")},
        "selection_wall_seconds": round(t_sel, 1), "scoring_wall_seconds": round(t_score, 1),
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "limit": limit,
    }
    p = data.RUNS_DIR / f"ext_{method}" / ("tuning.json" if not limit else f"tuning_limit{limit}.json")
    data.write_json(p, out)
    for r in sorted(cands, key=lambda r: -r["rouge2"]):
        print(f"  R1 {r['rouge1']:6.2f}  R2 {r['rouge2']:6.3f}  RL {r['rougeL']:6.2f}  words {r['mean_words']:6.0f}  {r['config']}")
    print(f"[{method}] WINNER {best['config']}  R2={best['rouge2']:.3f} RL={best['rougeL']:.3f}  -> {p}"
          f"  (selection {t_sel:.0f}s, scoring {t_score:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="all", choices=("all", "lead", "random", "textrank", "lexrank"))
    ap.add_argument("--limit", type=int, default=None, help="first N validation docs (writes tuning_limitN.json)")
    ap.add_argument("--workers", type=int, default=E.MAX_WORKERS)
    args = ap.parse_args()
    methods = ("lead", "random", "textrank", "lexrank") if args.method == "all" else (args.method,)
    for m in methods:
        tune(m, args.limit, args.workers)


if __name__ == "__main__":
    main()
