"""Aggregate every evaluated run into summary tables (docs/SPEC.md §4).

Usage:
  python scripts/95_aggregate.py [--against <exp>] [--include-private] [--include-partial]
         [--runs-dir runs] [--out-dir results] [--n-boot 1000]

Scans <runs-dir>/*/*/seed*/metrics.json (experiments whose id starts with "_" are
skipped unless --include-private; runs evaluated with --limit are skipped unless
--include-partial) and writes to <out-dir>:
  all_rows.csv                  one row per experiment x split x seed x metric
  summary_<split>.csv / .md     one row per experiment: mean ± SD over seeds of the
                                per-seed corpus means; 95 % bootstrap CI over documents
                                (per-document values averaged over seeds, 1000
                                resamples, numpy default_rng(0)) for ROUGE-2 lemma and
                                BERTScore F1; paired bootstrap p-value (two-sided) of
                                ROUGE-2 lemma against --against.
Wall time and truncation rate are read from each run's config.json if present.
A metric missing from a run's metrics.json (e.g. rouge2_lemma_firsthalf_f in files written
before it existed) counts as NaN: it is left out of that column's mean/SD, and a column with
no value at all is shown as "—" (empty in the CSV).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np  # noqa: E402

# (column id, metric key in metrics.json or special, markdown header, decimals)
COLUMNS = [
    ("R1_lemma", "rouge1_lemma_f", "R1 lem", 2),
    ("R2_lemma", "rouge2_lemma_f", "R2 lem", 2),
    ("RL_lemma", "rougeL_lemma_f", "RL lem", 2),
    ("RLsum_lemma", "rougeLsum_lemma_f", "RLsum lem", 2),
    ("R1_surface", "rouge1_surface_f", "R1 surf", 2),
    ("R2_surface", "rouge2_surface_f", "R2 surf", 2),
    ("RL_surface", "rougeL_surface_f", "RL surf", 2),
    ("BERTScore_F1", "bertscore_f", "BERTScore F1", 2),
    ("words", "words", "Words", 0),
    ("CR", "cr", "CR", 1),
    ("novel4", "novel4", "Novel 4-gr %", 1),
    ("coverage", "coverage", "Coverage", 3),
    ("density", "density", "Density", 1),
    ("absent_name_strict", "absent_strict_share", "Abs. names strict %", 1),
    ("absent_name_strict_any", "absent_strict_any", "≥1 abs. name strict %", 1),
    ("coherence_CV", "coh_cv", "Coh. CV", 3),
    # indicative view: R2 vs the reference's first half, character coverage, resolution leakage
    ("R2_lemma_firsthalf", "rouge2_lemma_firsthalf_f", "R2 lem 1st-half", 2),
    ("char_coverage", "char_coverage", "Char. cov. %", 1),
    ("resolution_leakage", "resolution_leakage", "Res. leak %", 1),
    ("truncation_rate", "@truncation", "Trunc. %", 1),
    ("wall_time_s", "@wall", "Wall s", 0),
]
CI_METRICS = [("R2_lemma", "rouge2_lemma_f"), ("BERTScore_F1", "bertscore_f")]


def find_num(obj, pattern: str):
    """Depth-first search for the first numeric value whose key matches pattern
    (keys containing "per" such as wall_seconds_per_doc are ignored)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and re.search(pattern, str(k), re.I)                     and not re.search(r"per", str(k), re.I):
                return str(k), float(v)
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                r = find_num(v, pattern)
                if r:
                    return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_num(v, pattern)
            if r:
                return r
    return None


def config_extras(run_dir: Path) -> dict:
    p = run_dir / "config.json"
    out = {"@wall": None, "@truncation": None}
    if not p.exists():
        return out
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    r = find_num(cfg, r"^wall(_clock)?(_time)?(_s|_sec|_secs|_seconds)?$") or find_num(cfg, r"wall")
    if r:
        k, v = r
        if re.search(r"min", k, re.I):
            v *= 60
        elif re.search(r"hour|_h$", k, re.I):
            v *= 3600
        out["@wall"] = v
    r = find_num(cfg, r"^truncation_rate$") or find_num(cfg, r"trunc")
    if r:
        out["@truncation"] = r[1] * 100 if r[1] <= 1 else r[1]
    return out


def load_runs(runs_dir: Path, include_private: bool, include_partial: bool):
    runs = []
    for mp in sorted(runs_dir.glob("*/*/seed*/metrics.json")):
        exp = mp.parents[2].name
        if exp.startswith("_") and not include_private:
            continue
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"WARNING: cannot read {mp}: {e}")
            continue
        if m.get("limit") and not include_partial:
            print(f"skip (evaluated with --limit {m['limit']}): {mp}")
            continue
        m["_dir"] = mp.parent
        m["_extras"] = config_extras(mp.parent)
        m["experiment"] = m.get("experiment") or exp
        m["split"] = m.get("split") or mp.parents[1].name
        runs.append(m)
    return runs


def per_doc_avg(seed_runs: list[dict], key: str) -> dict[str, float]:
    """id -> mean over seeds of the per-doc value (docs present in every seed)."""
    maps = []
    for r in seed_runs:
        maps.append({d["id"]: d[key] for d in r.get("per_doc", [])
                     if isinstance(d.get(key), (int, float))})
    if not maps:
        return {}
    ids = set(maps[0])
    for mm in maps[1:]:
        ids &= set(mm)
    return {i: float(np.mean([mm[i] for mm in maps])) for i in sorted(ids)}


def bootstrap_ci(vals: np.ndarray, n_boot: int):
    if vals.size == 0:
        return None, None
    rng = np.random.default_rng(0)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_p(a: np.ndarray, b: np.ndarray, n_boot: int):
    """Two-sided paired bootstrap p-value for mean(a - b) != 0."""
    if a.size == 0:
        return None, None
    d = a - b
    rng = np.random.default_rng(0)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    p = 2 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0)))
    return float(d.mean()), min(1.0, max(p, 1.0 / n_boot))


def fmt(mean, sd, dec):
    if mean is None:
        return "—"
    s = f"{mean:.{dec}f}"
    if sd is not None:
        s += f" ± {sd:.{dec}f}"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--against", default=None, help="reference experiment for the paired bootstrap")
    ap.add_argument("--include-private", action="store_true", help="also experiments starting with '_'")
    ap.add_argument("--include-partial", action="store_true", help="also runs evaluated with --limit")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()

    runs_dir, out_dir = Path(a.runs_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir, a.include_private, a.include_partial)
    print(f"[95_aggregate] {len(runs)} evaluated runs under {runs_dir}")

    # all_rows.csv
    with open(out_dir / "all_rows.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "split", "seed", "n", "coverage", "metric", "value"])
        for r in runs:
            items = dict(r.get("corpus", {}))
            items["truncation_rate"] = r["_extras"]["@truncation"]
            items["wall_time_s"] = r["_extras"]["@wall"]
            for k, v in items.items():
                if v is not None:
                    w.writerow([r["experiment"], r["split"], r.get("seed"), r.get("n"), r.get("coverage"), k, v])

    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        groups.setdefault((r["split"], r["experiment"]), []).append(r)

    for split in ("validation", "test"):
        exps = sorted(e for (s, e) in groups if s == split)
        against_runs = groups.get((split, a.against)) if a.against else None
        rows = []
        for exp in exps:
            sr = sorted(groups[(split, exp)], key=lambda r: str(r.get("seed")))
            row = {"experiment": exp, "split": split, "n_seeds": len(sr),
                   "seeds": " ".join(str(r.get("seed")) for r in sr),
                   "n_docs": min(r.get("n", 0) for r in sr),
                   "coverage": min((r.get("coverage") or 0) for r in sr)}
            for col, key, _, _ in COLUMNS:
                if key.startswith("@"):
                    vals = [r["_extras"][key] for r in sr if r["_extras"][key] is not None]
                else:
                    vals = [r["corpus"].get(key) for r in sr if r["corpus"].get(key) is not None]
                vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]   # missing/NaN skipped
                row[f"{col}_mean"] = float(np.mean(vals)) if vals else None
                row[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else None
            for col, key in CI_METRICS:
                pd_ = per_doc_avg(sr, key)
                lo, hi = bootstrap_ci(np.asarray(list(pd_.values())), a.n_boot)
                row[f"{col}_ci_lo"], row[f"{col}_ci_hi"] = lo, hi
            if against_runs:
                pa = per_doc_avg(sr, "rouge2_lemma_f")
                pb = per_doc_avg(against_runs, "rouge2_lemma_f")
                ids = sorted(set(pa) & set(pb))
                diff, p = paired_p(np.asarray([pa[i] for i in ids]), np.asarray([pb[i] for i in ids]), a.n_boot)
                row["R2_lemma_diff_vs_against"] = diff
                row["R2_lemma_p_vs_against"] = None if exp == a.against else p
                row["against"] = a.against
            rows.append(row)

        fields = ["experiment", "split", "n_seeds", "seeds", "n_docs", "coverage"]
        for col, _, _, _ in COLUMNS:
            fields += [f"{col}_mean", f"{col}_sd"]
        for col, _ in CI_METRICS:
            fields += [f"{col}_ci_lo", f"{col}_ci_hi"]
        if a.against:
            fields += ["against", "R2_lemma_diff_vs_against", "R2_lemma_p_vs_against"]
        with open(out_dir / f"summary_{split}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in rows:
                w.writerow(row)

        hdr = ["Experiment", "Seeds", "n"] + [h for _, _, h, _ in COLUMNS] + ["R2 lem 95% CI", "BERTScore 95% CI"]
        if a.against:
            hdr += [f"p (R2 lem vs {a.against})"]
        lines = [f"# Summary, {split} split", "",
                 "Mean ± SD over seeds of per-seed corpus means (no SD for single-seed systems). "
                 "CI: bootstrap over documents (1000 resamples, seed 0) on per-document scores averaged over seeds. "
                 "Scores ×100 except Words, CR, Coverage (0–1), Density, Coh. CV. Definitions: docs/METRICS.md.", "",
                 "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for row in rows:
            cells = [row["experiment"], str(row["n_seeds"]),
                     str(row["n_docs"]) + ("" if (row["coverage"] or 0) >= 0.999 else f" ({100*row['coverage']:.0f}%)")]
            for col, _, _, dec in COLUMNS:
                cells.append(fmt(row[f"{col}_mean"], row[f"{col}_sd"], dec))
            for col, _ in CI_METRICS:
                lo, hi = row[f"{col}_ci_lo"], row[f"{col}_ci_hi"]
                cells.append("—" if lo is None else f"[{lo:.2f}, {hi:.2f}]")
            if a.against:
                p = row.get("R2_lemma_p_vs_against")
                cells.append("—" if p is None else (f"{p:.3f}" if p >= 0.001 else "<0.001"))
            lines.append("| " + " | ".join(cells) + " |")
        if not rows:
            lines.append("| (no evaluated runs) |" + " |" * (len(hdr) - 1))
        (out_dir / f"summary_{split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[95_aggregate] {split}: {len(rows)} experiments -> {out_dir / f'summary_{split}.csv'} / .md")


if __name__ == "__main__":
    main()
