"""Unattended driver for the LLM zero-shot baselines (SPEC §5). Resumable and idempotent.

1. Prompt tuning: hier mode with the three chunk/direct prompt wordings (v1, v2, v3)
   on the 30 validation documents in configs/llm_tuning_ids.txt; score = mean
   lemmatised ROUGE-2 F (rouge_ru.rouge(norm="lemma")), tie-break ROUGE-L.
   Runs go to runs/<prefix>_hier/tuning/<variant>/, scores to runs/<prefix>_hier/tuning.json.
2. The four modes on full validation and test with the winning variant, cheap first:
   title_only, lead2k, trunc32k, hier (validation then test for each mode).
   The winner's 30 tuning predictions seed the hier validation run (identical
   configuration, greedy decoding), so they are not generated twice.

Every step is a subprocess call of scripts/30_llm_summarize.py, which skips documents
already present; rerunning this driver continues where it stopped.

  python scripts/31_llm_full.py
  python scripts/31_llm_full.py --model Qwen/Qwen2.5-0.5B-Instruct --prefix llm_smoke_q05b_full \
      --tuning-limit 2 --limit 1          # plumbing test
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != _HERE]   # keep scripts/ off sys.path
sys.path.insert(0, str(_HERE.parent / "src"))

from brifly import data, llm, rouge_ru  # noqa: E402

ROOT = _HERE.parent
SCRIPT = _HERE / "30_llm_summarize.py"
TUNING_IDS = ROOT / "configs" / "llm_tuning_ids.txt"
MODE_ORDER = ("title_only", "lead2k", "trunc32k", "hier")


def log(msg: str, f=None):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if f:
        f.write(line + "\n"); f.flush()


def run(args: list[str], lf) -> int:
    cmd = [sys.executable, str(SCRIPT), *args]
    log("RUN " + " ".join(args), lf)
    rc = subprocess.call(cmd, cwd=ROOT)
    log(f"rc={rc}", lf)
    return rc


def score(pred_path: Path, refs: dict[str, str], ids: list[str]) -> dict:
    preds = data.read_predictions(pred_path)
    rows = []
    for i in ids:
        if i not in preds:
            continue
        r = rouge_ru.rouge(preds[i]["summary"], refs[i], norm="lemma")
        rows.append({"id": i, "rouge2": round(r["rouge2"] * 100, 3), "rougeL": round(r["rougeL"] * 100, 3),
                     "rouge1": round(r["rouge1"] * 100, 3),
                     "words": preds[i].get("meta", {}).get("output_words"),
                     "seconds": preds[i].get("meta", {}).get("seconds")})
    return {"n": len(rows), "complete": len(rows) == len(ids),
            "rouge2_lemma_f": round(st.mean(r["rouge2"] for r in rows), 3) if rows else None,
            "rougeL_lemma_f": round(st.mean(r["rougeL"] for r in rows), 3) if rows else None,
            "rouge1_lemma_f": round(st.mean(r["rouge1"] for r in rows), 3) if rows else None,
            "output_words_mean": round(st.mean(r["words"] or 0 for r in rows), 1) if rows else None,
            "seconds_per_doc_mean": round(st.mean(r["seconds"] or 0 for r in rows), 1) if rows else None,
            "per_doc": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--prefix", default="llm_qwen7b", help="experiment ids are <prefix>_<mode>")
    ap.add_argument("--variants", nargs="+", default=list(llm.VARIANTS))
    ap.add_argument("--tuning-limit", type=int, default=None, help="plumbing tests only")
    ap.add_argument("--limit", type=int, default=None, help="plumbing tests only: docs per split")
    ap.add_argument("--modes", nargs="+", default=list(MODE_ORDER), choices=MODE_ORDER)
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--extra", default="", help="extra arguments passed to 30_llm_summarize.py, e.g. "
                    "'--hier-max-input-tokens 0'")
    a = ap.parse_args()
    extra = a.extra.split() if a.extra else []
    common = ["--model", a.model, *extra]
    hier_exp = f"{a.prefix}_hier"
    hier_root = data.RUNS_DIR / hier_exp
    hier_root.mkdir(parents=True, exist_ok=True)
    lf = open(data.RUNS_DIR / f"{a.prefix}_driver_log.txt", "a", encoding="utf-8")
    log(f"driver start: model={a.model} prefix={a.prefix} modes={a.modes} splits={a.splits}", lf)
    failures = []

    # ---------------------------------------------------------------- 1. tuning
    ids = [l.strip() for l in TUNING_IDS.read_text(encoding="utf-8").splitlines()
           if l.strip() and not l.startswith("#")]
    if a.tuning_limit:
        ids = ids[:a.tuning_limit]
    ids_file = TUNING_IDS
    if a.tuning_limit:
        ids_file = hier_root / "tuning_ids_subset.txt"
        ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
    refs = data.load_references("validation")
    tuning_path = hier_root / "tuning.json"
    results = {}
    for v in a.variants:
        rd = hier_root / "tuning" / v
        rc = run(["--mode", "hier", "--split", "validation", "--variant", v,
                  "--ids-file", str(ids_file), "--exp-name", hier_exp, "--run-dir", str(rd), *common], lf)
        if rc != 0:
            failures.append(f"tuning {v} rc={rc}")
        if (rd / "predictions.jsonl").exists():
            results[v] = score(rd / "predictions.jsonl", refs, ids)
    complete = {v: r for v, r in results.items() if r["complete"]}
    if not complete:
        log("no tuning variant completed; falling back to v1", lf)
        best = "v1"
    else:
        best = max(complete, key=lambda v: (complete[v]["rouge2_lemma_f"], complete[v]["rougeL_lemma_f"]))
    data.write_json(tuning_path, {
        "experiment": hier_exp, "model": a.model, "mode": "hier", "split": "validation",
        "tuned": "wording of the chunk/direct prompt (configs/prompts_ru.yaml variants)",
        "grid": {"prompt_variant": a.variants},
        "tuning_ids_file": str(ids_file), "n_docs": len(ids),
        "selection": "mean lemmatised ROUGE-2 F (rouge_ru.rouge(norm='lemma')), tie-break ROUGE-L; scores x100",
        "fixed": {"budget_mode": "ratio", "chunk_tokens": 8192, "group_size": 6, "extra_args": extra},
        "scores": {v: {k: r[k] for k in r if k != "per_doc"} for v, r in results.items()},
        "per_doc": {v: r["per_doc"] for v, r in results.items()},
        "chosen": {"prompt_variant": best},
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    summary = ", ".join(f"{v}: R2={r['rouge2_lemma_f']} RL={r['rougeL_lemma_f']} (n={r['n']})"
                        for v, r in results.items())
    log(f"tuning: {summary} -> chosen {best}", lf)

    # seed the hier validation run with the winner's tuning outputs
    src = hier_root / "tuning" / best
    dst = hier_root / "validation" / "seed0"
    if "hier" in a.modes and "validation" in a.splits and (src / "predictions.jsonl").exists() \
            and not (dst / "predictions.jsonl").exists():
        (dst / "intermediates").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "predictions.jsonl", dst / "predictions.jsonl")
        shutil.copy2(src / "config.json", dst / "config.json")
        for p in (src / "intermediates").glob("*.json"):
            shutil.copy2(p, dst / "intermediates" / p.name)
        log(f"seeded {dst} with {sum(1 for _ in open(dst / 'predictions.jsonl', encoding='utf-8'))} "
            f"tuning predictions of {best}", lf)

    # ---------------------------------------------------------------- 2. full runs
    for mode in MODE_ORDER:
        if mode not in a.modes:
            continue
        for split in a.splits:
            args = ["--mode", mode, "--split", split, "--exp-name", f"{a.prefix}_{mode}", *common]
            if mode != "title_only":
                args += ["--variant", best]
            if a.limit:
                args += ["--limit", str(a.limit)]
            rc = run(args, lf)
            if rc != 0:
                failures.append(f"{mode}/{split} rc={rc}")
    log(f"driver done; failures: {failures or 'none'}", lf)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
