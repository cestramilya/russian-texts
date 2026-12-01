"""Lever 2 cheap check: rewrite the oracle selection with Qwen2.5-7B and measure the gain.

Oracle selection is the ceiling of extraction; rewriting it isolates the rewording layer from
selection quality. Run on the 29 short validation documents already used for prompt tuning.

  python scripts/50_oracle_rewrite.py --model Qwen/Qwen2.5-7B-Instruct
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "Ты редактор, который превращает фрагменты романа в связный краткий пересказ на русском языке."


def prompt(text: str, budget: int) -> str:
    return (f"Ниже — фрагменты романа в порядке следования по книге. Перепиши их в связный пересказ "
            f"объёмом около {budget} слов. Сохрани всех персонажей, их имена и порядок событий. "
            f"Не добавляй событий, которых нет в тексте. Пиши в прошедшем времени, нейтральным стилем.\n\n{text}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--ids", default=str(ROOT / "configs" / "llm_tuning_ids.txt"))
    ap.add_argument("--oracle-run", default=str(ROOT / "runs" / "ext_oracle" / "validation" / "seed0"))
    ap.add_argument("--out", default=str(ROOT / "results" / "oracle_rewrite_validation.json"))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    ids = [ln.strip() for ln in Path(a.ids).read_text(encoding="utf-8").splitlines()
           if ln.strip() and not ln.startswith("#")]
    if a.limit:
        ids = ids[:a.limit]
    preds = {r["id"]: r for r in map(json.loads, Path(a.oracle_run, "predictions.jsonl")
                                     .read_text(encoding="utf-8").splitlines())}
    refs = data.load_references("validation")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    rows = []
    t0 = time.time()
    for k, doc in enumerate(ids, 1):
        text = preds[doc]["summary"]
        ref = refs[doc]
        budget = len(ref.split())
        base = metrics.rouge_all(text, ref)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt(text, budget)}]
        ids_t = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids_t, max_new_tokens=int(budget * 1.8) + 64, do_sample=False,
                                 temperature=None, top_p=None)
        new = tok.decode(out[0][ids_t.shape[1]:], skip_special_tokens=True).strip()
        new = re.sub(r"^\s*(Пересказ|Краткий пересказ)\s*:\s*", "", new)
        rew = metrics.rouge_all(new, ref)
        rows.append({"id": doc, "budget_words": budget,
                     "extractive_r2": base["rouge2_lemma_f"], "rewritten_r2": rew["rouge2_lemma_f"],
                     "extractive_r1": base["rouge1_lemma_f"], "rewritten_r1": rew["rouge1_lemma_f"],
                     "extractive_words": len(text.split()), "rewritten_words": len(new.split()),
                     "rewritten": new})
        print(f"[{k}/{len(ids)}] {doc} R2 {base['rouge2_lemma_f']:.2f} -> {rew['rouge2_lemma_f']:.2f} "
              f"words {len(text.split())} -> {len(new.split())}", flush=True)

    n = len(rows)
    ext = sum(r["extractive_r2"] for r in rows) / n
    rew = sum(r["rewritten_r2"] for r in rows) / n
    d = [r["rewritten_r2"] - r["extractive_r2"] for r in rows]
    import statistics
    res = {"model": a.model, "n_docs": n, "extractive_r2": ext, "rewritten_r2": rew,
           "delta": rew - ext, "sd_delta": statistics.stdev(d) if n > 1 else 0.0,
           "wins": sum(1 for x in d if x > 0), "docs": rows,
           "wall_seconds": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"oracle extractive R2 {ext:.2f} -> rewritten {rew:.2f} (delta {rew - ext:+.2f}, "
          f"wins {res['wins']}/{n}) -> {a.out}")


if __name__ == "__main__":
    main()
