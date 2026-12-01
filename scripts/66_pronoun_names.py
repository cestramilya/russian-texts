"""Pronoun -> name substitution inside an existing extraction (cheapest style lever, CPU only).

Synopses name characters; the source mostly says "он"/"она". Replacing a pronoun with the nearest
previously mentioned character of the same gender can only add lemma matches that the reference
already contains, and it removes the "who is this?" problem for a human reader.

  python scripts/66_pronoun_names.py --split validation --limit 20
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MASC = {"он", "его", "ему", "им", "нем", "него", "ним"}
FEM = {"она", "её", "ее", "ей", "ею", "ней", "неё", "нее"}
CAP = re.compile(r"\b[А-ЯЁ][а-яё\-]{2,}\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--run", default=str(ROOT / "runs" / "ext_hierext_ranknb" / "validation" / "seed42"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-gap", type=int, default=12, help="how many sentences back a name may be")
    ap.add_argument("--out", default=str(ROOT / "results" / "pronoun_names_validation.json"))
    a = ap.parse_args()

    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()

    preds = {}
    for line in (Path(a.run) / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        preds[r["id"]] = r

    base, subst, counts = [], [], []
    for ex in data.load_split(a.split, a.limit):
        p = preds.get(ex.id)
        if not p:
            continue
        sents = data.doc_sentences(ex)
        idx = p["sentence_indices"]
        # names per sentence index, with gender
        mentions = {}
        for si, s in enumerate(sents):
            for m in CAP.finditer(s):
                tok = m.group(0)
                parses = morph.parse(tok)
                if not parses:
                    continue
                t = parses[0].tag
                if not ({"Name", "Surn", "Patr"} & set(t.grammemes)):
                    continue
                g = t.gender
                if g not in ("masc", "femn"):
                    continue
                mentions.setdefault(si, []).append((parses[0].normal_form, g))
        new = []
        n_sub = 0
        for si in idx:
            s = sents[si]
            best = {}
            for back in range(si - 1, max(-1, si - 1 - a.max_gap), -1):
                for name, g in mentions.get(back, []):
                    if g not in best:
                        best[g] = name
            if best:
                def rep(m):
                    nonlocal n_sub
                    w = m.group(0)
                    g = "masc" if w.lower() == "он" else "femn"
                    if g in best:
                        n_sub += 1
                        return best[g]
                    return w
                s = re.sub(r"\b[Оо]н\b|\b[Оо]на\b", rep, s)
            new.append(s)
        text_base = "\n".join(sents[i] for i in idx)
        text_new = "\n".join(new)
        base.append(metrics.rouge_all(text_base, ex.summary)["rouge2_lemma_f"])
        subst.append(metrics.rouge_all(text_new, ex.summary)["rouge2_lemma_f"])
        counts.append(n_sub)
    print(f"n={len(base)} baseline R2 {np.mean(base):.2f} substituted {np.mean(subst):.2f} "
          f"(delta {np.mean(subst)-np.mean(base):+.2f}), mean substitutions {np.mean(counts):.1f}, "
          f"wins {sum(1 for b,s in zip(base,subst) if s>b)}/{len(base)}")
    Path(a.out).write_text(json.dumps({"n": len(base), "baseline": float(np.mean(base)),
                                       "substituted": float(np.mean(subst)),
                                       "mean_substitutions": float(np.mean(counts))}, indent=2),
                           encoding="utf-8")
    print("->", a.out)


if __name__ == "__main__":
    main()
