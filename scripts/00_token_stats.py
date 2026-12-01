"""Token-length statistics of the dataset under several tokenizers (writes results/token_stats.json)."""
import json, sys, statistics as st
from pathlib import Path
from transformers import AutoTokenizer
DATA = Path(r"C:\Users\Azim\Desktop\брифли\датасет_саммаризатора_2026-11-04_v5")
OUT = Path(__file__).resolve().parents[1] / "results" / "token_stats.json"
toks = {
    "mt5_sentencepiece(mLongT5/mT5)": "google/mt5-base",
    "ruT5": "ai-forever/ruT5-base",
    "mbart50": "IlyaGusev/mbart_ru_sum_gazeta",
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
    "rubert-tiny2": "cointegrated/rubert-tiny2",
}
def q(a):
    a = sorted(a); n = len(a)
    return {"min": a[0], "p10": a[n//10], "p25": a[n//4], "p50": a[n//2], "p75": a[3*n//4], "p90": a[9*n//10], "max": a[-1], "mean": round(st.mean(a), 1)}
res = {}
for name, repo in toks.items():
    tk = AutoTokenizer.from_pretrained(repo)
    res[name] = {}
    for split in ["train", "validation", "test"]:
        src, tgt = [], []
        with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                src.append(len(tk(d["source_text"], add_special_tokens=False)["input_ids"]))
                tgt.append(len(tk(d["summary"], add_special_tokens=False)["input_ids"]))
        cover = {f"src_le_{L}": round(sum(s <= L for s in src) / len(src), 3) for L in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)}
        res[name][split] = {"source": q(src), "summary": q(tgt), **cover,
                            "sum_le_1024": round(sum(t <= 1024 for t in tgt) / len(tgt), 3),
                            "sum_le_2048": round(sum(t <= 2048 for t in tgt) / len(tgt), 3)}
        print(name, split, res[name][split], flush=True)
OUT.parent.mkdir(exist_ok=True, parents=True)
OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
