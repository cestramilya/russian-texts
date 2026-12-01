"""LoRA rewriter over the extractive plan (the lever the user asked to test).

Pairs are document-level: the HierExt extraction of a book (what the system would output) and the
human synopsis (what it should output). A QLoRA adapter on Qwen2.5-7B-Instruct is trained to map
the former to the latter, which teaches the model to produce reference-style phrasing while keeping
the extracted content. Evaluation is on validation only.

  python scripts/62_lora.py --stage build
  python scripts/62_lora.py --stage train --epochs 1
  python scripts/62_lora.py --stage predict --split validation --limit 40
"""
import sys as _sys, os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from brifly import data, hierext, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "cache" / "lora_pairs"
EXP = "ext_hierext_lora"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = ("Ниже — фрагменты романа. Собери из них связный пересказ примерно на {budget} слов. "
          "Сохраняй исходные формулировки и имена персонажей, меняй текст как можно меньше: "
          "убирай только повторы и вводные обороты, связывай фрагменты между собой. "
          "Порядок событий — как в книге, ничего не добавляй от себя.\n\nФрагменты:\n{text}\n\nПересказ:")


def extraction(ex, split, model, device, window, budget_mode="fixed"):
    emb, idx = hierext.load_embeddings(split, ex.id)
    sc = hierext.score_document(model, emb, window, device)
    sents = data.doc_sentences(ex)
    sl = data.doc_sentence_lemmas(ex)
    budget = data.length_budget(sum(len(s) for s in sl), budget_mode)
    sel = hierext.select_sentences(sc, sl, budget)
    return "\n".join(sents[i] for i in sel), budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "train", "predict"])
    ap.add_argument("--split", default="validation", choices=data.SPLITS)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2304)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--adapter", default=str(ROOT / "runs" / EXP / "adapter"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    device = "cuda"

    if a.stage == "build":
        ck_cfg = json.loads((ROOT / "runs" / "ext_hierext" / "validation" / "seed42" / "config.json")
                            .read_text(encoding="utf-8"))
        model, _ = hierext.load_model(Path(ck_cfg["checkpoint"]))
        window = int(ck_cfg["hp_window"])
        PAIRS.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation"):
            out = PAIRS / f"{split}.jsonl"
            if out.exists():
                print(f"{out} exists", flush=True)
                continue
            t0 = time.time()
            n = 0
            with out.open("w", encoding="utf-8") as f:
                for ex in data.load_split(split, a.limit):
                    text, budget = extraction(ex, split, model, device, window)
                    f.write(json.dumps({"id": ex.id, "input": text, "target": ex.summary,
                                        "budget": budget}, ensure_ascii=False) + "\n")
                    n += 1
            print(f"{split}: {n} pairs in {time.time()-t0:.0f}s -> {out}", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(a.model)

    if a.stage == "train":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb,
                                                     device_map="auto")
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
        rows = [json.loads(x) for x in (PAIRS / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        if a.limit:
            rows = rows[:a.limit]
        t0 = time.time()
        model.train()
        step = 0
        for ep in range(a.epochs):
            opt.zero_grad()
            for k, r in enumerate(rows):
                prompt = PROMPT.format(budget=r["budget"], text=r["input"][:6000])
                full = prompt + " " + r["target"]
                ids_p = tok(prompt, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids
                ids = tok(full, return_tensors="pt", truncation=True, max_length=a.max_len).input_ids
                labels = ids.clone()
                labels[:, :ids_p.shape[1]] = -100
                out = model(input_ids=ids.to(device), labels=labels.to(device))
                loss = out.loss / a.accum
                loss.backward()
                if (k + 1) % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step(); opt.zero_grad(); step += 1
                if (k + 1) % 25 == 0:
                    print(f"ep{ep} {k+1}/{len(rows)} loss {float(out.loss):.4f} step {step} "
                          f"{time.time()-t0:.0f}s", flush=True)
        model.save_pretrained(a.adapter)
        tok.save_pretrained(a.adapter)
        print("->", a.adapter)
        return

    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, a.adapter).eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(x) for x in (PAIRS / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    if a.limit:
        rows = rows[:a.limit]
    refs = data.load_references(a.split)
    out_rows = []
    t0 = time.time()
    for k in range(0, len(rows), a.batch):
        chunk = rows[k:k + a.batch]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(budget=r["budget"], text=r["input"][:6000])}],
                                           add_generation_prompt=True, tokenize=False) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
        max_new = max(int(r["budget"] * 1.3) + 64 for r in chunk)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 temperature=None, top_p=None)
        for r, seq in zip(chunk, gen):
            text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            rr = metrics.rouge_all(text, refs[r["id"]])
            rr_in = metrics.rouge_all(r["input"], refs[r["id"]])
            out_rows.append({"id": r["id"], "r2": rr["rouge2_lemma_f"], "r2_input": rr_in["rouge2_lemma_f"],
                             "words": len(text.split()), "text": text})
            print(f"[{len(out_rows)}/{len(rows)}] {r['id']} R2 {rr_in['rouge2_lemma_f']:.1f} -> "
                  f"{rr['rouge2_lemma_f']:.1f} ({time.time()-t0:.0f}s)", flush=True)
    m_r2 = float(np.mean([x["r2"] for x in out_rows]))
    m_in = float(np.mean([x["r2_input"] for x in out_rows]))
    print(f"{a.split}: rewrite {m_r2:.2f} vs extraction {m_in:.2f} (delta {m_r2-m_in:+.2f}, "
          f"wins {sum(1 for x in out_rows if x['r2'] > x['r2_input'])}/{len(out_rows)})")
    p = Path(a.out or ROOT / "results" / f"lora_{a.split}.json")
    p.write_text(json.dumps({"model": a.model, "adapter": a.adapter, "split": a.split,
                             "n": len(out_rows), "rewrite_r2": m_r2, "extraction_r2": m_in,
                             "docs": out_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", p)


if __name__ == "__main__":
    main()
