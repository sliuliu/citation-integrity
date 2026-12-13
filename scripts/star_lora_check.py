"""Feasibility check for STaR-style self-distillation of gpt-oss-20b: can LoRA train it on two A40s?

STaR (Zelikman et al. 2022) fine-tunes a model on its own reasoning for the train citations it got right. Before
spending GPU days on that, this job answers four questions on a small sample:
  1. memory   does LoRA training fit beside the bf16 weights (MXFP4 expanded on load), at the sequence lengths of
              real STaR data? Train prompt + answer is 3.1k tokens at the median, 3.8k at p90, 4.8k at p99.
  2. speed    seconds per training example, to cost a full run
  3. learning does the loss on the answer tokens go down over one pass of N examples
  4. format   does the adapted model still give parsable answers (10 dev citations, compared with the base run)
The real STaR data needs the model's own reasoning, which the train run did not save (only a one-sentence
explanation). Here the explanation stands in for the reasoning, which is enough for questions 2-4; question 1 is
answered by forward and backward passes on synthetic sequences of 3k, 4k, 5k and 6k tokens with no optimiser step.
Nothing here is evaluated on test, and the adapter is not used for any reported number.

  python star_lora_check.py --n 100        # on CARC, carc/star_lora_check.sbatch
"""
import argparse
import json
import random
import time

from llm_oversimplify import ROOT, read_jsonl
from llm_threeclass import FINAL, LABELS, build, parse_answer

MODEL = "openai/gpt-oss-20b"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]  # attention only; the experts are 3-D parameters, not Linear layers
OUT = ROOT / "checkpoints/star-check"


def answer_json(row):
    "The improved prompt's answer, rebuilt from a parsed row, in the key order the prompt lists."
    s = row["scores"]
    return json.dumps({"explanation": row["explanation"], "error_type": row["error_type"],
                       "accurate_score": s["ACCURATE"], "not_accurate_score": s["NOT_ACCURATE"],
                       "irrelevant_score": s["IRRELEVANT"], "label": row["label"]}, ensure_ascii=False)


def examples(n, seed):
    "n train citations gpt-oss answered correctly, balanced over the three labels as far as they allow."
    rows = {r["id"]: r for p in sorted((ROOT / "runs/llm-threeclass-gptoss20b").glob("train-improved-topk_top20.part*of6.jsonl"))
            for r in read_jsonl(p)}
    correct = [rq for rq in build("improved", "topk/top20", "train")
               if rows.get(rq["id"], {}).get("label") == rq["gold"]]
    rng = random.Random(seed)
    by_label = {}
    for rq in correct:
        by_label.setdefault(rq["gold"], []).append(rq)
    picked = []
    for label, items in sorted(by_label.items()):
        rng.shuffle(items)
        picked += items[: n // 3]
    rest = [rq for rq in correct if rq not in picked]
    rng.shuffle(rest)
    picked += rest[: n - len(picked)]
    rng.shuffle(picked)
    for rq in picked:
        row = rows[rq["id"]]
        rq["target"] = {"role": "assistant", "thinking": row["explanation"], "content": answer_json(row)}
    return picked


def tokenize(tok, rq):
    "input_ids and labels; only the assistant's analysis and final answer are trained on."
    prompt = tok.apply_chat_template(rq["messages"], add_generation_prompt=True, reasoning_effort="medium", tokenize=False)
    full = tok.apply_chat_template(rq["messages"] + [rq["target"]], reasoning_effort="medium", tokenize=False)
    assert full.startswith(prompt), "the training text must extend the inference prompt"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    assert ids[: len(p_ids)] == p_ids
    return ids, [-100] * len(p_ids) + ids[len(p_ids):]


def gib(torch):
    return [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accumulate", type=int, default=8)
    ap.add_argument("--dev", type=int, default=10, help="dev citations for the format check")
    ap.add_argument("--max-memory", default="21GiB,25GiB", help="weight budget per GPU; the rest is for training")
    ap.add_argument("--seed", type=int, default=76)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    data = examples(args.n, args.seed)  # prepared before the model loads, so a format problem fails in seconds
    encoded = [tokenize(tok, rq) for rq in data]
    lengths = sorted(len(ids) for ids, _ in encoded)
    counts = ", ".join(f"{k} {sum(d['gold'] == k for d in data)}" for k in LABELS)
    print(f"{len(data)} train examples ({counts}), "
          f"tokens median {lengths[len(lengths) // 2]}, max {lengths[-1]}; trained tokens per example "
          f"{sum(sum(l != -100 for l in lab) for _, lab in encoded) // len(encoded)}", flush=True)
    budget = dict(enumerate(args.max_memory.split(",")))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="auto", max_memory=budget,
                                                 quantization_config=Mxfp4Config(dequantize=True))
    print(f"loaded in {time.time() - t0:.0f} s, weights GiB per GPU:",
          [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)
    placed = set(model.hf_device_map.values())
    assert placed <= {0, 1}, f"weights spilled off the GPUs ({placed}); raise --max-memory"
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    first = next(model.parameters()).device

    # 1. memory at real STaR lengths: one forward and backward per length, gradients discarded
    model.train()
    for length in (3072, 4096, 5120, 6144):
        torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(1000, 100000, (1, length), device=first)
        try:
            t = time.time()
            model(input_ids=ids, labels=ids).loss.backward()
            print(f"memory check {length} tokens: ok, {time.time() - t:.1f} s, peak GiB per GPU {gib(torch)}", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"memory check {length} tokens: OUT OF MEMORY, peak GiB per GPU {gib(torch)}", flush=True)
            break
        finally:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    # 2-3. one pass over n correct train answers
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    t, losses, window = time.time(), [], []
    for step, (ids, labels) in enumerate(encoded, 1):
        out = model(input_ids=torch.tensor([ids], device=first), labels=torch.tensor([labels], device=first))
        (out.loss / args.accumulate).backward()
        window.append(out.loss.item())
        if step % args.accumulate == 0 or step == len(data):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(sum(window) / len(window))
            print(f"step {len(losses)}: examples {step}/{len(data)}, mean answer loss {losses[-1]:.3f}, "
                  f"{(time.time() - t) / step:.1f} s per example, {len(ids)} tokens last", flush=True)
            window = []
    print(f"training peak GiB per GPU {gib(torch)}; loss first step {losses[0]:.3f}, last step {losses[-1]:.3f}",
          flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    print(f"adapter -> {OUT}", flush=True)

    # 4. format check on dev with the adapter, against the base run's answers
    model.eval()
    model.config.use_cache = True
    base = {r["id"]: r for r in read_jsonl(ROOT / "runs/llm-threeclass-gptoss20b/dev-improved-topk_top20.jsonl")}
    parsed = agree = 0
    for rq in build("improved", "topk/top20", "dev")[: args.dev]:
        ids = tok.apply_chat_template(rq["messages"], add_generation_prompt=True, reasoning_effort="medium",
                                      return_tensors="pt", return_dict=True).to(first)
        with torch.inference_mode():
            gen = model.generate(**ids, max_new_tokens=4096, do_sample=False)
        text = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
        final = FINAL.search(text)
        answer = parse_answer("improved", final.group(1) if final else None)
        parsed += answer is not None
        agree += bool(answer) and answer["label"] == base[rq["id"]].get("label")
        print(f"dev {rq['id']}: gold {rq['gold']}, base {base[rq['id']].get('label')}, "
              f"adapted {answer['label'] if answer else 'UNPARSED'}, {len(gen[0]) - ids['input_ids'].shape[1]} tokens",
              flush=True)
    print(f"format check: {parsed}/{args.dev} parsed, {agree} agree with the base model", flush=True)


if __name__ == "__main__":
    main()
