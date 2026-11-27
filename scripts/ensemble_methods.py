"""Equal-weight average of complementary methods: one gpt-oss-20b run plus other model families (no fitted weights).

Members, each trained on train only (or not trained at all) and each with dev and test probabilities:
  gpt-oss     gpt-oss-20b, improved prompt, MonoT5 top-20: the main run, fixed before any test run
  qwen        Qwen3.8-27B, same prompt and evidence
  team-nli    the team's fine-tuned DeBERTa-v3-large NLI classifier (CiteAudit repo, commit 78ca76e,
              results/classification/release/preds_s{0,1,2}), PubMedBERT top-20, mean of 3 seeds
  multivers   MultiVerS retrained on train only with MonoT5 top-20 (runs/topk20-clean-*), last epoch, mean of 3
              seeds. The authors' recipe and the released checkpoint train on train+dev, so they are left out.
The team NLI seeds were trained on train only; their epoch was picked on dev, which flatters them slightly on dev.
LLM scores are divided by their sum; classifier probabilities are used as they are. The label is the argmax of the
mean. --complementarity prints, on dev only, how often the members err together.

  python ensemble_methods.py --split dev --complementarity
  python ensemble_methods.py --split test
"""
import argparse
import glob
import itertools
from pathlib import Path

import numpy as np

from llm_ensemble import RELEASED, boot, load_scores, metrics
from llm_oversimplify import ROOT, read_jsonl
from llm_threeclass import LABELS, gold_label

TEAM = Path.home() / "CiteAudit-teammate/results/classification/release"
TEAM_FILE = {"dev": "dev.jsonl", "test": "ours_20r_test.jsonl"}
TEAM_KEYS = ["ACCURATE", "NOT_ACCURATE", "NOT ENOUGH INFO"]
SETS = {
    "gpt-oss + all three": ["gpt-oss", "qwen", "team-nli", "multivers"],
    "gpt-oss + team-nli": ["gpt-oss", "team-nli"],
}


def normalised(scores):
    total = np.nansum(scores, 1, keepdims=True)
    out = np.where(total > 0, scores / np.where(total > 0, total, 1), np.nan)
    return np.where(np.isnan(out), 1 / 3, out)


def members(split, ids):
    "Probabilities (n, 3) in LABELS order per member."
    out = {"gpt-oss": normalised(load_scores(f"gptoss20b/{split}-improved-topk_top20", ids)),
           "qwen": normalised(load_scores(f"qwen38-27b/{split}-improved-topk_top20", ids))}
    seeds = [{r["id"]: r for r in read_jsonl(TEAM / f"preds_s{s}" / TEAM_FILE[split])} for s in range(3)]
    out["team-nli"] = np.mean([[[d[i]["probs"][k] for k in TEAM_KEYS] for i in ids] for d in seeds], axis=0)
    runs = sorted(glob.glob(str(ROOT / "runs/topk20-clean-*/epoch5")))
    assert len(runs) == 3, runs
    seeds = [{r["id"]: r for r in read_jsonl(Path(r_) / f"predictions_{split}.jsonl")} for r_ in runs]
    out["multivers"] = np.mean([[[d[i]["probs"][k] for k in LABELS] for i in ids] for d in seeds], axis=0)
    return out


def system(prob):
    return np.array(LABELS)[prob.argmax(1)], prob[:, 1] - prob[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--complementarity", action="store_true")
    args = ap.parse_args()

    claims = read_jsonl(ROOT / f"data/topk/top20/claims_{args.split}.jsonl")
    ids = [c["id"] for c in claims]
    gold = np.array([gold_label(c) for c in claims])
    groups = np.array([c["cited_doc_ids"][0] // 1000 for c in claims])
    probs = members(args.split, ids)

    rows = {r["id"]: r for r in read_jsonl(ROOT / f"runs/llm-threeclass-gptoss20b/{args.split}-improved-topk_top20.jsonl")}
    systems = {"gpt-oss (main, stated label)": (np.array([rows[i].get("label", "UNJUDGED") for i in ids]),
                                                 probs["gpt-oss"][:, 1] - probs["gpt-oss"][:, 0])}
    systems.update({name: system(p) for name, p in probs.items()})
    for name, ms in SETS.items():
        systems[name] = system(np.mean([probs[m] for m in ms], axis=0))
    if args.split == "test":
        released = {r["id"]: r for r in read_jsonl(RELEASED)}
        systems["released ckpt"] = (np.array([released[i]["pred"] for i in ids]), None)

    print(f"{args.split}: {len(ids)} citations, {len(set(groups))} cited articles\n")
    for name, (pred, margin) in systems.items():
        print(f"{name:30s} " + "  ".join(f"{k} {v:.3f}" for k, v in metrics(gold, pred, margin).items()))

    if args.complementarity:
        wrong = {n: system(p)[0] != gold for n, p in probs.items()}
        print("\nError overlap (dev): both wrong / either wrong, and oracle accuracy of the pair")
        for a, b in itertools.combinations(probs, 2):
            both, either = np.mean(wrong[a] & wrong[b]), np.mean(wrong[a] | wrong[b])
            print(f"  {a:9s} {b:10s} both {both:.3f}  either {either:.3f}  jaccard {both / either:.2f}  "
                  f"oracle {1 - both:.3f}")
        return

    print("\nPaired differences (95% interval, articles resampled):")
    main_run = systems["gpt-oss (main, stated label)"]
    for name in SETS:
        for ref in ["gpt-oss (main, stated label)", "team-nli"] + (["released ckpt"] if args.split == "test" else []):
            d = boot(gold, groups, systems[name], systems[ref])
            print(f"  {name} - {ref}: " + "  ".join(f"{k} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                                                    for k, (v, lo, hi) in d.items() if not np.isnan(v)))


if __name__ == "__main__":
    main()
