"""Equal-weight ensembles of the three-way LLM runs already judged (no new model calls, no fitted weights).

Each member's three scores (0-100) are divided by their sum, the members are averaged per citation, and the label is
the argmax; a member without a parsed answer is left out for that citation. Nothing is tuned, so dev cannot pick noise.
Two member sets, fixed before the ensembles were scored on dev or test (the members' own test scores were known):
  all       every run judged on both dev and test with the improved prompt and MonoT5 top-20 evidence: gpt-oss-20b
            (fixed top-20, agent start none, select K=10), Qwen3.8-27B, MedGemma 27B
  no-medgemma  the same without MedGemma, the worst model on dev (macro .485)
Also reported: the dev-fixed irrelevant_score >= 15 rule (IRR_THRESHOLD) on the averaged scores.
Compared with gpt-oss on the fixed top-20 (the main run) and, on test, with the released MultiVerS checkpoint; 95%
intervals from a bootstrap over cited articles.

  python llm_ensemble.py --split dev
  python llm_ensemble.py --split test
"""
import argparse

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from llm_oversimplify import ROOT, read_jsonl
from llm_threeclass import IRR_THRESHOLD, LABELS, gold_label, threshold_label

RUNS = {
    "gpt-oss top-20": "gptoss20b/{split}-improved-topk_top20",
    "gpt-oss agent": "gptoss20b/{split}-agent-none",
    "gpt-oss select10": "gptoss20b/{split}-select10-topk_top20",
    "Qwen top-20": "qwen38-27b/{split}-improved-topk_top20",
    "MedGemma top-20": "medgemma27b/{split}-improved-topk_top20",
}
SETS = {
    "all": list(RUNS),
    "no-medgemma": [r for r in RUNS if r != "MedGemma top-20"],
}
RELEASED = ROOT / "runs/02-released-ckpt-our-top20-test/predictions.jsonl"


def load_scores(run, ids):
    "Scores (n, 3) on the 0-100 scale, NaN where the answer was not parsed."
    rows = {r["id"]: r for r in read_jsonl(ROOT / f"runs/llm-threeclass-{run}.jsonl")}
    assert set(ids) <= set(rows), run
    return np.array([[rows[i]["scores"][k] for k in LABELS] if "scores" in rows[i] else [np.nan] * 3 for i in ids],
                    dtype=float)


def average(members):
    "Mean of the members' normalised scores, rescaled to 0-100; a uniform row if no member answered."
    probs = []
    for s in members:
        total = s.sum(1, keepdims=True)
        probs.append(np.where(total > 0, s / np.where(total > 0, total, 1), 1 / 3))
    mean = np.nanmean(np.stack(probs), axis=0)
    return 100 * np.where(np.isnan(mean), 1 / 3, mean)


def labels_from(scores, threshold=False):
    pred = np.array(LABELS)[scores.argmax(1)]
    if threshold:
        pred = np.where(scores[:, 2] >= IRR_THRESHOLD, "IRRELEVANT", pred)
    return pred


def metrics(gold, pred, margin):
    binary = np.isin(gold, LABELS[:2])
    out = {"micro": float(np.mean(gold == pred)),
           "macro": f1_score(gold, pred, labels=LABELS, average="macro"),
           "N_ACC F1": f1_score(gold, pred, labels=["NOT_ACCURATE"], average="macro", zero_division=0),
           "IRR F1": f1_score(gold, pred, labels=["IRRELEVANT"], average="macro", zero_division=0)}
    out["AUC"] = roc_auc_score(gold[binary] == "NOT_ACCURATE", margin[binary]) if margin is not None else np.nan
    return out


def boot(gold, groups, a, b, n=2000, seed=0):
    "Observed metric(a) - metric(b) and a 95% interval, resampling whole cited articles. a, b: (pred, margin)."
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    obs = {k: v - metrics(gold, *b)[k] for k, v in metrics(gold, *a).items()}
    diffs = {k: [] for k in obs}
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(len(members), size=len(members))])
        ma = metrics(gold[idx], a[0][idx], None if a[1] is None else a[1][idx])
        mb = metrics(gold[idx], b[0][idx], None if b[1] is None else b[1][idx])
        for k in obs:
            diffs[k].append(ma[k] - mb[k])
    return {k: (obs[k], *np.nanpercentile(diffs[k], [2.5, 97.5])) for k in obs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args()

    claims = read_jsonl(ROOT / f"data/topk/top20/claims_{args.split}.jsonl")
    ids = [c["id"] for c in claims]
    gold = np.array([gold_label(c) for c in claims])
    groups = np.array([c["cited_doc_ids"][0] // 1000 for c in claims])
    scores = {name: load_scores(run.format(split=args.split), ids) for name, run in RUNS.items()}

    # The main run as reported: the label the model wrote (unparsed counts as wrong), and the irr>=15 rule. Its
    # stated label and the argmax of its own scores differ on about 6% of citations, so the argmax of the main run
    # alone is shown too, to separate the effect of averaging from that of reading labels off the scores.
    rows = {r["id"]: r for r in read_jsonl(ROOT / f"runs/llm-threeclass-{RUNS['gpt-oss top-20'].format(split=args.split)}.jsonl")}
    main_scores = np.nan_to_num(scores["gpt-oss top-20"], nan=100 / 3)
    margin = main_scores[:, 1] - main_scores[:, 0]
    systems = {"gpt-oss top-20 (main)": (np.array([rows[i].get("label", "UNJUDGED") for i in ids]), margin),
               "gpt-oss top-20 irr>=15": (np.array([threshold_label(rows[i]) for i in ids]), margin),
               "gpt-oss top-20 score argmax": (labels_from(main_scores), margin)}
    for name, members in SETS.items():
        avg = average([scores[m] for m in members])
        systems[f"ensemble {name}"] = (labels_from(avg), avg[:, 1] - avg[:, 0])
        systems[f"ensemble {name} irr>=15"] = (labels_from(avg, True), avg[:, 1] - avg[:, 0])
    if args.split == "test":
        released = {r["id"]: r for r in read_jsonl(RELEASED)}
        assert all(released[i]["gold"] == g for i, g in zip(ids, gold))
        systems = {"released ckpt": (np.array([released[i]["pred"] for i in ids]), None), **systems}

    print(f"{args.split}: {len(ids)} citations, {len(set(groups))} cited articles\n")
    for name, (pred, margin) in systems.items():
        m = metrics(gold, pred, margin)
        print(f"{name:32s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))

    print("\nPaired differences (95% interval, articles resampled):")
    pairs = [(f"ensemble {s}{t}", f"gpt-oss top-20{' (main)' if not t else ' irr>=15'}") for s in SETS for t in ("", " irr>=15")]
    pairs += [(f"ensemble {s}", "gpt-oss top-20 score argmax") for s in SETS]
    if args.split == "test":
        pairs += [(f"ensemble {s}{t}", "released ckpt") for s in SETS for t in ("", " irr>=15")]
    for a, b in pairs:
        d = boot(gold, groups, systems[a], systems[b])
        print(f"  {a} - {b}: " + "  ".join(f"{k} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (v, lo, hi) in d.items()
                                           if not np.isnan(v)))


if __name__ == "__main__":
    main()
