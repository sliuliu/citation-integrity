"""Stack gpt-oss-20b with the team's fine-tuned NLI classifier, fitted on train by cross-validation, test once.

Features per citation (6): gpt-oss-20b's three scores (improved prompt, MonoT5 top-20, normalised to sum 1; uniform
when unparsed) and the NLI classifier's three probabilities (DeBERTa-v3-large, CiteAudit repo at commit 78ca76e,
PubMedBERT top-20 evidence). On train the NLI probabilities are its 3-fold out-of-fold predictions
(results/classification/v5/cv_nli_f*/oof.jsonl, folds split by article), so no train citation is scored by a model
that saw it; on test they are the mean of its three final seeds (v5/final_nli_s*/ours_20r_test.jsonl).
The gpt-oss train scores come from llm_threeclass.py --split train (no training involved; the 8 train citations
quoted in the prompt are left out).

Model: multinomial logistic regression on the 6 features. The one choice, class_weight None or "balanced", and the
regularisation C in {0.1, 1, 10} are made by grouped 5-fold CV on train (groups = cited article), by macro-F1; then
the model is refitted on all of train and applied to test once. Labels are ours (gold_label); the NLI files differ
on 2 train and 2 test citations, which does not matter because only their probabilities are used.

  python llm_stack.py --cv      # train only: choose the setting
  python llm_stack.py --test    # fit on train with that setting and score test once
"""
import argparse
import glob
import itertools
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from llm_oversimplify import ROOT, read_jsonl
from llm_threeclass import LABELS, gold_label

TEAM = Path.home() / "CiteAudit-teammate/results/classification/v5"
NLI_KEYS = ["ACCURATE", "NOT_ACCURATE", "NOT ENOUGH INFO"]
LLM = ROOT / "runs/llm-threeclass-gptoss20b"
GRID = list(itertools.product([None, "balanced"], [0.1, 1.0, 10.0]))


def llm_rows(split):
    if split == "train":
        rows = [r for p in sorted(glob.glob(str(LLM / "train-improved-topk_top20.part*of*.jsonl"))) for r in read_jsonl(p)]
    else:
        rows = read_jsonl(LLM / f"{split}-improved-topk_top20.jsonl")
    return {r["id"]: r for r in rows}


def nli_rows(split):
    if split == "train":
        return [{r["id"]: r for p in sorted(glob.glob(str(TEAM / "cv_nli_f*/oof.jsonl"))) for r in read_jsonl(p)}]
    return [{r["id"]: r for r in read_jsonl(TEAM / f"final_nli_s{s}/ours_20r_test.jsonl")} for s in range(3)]


def features(split):
    "ids, X (n, 6), gold, article groups, gpt-oss stated labels; train citations without a gpt-oss row are dropped."
    claims = read_jsonl(ROOT / f"data/topk/top20/claims_{split}.jsonl")
    llm, nli = llm_rows(split), nli_rows(split)
    claims = [c for c in claims if c["id"] in llm]
    X, llm_label = [], []
    for c in claims:
        r = llm[c["id"]]
        s = np.array([r["scores"][k] for k in LABELS], float) if "scores" in r else np.ones(3)
        s = s / s.sum() if s.sum() > 0 else np.ones(3) / 3
        p = np.mean([[seed[c["id"]]["probs"][k] for k in NLI_KEYS] for seed in nli], axis=0)
        X.append(np.concatenate([s, p]))
        llm_label.append(r.get("label", "UNJUDGED"))
    ids = [c["id"] for c in claims]
    gold = np.array([gold_label(c) for c in claims])
    groups = np.array([c["cited_doc_ids"][0] // 1000 for c in claims])
    return ids, np.array(X), gold, groups, np.array(llm_label)


def fit(X, y, weight, C):
    return LogisticRegression(C=C, class_weight=weight, max_iter=2000).fit(X, y)


def scores(gold, pred, margin):
    binary = np.isin(gold, LABELS[:2])
    return {"micro": float(np.mean(gold == pred)),
            "macro": f1_score(gold, pred, labels=LABELS, average="macro"),
            "N_ACC F1": f1_score(gold, pred, labels=["NOT_ACCURATE"], average="macro", zero_division=0),
            "IRR F1": f1_score(gold, pred, labels=["IRRELEVANT"], average="macro", zero_division=0),
            "AUC": roc_auc_score(gold[binary] == "NOT_ACCURATE", margin[binary])}


def show(name, m):
    print(f"{name:34s} " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()))


def cv(X, gold, groups):
    "Out-of-fold predictions for every grid setting, grouped 5-fold by cited article."
    out = {}
    folds = list(GroupKFold(n_splits=5).split(X, gold, groups))
    for weight, C in GRID:
        prob = np.zeros((len(gold), 3))
        for tr, va in folds:
            m = fit(X[tr], gold[tr], weight, C)
            prob[va] = m.predict_proba(X[va])[:, [list(m.classes_).index(k) for k in LABELS]]
        out[(weight, C)] = prob
    return out


def baselines(X, gold, llm_label):
    "gpt-oss alone (its stated label) and the NLI classifier alone (argmax), for reference."
    show("gpt-oss alone (stated label)", scores(gold, llm_label, X[:, 1] - X[:, 0]))
    show("NLI alone (argmax)", scores(gold, np.array(LABELS)[X[:, 3:].argmax(1)], X[:, 4] - X[:, 3]))


def chosen(X, gold, groups):
    results = cv(X, gold, groups)
    best = max(results, key=lambda k: f1_score(gold, np.array(LABELS)[results[k].argmax(1)], labels=LABELS,
                                                average="macro"))
    return results, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    ids, X, gold, groups, llm_label = features("train")
    print(f"train: {len(ids)} citations with a gpt-oss answer, {len(set(groups))} cited articles\n")
    results, best = chosen(X, gold, groups)
    if args.cv:
        baselines(X, gold, llm_label)
        for k, prob in results.items():
            show(f"stack weight={k[0]} C={k[1]}" + (" <- chosen" if k == best else ""),
                 scores(gold, np.array(LABELS)[prob.argmax(1)], prob[:, 1] - prob[:, 0]))
    if args.test:
        model = fit(X, gold, *best)
        t_ids, tX, tgold, tgroups, tllm = features("test")
        assert len(t_ids) == 606
        prob = model.predict_proba(tX)[:, [list(model.classes_).index(k) for k in LABELS]]
        pred = np.array(LABELS)[prob.argmax(1)]
        print(f"test: setting weight={best[0]} C={best[1]} chosen on train CV")
        baselines(tX, tgold, tllm)
        show("stack", scores(tgold, pred, prob[:, 1] - prob[:, 0]))
        print("coefficients (rows ACC, N_ACC, IRR; columns gpt-oss ACC/N_ACC/IRR, NLI ACC/N_ACC/NEI):")
        print(np.round(model.coef_[[list(model.classes_).index(k) for k in LABELS]], 2))
        out = ROOT / "runs/llm-stack/test-predictions.jsonl"
        out.parent.mkdir(exist_ok=True)
        import json
        with open(out, "w") as f:
            for i, g, p, pr in zip(t_ids, tgold, pred, prob):
                f.write(json.dumps({"id": i, "gold": g, "pred": p, "probs": dict(zip(LABELS, map(float, pr)))}) + "\n")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
