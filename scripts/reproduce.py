# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Recompute the paper's numbers from the files in data/.

Writes one CSV per table or figure to results/. With --check it also
compares the output with the numbers printed in the paper and stops at the
first difference. README.md lists the numbers that differ from the paper
and why.

    python scripts/reproduce.py [--check]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
VARIANTS = ["alpha", "beta", "gamma", "delta", "epsilon"]
MEASURES = {"accuracy": "Accuracy", "doubt": "Doubt", "change": "Change of Opinion"}


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    participants = pd.read_csv(DATA / "participants.csv")
    stimuli = pd.read_csv(DATA / "stimuli.csv")
    responses = pd.read_csv(DATA / "responses.csv", keep_default_na=False)
    responses = responses.merge(stimuli[["image_id", "variant", "position", "type", "ai_score_shown"]], on="image_id")
    responses["truth"] = np.where(responses.type == "R", "real", "ai")
    return participants, stimuli, responses


def answered(responses: pd.DataFrame) -> pd.DataFrame:
    """The 11,170 answers given in full."""
    return responses[responses.final_choice != ""].copy()


def paper_scoring(responses: pd.DataFrame) -> pd.DataFrame:
    """Score the 20 blank answers the way the paper's tests did.

    A blank first answer counts as "ai", a blank doubt as "no" and a blank
    final choice as "change", so the final answer is the opposite of the
    first one.
    """
    r = responses.copy()
    blank = r.final_choice == ""
    r.loc[r.initial_answer == "", "initial_answer"] = "ai"
    r.loc[r.doubt == "", "doubt"] = "no"
    r.loc[blank, "final_choice"] = "change"
    r.loc[blank, "final_answer"] = np.where(r.loc[blank, "initial_answer"] == "real", "ai", "real")
    return r


def per_participant(responses: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    r = responses.assign(
        accuracy=(responses.final_answer == responses.truth) * 100.0,
        doubt=(responses.doubt == "yes") * 100.0,
        change=(responses.final_choice == "change") * 100.0,
    )
    scores = r.groupby("participant_id")[list(MEASURES)].mean()
    return participants.set_index("participant_id").join(scores).reset_index()


def p_text(p: float) -> str:
    return "p < .001" if p < 0.001 else f"p = {p:.3f}"


def demographic_tests(scores: pd.DataFrame) -> pd.DataFrame:
    """Table 4 and the ANOVAs of Tables 5-9: gender t-tests, age and study-area ANOVAs."""
    rows = []
    for v in VARIANTS:
        d = scores[scores.variant == v]
        for col, name in MEASURES.items():
            men, women = d.loc[d.gender == "male", col], d.loc[d.gender == "female", col]
            t, p = stats.ttest_ind(men, women)
            n1, n2 = len(men), len(women)
            pooled = np.sqrt(((n1 - 1) * men.var() + (n2 - 1) * women.var()) / (n1 + n2 - 2))
            rows.append(
                (
                    "Gender",
                    v,
                    name,
                    "t-test",
                    f"t({n1 + n2 - 2}) = {t:.2f}",
                    p,
                    f"d = {(men.mean() - women.mean()) / pooled:.3f}",
                )
            )
    for factor, label in [("age", "Age"), ("study_area", "Department")]:
        for v in VARIANTS:
            d = scores[scores.variant == v]
            for col, name in MEASURES.items():
                groups = [g[col].to_numpy() for _, g in d.groupby(factor)]
                f, p = stats.f_oneway(*groups)
                df1, df2 = len(groups) - 1, len(d) - len(groups)
                eta = f * df1 / (f * df1 + df2)
                rows.append((label, v, name, "ANOVA", f"F({df1}, {df2}) = {f:.2f}", p, f"ηp² = {eta:.3f}"))
    out = pd.DataFrame(
        rows, columns=["analysis", "variant", "dependent_var", "test_type", "statistic", "p", "effect_size"]
    )
    out["variant"] = out.variant.str.capitalize()
    out["p_value"] = out.p.map(p_text)
    out["significance"] = np.where(out.p < 0.05, "significant", "not significant")
    return out[
        ["analysis", "variant", "dependent_var", "test_type", "statistic", "p_value", "effect_size", "significance"]
    ]


def accuracy_by_variant(responses: pd.DataFrame, participants: pd.DataFrame) -> pd.DataFrame:
    """Table 3, scored with each variant's own answer key.

    As in the paper, each measure is the mean over the 15 images of the
    variant, and accuracy is the share of correct first answers.
    """
    r = answered(responses)
    r["accuracy"] = (r.initial_answer == r.truth) * 100.0
    r["doubt_"] = (r.doubt == "yes") * 100.0
    r["change"] = (r.final_choice == "change") * 100.0
    rows = []
    for v in VARIANTS:
        per_image = r[r.variant == v].groupby("image_id")[["accuracy", "doubt_", "change"]].mean()
        acc = per_image.accuracy
        half = stats.t.ppf(0.975, len(acc) - 1) * stats.sem(acc)
        rows.append(
            {
                "variant": v,
                "participants": int((participants.variant == v).sum()),
                "mean_accuracy": acc.mean(),
                "sd_accuracy": acc.std(),
                "ci95_low": acc.mean() - half,
                "ci95_high": acc.mean() + half,
                "mean_doubt": per_image.doubt_.mean(),
                "opinion_change": per_image.change.mean(),
                "cohens_d_vs_50": (acc.mean() - 50) / acc.std(),
                "p_vs_50": stats.ttest_1samp(acc, 50).pvalue,
            }
        )
    return pd.DataFrame(rows)


def accuracy_by_type(responses: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of the first answer on real and on generated images."""
    r = answered(responses)
    r["accuracy"] = (r.initial_answer == r.truth) * 100.0
    r["kind"] = np.where(r.type == "R", "real", "ai_generated")
    out = r.groupby(["variant", "kind"]).accuracy.mean().unstack()
    out.loc["all"] = r.groupby("kind").accuracy.mean()
    out = out.reindex([*VARIANTS, "all"])[["real", "ai_generated"]]
    out["all_images"] = [*(r.groupby("variant").accuracy.mean().reindex(VARIANTS)), r.accuracy.mean()]
    return out.reset_index().rename(columns={"index": "variant"})


def doubt_by_type(responses: pd.DataFrame) -> pd.DataFrame:
    """Figure 4: doubt per image, real against generated images, scored with each variant's own key."""
    r = answered(responses)
    r["doubt_"] = (r.doubt == "yes") * 100.0
    r["kind"] = np.where(r.type == "R", "real", "ai_generated")
    per_image = r.groupby(["variant", "kind", "image_id"]).doubt_.mean()
    rows = []
    for (v, kind), x in per_image.groupby(level=[0, 1]):
        rows.append(
            {
                "variant": v,
                "kind": kind,
                "images": len(x),
                "mean": x.mean(),
                "median": x.median(),
                "q1": x.quantile(0.25),
                "q3": x.quantile(0.75),
                "min": x.min(),
                "max": x.max(),
            }
        )
    out = pd.DataFrame(rows)
    out["variant"] = pd.Categorical(out.variant, VARIANTS)
    return out.sort_values(["variant", "kind"], ascending=[True, False])


def doubt_gap(responses: pd.DataFrame) -> pd.DataFrame:
    """Per participant: doubt on generated images minus doubt on real images."""
    r = answered(responses)
    r["doubt_"] = (r.doubt == "yes") * 100.0
    r["kind"] = np.where(r.type == "R", "real", "ai_generated")
    rows = []
    for v in [*VARIANTS, "all"]:
        d = r if v == "all" else r[r.variant == v]
        x = d.groupby(["participant_id", "kind"]).doubt_.mean().unstack().dropna()
        gap = x.ai_generated - x.real
        t = stats.ttest_1samp(gap, 0)
        rows.append({"variant": v, "participants": len(gap), "mean_gap": gap.mean(), "t": t.statistic, "p": t.pvalue})
    return pd.DataFrame(rows)


def department_means(scores: pd.DataFrame) -> pd.DataFrame:
    """Tables 5-9: mean of each measure by study area."""
    out = scores.groupby(["variant", "study_area"])[list(MEASURES)].agg(["count", "mean"])
    out.columns = ["participants", "accuracy", "_", "doubt", "__", "change"]
    out = out.drop(columns=["_", "__"]).reset_index()
    out["variant"] = pd.Categorical(out.variant, VARIANTS)
    return out.sort_values(["variant", "study_area"])


def logistic_regression(responses: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Opinion change against first-answer doubt, disagreement with the classifier and their interaction."""
    r = answered(responses)
    r["change"] = (r.final_choice == "change").astype(int)
    r["doubt_"] = (r.doubt == "yes").astype(int)
    r["disagreement"] = ((r.ai_score_shown > 50) != (r.initial_answer == "ai")).astype(int)
    fit = smf.logit("change ~ doubt_ * disagreement", r).fit(disp=0)
    out = pd.DataFrame(
        {"term": fit.params.index, "coef": fit.params.values, "se": fit.bse.values, "p": fit.pvalues.values}
    )
    out["term"] = out.term.str.replace("doubt_", "doubt")
    out["observations"] = int(fit.nobs)
    out["pseudo_r2"] = fit.prsquared
    return out, fit.prsquared


def sequential(responses: pd.DataFrame) -> pd.DataFrame:
    """Section 3.5 and Figure 6: accuracy of the first answer against trial number."""
    r = answered(responses)
    r["accuracy"] = (r.initial_answer == r.truth).astype(int)
    rows = []
    for v in VARIANTS:
        m = r[r.variant == v].groupby("position").accuracy.mean()
        fit = stats.linregress(m.index, m.values)
        rows.append(
            {"model": "per-variant regression", "variant": v, "term": "trial", "coef": fit.slope, "p": fit.pvalue}
        )
    r["trial_centered"] = r.position - 8
    r["variant_number"] = r.variant.map({v: i + 1 for i, v in enumerate(VARIANTS)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm("accuracy ~ trial_centered * variant_number", r, groups=r.participant_id).fit()
    for term in ["trial_centered", "trial_centered:variant_number"]:
        rows.append(
            {"model": "mixed model", "variant": "all", "term": term, "coef": fit.params[term], "p": fit.pvalues[term]}
        )
    # Four decimals: the mixed model is fitted iteratively and its last digits vary across platforms.
    return pd.DataFrame(rows).round({"coef": 4, "p": 4})


def resnet_summary() -> pd.DataFrame:
    pred = pd.read_csv(DATA / "resnet_predictions.csv")
    rows = []
    for pool, d in pred.groupby("pool", sort=False):
        correct = int((d.prob_real > 0.5).sum() if pool == "real" else (d.prob_ai > 0.5).sum())
        rows.append(
            {
                "pool": pool,
                "images": len(d),
                "correct": correct,
                "accuracy": 100 * correct / len(d),
                "p_binomial": stats.binomtest(correct, len(d)).pvalue,
            }
        )
    return pd.DataFrame(rows)


def sample(participants: pd.DataFrame, stimuli: pd.DataFrame) -> pd.DataFrame:
    """Figure 3 and Table 1: who took part and which images each variant showed."""
    rows = []
    for col in ["variant", "age", "gender", "study_area"]:
        for value, n in participants[col].value_counts().items():
            rows.append({"table": "participants", "group": col, "value": value, "n": n})
    for (v, t), n in stimuli.groupby(["variant", "type"]).size().items():
        rows.append({"table": "stimuli", "group": v, "value": t, "n": n})
    return pd.DataFrame(rows)


# Numbers printed in the paper that the data reproduce.
PAPER = {
    "participants": {"alpha": 256, "beta": 150, "gamma": 142, "delta": 106, "epsilon": 92},
    "study_area": {
        "computer_science": 343,
        "healthcare": 192,
        "education": 88,
        "electrical_engineering": 61,
        "other": 35,
        "economics": 18,
        "law": 9,
    },
    "table4": [
        ("Gender", "Alpha", "Accuracy", "t(254) = 2.08", "p = 0.039", "d = 0.265"),
        ("Gender", "Alpha", "Change of Opinion", "t(254) = 1.99", "p = 0.047", "d = 0.254"),
        ("Gender", "Beta", "Change of Opinion", "t(147) = 2.98", "p = 0.003", "d = 0.496"),
        ("Gender", "Gamma", "Change of Opinion", "t(140) = 2.72", "p = 0.007", "d = 0.457"),
        ("Gender", "Delta", "Change of Opinion", "t(104) = 3.51", "p < .001", "d = 0.683"),
        ("Gender", "Epsilon", "Change of Opinion", "t(90) = 2.70", "p = 0.008", "d = 0.563"),
        ("Age", "Epsilon", "Change of Opinion", "F(3, 88) = 6.65", "p < .001", "ηp² = 0.185"),
    ],
    "table5_alpha": {
        "computer_science": (55.68, 43.52, 7.68),
        "electrical_engineering": (53.33, 50.72, 10.14),
        "education": (48.43, 42.16, 6.08),
        "other": (60.42, 54.17, 5.00),
        "law": (57.78, 55.56, 0.00),
        "healthcare": (50.56, 39.72, 3.61),
        "economics": (48.57, 44.76, 7.62),
    },
    "logit": {"doubt": (0.5063, 0.006), "disagreement": (1.8259, 0.001), "doubt:disagreement": (0.2261, 0.258)},
    "pseudo_r2": 0.098,
    "gamma_slope": (-0.017, 0.048),
    "mixed": {"trial_centered": (0.0036, 0.100), "trial_centered:variant_number": (-0.0016, 0.038)},
    "resnet_accuracy": {"real": 25.0, "midjourney_v6": 73.2, "midjourney_v6_magnific": 70.4},
}


def check(results: dict[str, pd.DataFrame], participants: pd.DataFrame) -> None:
    assert participants.variant.value_counts().to_dict() == PAPER["participants"]
    assert participants.study_area.value_counts().to_dict() == PAPER["study_area"]
    t4 = results["demographic_tests"].set_index(["analysis", "variant", "dependent_var"])
    for a, v, m, stat, p, eff in PAPER["table4"]:
        assert tuple(t4.loc[(a, v, m), ["statistic", "p_value", "effect_size"]]) == (stat, p, eff), (a, v, m)
    dm = results["department_means"]
    dm = dm[dm.variant == "alpha"].set_index("study_area")
    for area, values in PAPER["table5_alpha"].items():
        assert tuple(dm.loc[area, ["accuracy", "doubt", "change"]].round(2)) == values, area
    lr = results["logistic_regression"].set_index("term")
    for term, (coef, p) in PAPER["logit"].items():
        assert round(lr.loc[term, "coef"], 4) == coef, term
        assert lr.loc[term, "p"] < p if p == 0.001 else round(lr.loc[term, "p"], 3) == p, term
    assert round(lr.pseudo_r2.iloc[0], 3) == PAPER["pseudo_r2"]
    seq = results["sequential"].set_index(["variant", "term"])
    assert (round(seq.loc[("gamma", "trial"), "coef"], 3), round(seq.loc[("gamma", "trial"), "p"], 3)) == PAPER[
        "gamma_slope"
    ]
    for term, (coef, p) in PAPER["mixed"].items():
        assert (round(seq.loc[("all", term), "coef"], 4), round(seq.loc[("all", term), "p"], 3)) == (coef, p), term
    rs = results["resnet_summary"].set_index("pool")
    for pool, acc in PAPER["resnet_accuracy"].items():
        assert round(rs.loc[pool, "accuracy"], 1) == acc, pool
    print("All numbers listed in PAPER match.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the numbers printed in the paper")
    args = parser.parse_args()

    participants, stimuli, responses = load()
    paper_scores = per_participant(paper_scoring(responses), participants)
    complete_scores = per_participant(answered(responses), participants)
    logit, _ = logistic_regression(responses)
    results = {
        "sample": sample(participants, stimuli),
        "accuracy_by_variant": accuracy_by_variant(responses, participants),
        "accuracy_by_type": accuracy_by_type(responses),
        "doubt_by_type": doubt_by_type(responses),
        "doubt_gap": doubt_gap(responses),
        "demographic_tests": demographic_tests(paper_scores),
        "demographic_tests_blanks_excluded": demographic_tests(complete_scores),
        "department_means": department_means(paper_scores),
        "logistic_regression": logit,
        "sequential": sequential(responses),
        "resnet_summary": resnet_summary(),
    }
    RESULTS.mkdir(exist_ok=True)
    for name, table in results.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(f"Wrote {len(results)} tables to {RESULTS.relative_to(ROOT)}/")
    if args.check:
        check(results, participants)


if __name__ == "__main__":
    main()
