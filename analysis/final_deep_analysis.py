#!/usr/bin/env python3
"""Final de-identified quantitative analysis for both study parts.

All inferential extensions in this file are explicitly secondary or
exploratory. The locked Part I signed G2-versus-MONO endpoint remains primary;
Part II remains a single-arm feasibility study.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
P1 = HERE / "part1"
P2 = HERE / "part2"
DEMOS = HERE / "prolific_demographics/cleaned"
CONDITIONS = ["G2", "MONO", "FACTUAL"]
P1_METRICS = [
    "enjoyment",
    "anticipation",
    "followable_story",
    "carryforward",
    "scene_influence",
    "minor_significance",
    "repetitiveness",
    "natural_scene_connection",
    "beyond_visible_content",
]
P2_ITEMS = [f"q{index}" for index in range(1, 9)]
P2_LABELS = {
    "q1": "Enjoyment",
    "q2": "More interesting surroundings",
    "q3": "Noticed overlooked details",
    "q4": "Story coherence",
    "q5": "Scene connection",
    "q6": "Camera influence",
    "q7": "Pace comfort",
    "q8": "Would try elsewhere",
}


def holm(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [1.0] * len(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, values[index] * (total - rank)))
        output[index] = running
    return output


def rank_biserial(u: float, n_a: int, n_b: int) -> float:
    return 2.0 * float(u) / (n_a * n_b) - 1.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o600)


def distributions(
    frame: pd.DataFrame,
    group_fields: list[str],
    rating_field: str,
    denominator_fields: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    denominators = frame.groupby(denominator_fields).size().to_dict()
    counts = frame.groupby([*group_fields, rating_field]).size()
    for key, count in counts.items():
        values = key if isinstance(key, tuple) else (key,)
        group_values = values[:-1]
        rating = int(values[-1])
        denominator_key = tuple(group_values[group_fields.index(field)] for field in denominator_fields)
        if len(denominator_key) == 1:
            denominator_key = denominator_key[0]
        n = int(denominators[denominator_key])
        rows.append(
            {
                **dict(zip(group_fields, group_values)),
                "rating": rating,
                "count": int(count),
                "denominator": n,
                "share": float(count) / n,
            }
        )
    return rows


def part1_analysis() -> dict[str, Any]:
    participants = pd.read_csv(P1 / "participants.csv")
    ratings = pd.read_csv(P1 / "ratings_long.csv")
    demographics = pd.read_csv(DEMOS / "demographics_part1_clean.csv")
    demographics = demographics.rename(columns={"age": "prolific_age"})
    merged = participants.merge(
        demographics[["participant_code", "prolific_age", "sex", "country_of_residence"]],
        left_on="participant",
        right_on="participant_code",
        validate="one_to_one",
    )
    if len(merged) != 48:
        raise RuntimeError("Part I demographic join failed")

    distribution_rows = distributions(
        ratings,
        ["condition", "metric", "metric_label"],
        "rating",
        ["condition", "metric", "metric_label"],
    )
    # Insert missing rating levels so every plotted scale is 1--7.
    present = {(r["condition"], r["metric"], r["rating"]) for r in distribution_rows}
    metric_labels = ratings.drop_duplicates("metric").set_index("metric")["metric_label"].to_dict()
    for condition in CONDITIONS:
        for metric in P1_METRICS:
            for rating in range(1, 8):
                if (condition, metric, rating) not in present:
                    distribution_rows.append(
                        {
                            "condition": condition,
                            "metric": metric,
                            "metric_label": metric_labels[metric],
                            "rating": rating,
                            "count": 0,
                            "denominator": 48,
                            "share": 0.0,
                        }
                    )
    distribution_rows.sort(key=lambda r: (P1_METRICS.index(r["metric"]), CONDITIONS.index(r["condition"]), r["rating"]))
    write_csv(P1 / "rating_distributions.csv", distribution_rows)

    # General presentation-position effects, condition-balanced by construction.
    position_results: list[dict[str, Any]] = []
    for metric in P1_METRICS:
        wide = ratings[ratings.metric == metric].pivot(
            index="participant", columns="position", values="rating"
        )
        statistic, p_value = stats.friedmanchisquare(wide[1], wide[2], wide[3])
        position_results.append(
            {
                "metric": metric,
                "position1_mean": wide[1].mean(),
                "position2_mean": wide[2].mean(),
                "position3_mean": wide[3].mean(),
                "friedman_chi2": statistic,
                "p_raw": p_value,
                "kendalls_w": statistic / (len(wide) * 2),
            }
        )
    adjusted = holm([row["p_raw"] for row in position_results])
    for row, value in zip(position_results, adjusted):
        row["p_holm_9"] = value
    write_csv(P1 / "position_effects.csv", position_results)

    # Does the G2-MONO contrast change depending on which architecture came later?
    pivot = ratings.pivot_table(
        index=["participant", "metric"], columns="condition", values="rating"
    ).reset_index()
    contrast = pivot.merge(
        participants[["participant", "g2_position", "mono_position", "order"]],
        on="participant",
        validate="many_to_one",
    )
    contrast["g2_after_mono"] = contrast.g2_position > contrast.mono_position
    contrast["g2_minus_mono"] = contrast.G2 - contrast.MONO
    carryover_rows: list[dict[str, Any]] = []
    for metric in P1_METRICS:
        subset = contrast[contrast.metric == metric]
        after = subset[subset.g2_after_mono].g2_minus_mono.to_numpy()
        before = subset[~subset.g2_after_mono].g2_minus_mono.to_numpy()
        test = stats.mannwhitneyu(after, before, alternative="two-sided", method="asymptotic")
        carryover_rows.append(
            {
                "metric": metric,
                "after_n": len(after),
                "before_n": len(before),
                "after_mean_g2_minus_mono": np.mean(after),
                "before_mean_g2_minus_mono": np.mean(before),
                "difference_in_means": np.mean(after) - np.mean(before),
                "mann_whitney_u": test.statistic,
                "rank_biserial_after_vs_before": rank_biserial(test.statistic, len(after), len(before)),
                "p_raw": test.pvalue,
            }
        )
    adjusted = holm([row["p_raw"] for row in carryover_rows])
    for row, value in zip(carryover_rows, adjusted):
        row["p_holm_9"] = value
    write_csv(P1 / "architecture_contrast_by_order.csv", carryover_rows)

    after = participants[participants.g2_position > participants.mono_position].compare_signed_g2
    before = participants[participants.g2_position < participants.mono_position].compare_signed_g2
    primary_test = stats.mannwhitneyu(after, before, alternative="two-sided", method="asymptotic")
    order_groups = [group.compare_signed_g2.to_numpy() for _, group in participants.groupby("order")]
    order_test = stats.kruskal(*order_groups)
    best_counts = participants.best_position.value_counts().sort_index()
    worst_counts = participants.worst_position.value_counts().sort_index()
    best_position_test = stats.chisquare([best_counts.get(i, 0) for i in (1, 2, 3)])
    worst_position_test = stats.chisquare([worst_counts.get(i, 0) for i in (1, 2, 3)])

    # Four low-dimensional, exploratory moderator checks for the primary endpoint.
    demographic_rows: list[dict[str, Any]] = []
    for variable, values in (
        ("prolific_age", merged.prolific_age),
        ("ai_familiarity", merged.ai_familiarity),
    ):
        result = stats.spearmanr(values, merged.compare_signed_g2)
        demographic_rows.append(
            {
                "variable": variable,
                "contrast": "association_with_signed_g2_minus_mono_preference",
                "n": len(merged),
                "effect_type": "spearman_rho",
                "effect": result.statistic,
                "p_raw": result.pvalue,
            }
        )
    for variable, mask, label in (
        ("sex", merged.sex == "Female", "female_vs_male"),
        ("country_of_residence", merged.country_of_residence == "United Kingdom", "uk_vs_non_uk"),
    ):
        if variable == "sex":
            usable = merged[merged.sex.isin(["Female", "Male"])]
            group_a = usable[usable.sex == "Female"].compare_signed_g2
            group_b = usable[usable.sex == "Male"].compare_signed_g2
        else:
            group_a = merged[mask].compare_signed_g2
            group_b = merged[~mask].compare_signed_g2
        test = stats.mannwhitneyu(group_a, group_b, alternative="two-sided", method="asymptotic")
        demographic_rows.append(
            {
                "variable": variable,
                "contrast": label,
                "n": len(group_a) + len(group_b),
                "effect_type": "rank_biserial",
                "effect": rank_biserial(test.statistic, len(group_a), len(group_b)),
                "p_raw": test.pvalue,
            }
        )
    adjusted = holm([row["p_raw"] for row in demographic_rows])
    for row, value in zip(demographic_rows, adjusted):
        row["p_holm_4"] = value
    write_csv(P1 / "demographic_exploration.csv", demographic_rows)

    return {
        "primary_order": {
            "g2_after_n": len(after),
            "g2_before_n": len(before),
            "g2_after_mean": float(after.mean()),
            "g2_before_mean": float(before.mean()),
            "difference": float(after.mean() - before.mean()),
            "mann_whitney_u": float(primary_test.statistic),
            "rank_biserial": rank_biserial(primary_test.statistic, len(after), len(before)),
            "p": float(primary_test.pvalue),
        },
        "six_order_omnibus": {"h": float(order_test.statistic), "p": float(order_test.pvalue)},
        "position_choice": {
            "best_counts": {str(i): int(best_counts.get(i, 0)) for i in (1, 2, 3)},
            "best_chi2": float(best_position_test.statistic),
            "best_p": float(best_position_test.pvalue),
            "worst_counts": {str(i): int(worst_counts.get(i, 0)) for i in (1, 2, 3)},
            "worst_chi2": float(worst_position_test.statistic),
            "worst_p": float(worst_position_test.pvalue),
        },
    }


def part2_analysis() -> dict[str, Any]:
    participants = pd.read_csv(P2 / "participants.csv")
    ratings = pd.read_csv(P2 / "ratings_long.csv")
    demographics = pd.read_csv(DEMOS / "demographics_part2_clean.csv")
    merged = participants.merge(demographics, on=["participant_code", "cohort"], validate="one_to_one")
    if len(merged) != 20:
        raise RuntimeError("Part II demographic join failed")

    distribution_rows = distributions(ratings, ["item", "wording"], "rating", ["item", "wording"])
    present = {(r["item"], r["rating"]) for r in distribution_rows}
    wording = ratings.drop_duplicates("item").set_index("item")["wording"].to_dict()
    for item in P2_ITEMS:
        for rating in range(1, 8):
            if (item, rating) not in present:
                distribution_rows.append(
                    {"item": item, "wording": wording[item], "rating": rating, "count": 0, "denominator": 20, "share": 0.0}
                )
    distribution_rows.sort(key=lambda r: (P2_ITEMS.index(r["item"]), r["rating"]))
    write_csv(P2 / "rating_distributions.csv", distribution_rows)

    focal = ["q1", "q4", "q5", "q8"]
    demographic_rows: list[dict[str, Any]] = []
    for item in focal:
        age_test = stats.spearmanr(merged.age, merged[item])
        demographic_rows.append(
            {
                "variable": "age",
                "outcome": item,
                "n": len(merged),
                "effect_type": "spearman_rho",
                "effect": age_test.statistic,
                "p_raw": age_test.pvalue,
            }
        )
        female = merged[merged.sex == "Female"][item]
        male = merged[merged.sex == "Male"][item]
        sex_test = stats.mannwhitneyu(female, male, alternative="two-sided", method="asymptotic")
        demographic_rows.append(
            {
                "variable": "sex_female_vs_male",
                "outcome": item,
                "n": len(female) + len(male),
                "effect_type": "rank_biserial",
                "effect": rank_biserial(sex_test.statistic, len(female), len(male)),
                "p_raw": sex_test.pvalue,
            }
        )
    adjusted = holm([row["p_raw"] for row in demographic_rows])
    for row, value in zip(demographic_rows, adjusted):
        row["p_holm_8"] = value
    write_csv(P2 / "demographic_exploration.csv", demographic_rows)

    correlation_items = ["q1", "q4", "q5", "q6", "q8"]
    correlation_rows: list[dict[str, Any]] = []
    for index, item_a in enumerate(correlation_items):
        for item_b in correlation_items[index + 1 :]:
            result = stats.spearmanr(merged[item_a], merged[item_b])
            correlation_rows.append(
                {"item_a": item_a, "item_b": item_b, "n": 20, "spearman_rho": result.statistic, "p_raw": result.pvalue}
            )
    adjusted = holm([row["p_raw"] for row in correlation_rows])
    for row, value in zip(correlation_rows, adjusted):
        row["p_holm_10"] = value
    write_csv(P2 / "rating_correlations.csv", correlation_rows)

    cohort_rows: list[dict[str, Any]] = []
    for item in focal:
        groups = [group[item].to_numpy() for _, group in merged.groupby("cohort")]
        result = stats.kruskal(*groups)
        cohort_rows.append(
            {
                "outcome": item,
                "kruskal_h": result.statistic,
                "p_raw": result.pvalue,
                "initial_6_mean": merged[merged.cohort == "initial_6"][item].mean(),
                "continuation_6_mean": merged[merged.cohort == "continuation_6"][item].mean(),
                "final_8_mean": merged[merged.cohort == "final_8"][item].mean(),
            }
        )
    adjusted = holm([row["p_raw"] for row in cohort_rows])
    for row, value in zip(cohort_rows, adjusted):
        row["p_holm_4"] = value
    write_csv(P2 / "cohort_sensitivity_extended.csv", cohort_rows)

    pace_rows: list[dict[str, Any]] = []
    for item in ["q1", "q4", "q5", "q7", "q8"]:
        groups = [group[item].to_numpy() for _, group in merged.groupby("saved_pace")]
        result = stats.kruskal(*groups)
        pace_rows.append(
            {
                "outcome": item,
                "kruskal_h": result.statistic,
                "p_raw": result.pvalue,
                "faster_mean": merged[merged.saved_pace == "Faster"][item].mean(),
                "balanced_mean": merged[merged.saved_pace == "Balanced"][item].mean(),
                "slower_mean": merged[merged.saved_pace == "Slower"][item].mean(),
            }
        )
    adjusted = holm([row["p_raw"] for row in pace_rows])
    for row, value in zip(pace_rows, adjusted):
        row["p_holm_5"] = value
    write_csv(P2 / "pace_associations_extended.csv", pace_rows)

    return {
        "distribution_ceiling": {
            item: {
                "rating_7_n": int((merged[item] == 7).sum()),
                "rating_6_or_7_n": int((merged[item] >= 6).sum()),
                "rating_1_to_3_n": int((merged[item] <= 3).sum()),
            }
            for item in P2_ITEMS
        }
    }


def build_figures() -> None:
    FIGURES.mkdir(mode=0o700, exist_ok=True)
    colors = ["#b91c1c", "#e76f51", "#e9c46a", "#e5e7eb", "#90be6d", "#43aa8b", "#277da1"]

    p1 = pd.read_csv(P1 / "rating_distributions.csv")
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True)
    for axis, metric in zip(axes.flat, P1_METRICS):
        subset = p1[p1.metric == metric]
        left = np.zeros(3)
        for rating, color in zip(range(1, 8), colors):
            values = np.array([
                subset[(subset.condition == condition) & (subset.rating == rating)].share.iloc[0]
                for condition in CONDITIONS
            ])
            axis.barh(CONDITIONS, values, left=left, color=color, edgecolor="white", height=0.7)
            left += values
        axis.set_title(subset.metric_label.iloc[0], fontsize=9)
        axis.set_xlim(0, 1)
        axis.grid(axis="x", alpha=0.2)
    fig.supxlabel("Share of participants (rating 1 to 7: red to blue)")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"part1_rating_distributions.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    participants = pd.read_csv(P1 / "participants.csv")
    participants["architecture_order"] = np.where(
        participants.g2_position > participants.mono_position,
        "G2 shown after MONO",
        "G2 shown before MONO",
    )
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    groups = [
        participants[participants.architecture_order == label].compare_signed_g2.to_numpy()
        for label in ("G2 shown before MONO", "G2 shown after MONO")
    ]
    axis.boxplot(groups, tick_labels=["G2 before MONO", "G2 after MONO"], widths=0.5)
    for index, values in enumerate(groups, start=1):
        jitter = np.linspace(-0.12, 0.12, len(values))
        axis.scatter(np.full(len(values), index) + jitter, values, alpha=0.65, s=24, color="#264653")
    axis.axhline(0, color="#777", linewidth=1)
    axis.set_ylabel("Signed preference (−3 MONO to +3 G2)")
    axis.set_title("The direct architecture preference shifted with presentation order")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"part1_primary_by_architecture_order.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    p2 = pd.read_csv(P2 / "rating_distributions.csv")
    fig, axis = plt.subplots(figsize=(10, 6))
    left = np.zeros(8)
    for rating, color in zip(range(1, 8), colors):
        values = np.array([
            p2[(p2.item == item) & (p2.rating == rating)].share.iloc[0] for item in P2_ITEMS
        ])
        axis.barh([P2_LABELS[item] for item in P2_ITEMS], values, left=left, color=color, edgecolor="white")
        left += values
    axis.set_xlim(0, 1)
    axis.invert_yaxis()
    axis.set_xlabel("Share of participants (rating 1 to 7: red to blue)")
    axis.set_title("Part II ratings were positive but coherence and overlooked-detail effects were broader")
    axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"part2_rating_distributions.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    participant_rows = pd.read_csv(P2 / "participants.csv")
    matrix = participant_rows[P2_ITEMS].to_numpy()
    fig, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix, cmap="RdYlBu", vmin=1, vmax=7, aspect="auto")
    axis.set_xticks(range(8), [P2_LABELS[item] for item in P2_ITEMS], rotation=35, ha="right")
    axis.set_yticks(range(20), participant_rows.participant_code)
    axis.set_title("Part II participant-level rating profiles")
    fig.colorbar(image, ax=axis, label="Rating (1–7)")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"part2_participant_profiles.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    part1 = part1_analysis()
    part2 = part2_analysis()
    build_figures()
    output = HERE / "final_deep_analysis_summary.json"
    output.write_text(json.dumps({"part1": part1, "part2": part2}, indent=2) + "\n", encoding="utf-8")
    output.chmod(0o600)
    print("final quantitative extensions complete")


if __name__ == "__main__":
    main()
