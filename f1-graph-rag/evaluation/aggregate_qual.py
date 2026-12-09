# evaluation/aggregate_qual.py
"""
Aggregates hand-scored qualitative rubric CSVs (`qual_scores_rater1.csv` and,
when present, `qual_scores_rater2.csv`) across the 40 qualitative items
(4 items per intent x 10 intents x 4 models = 160 ratings per rater).

Run:
    python -m evaluation.aggregate_qual
"""
from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

INTENT_ORDER: List[str] = [
    "driver_performance",
    "constructor_performance",
    "head_to_head",
    "race_circuit_facts",
    "qualifying_grid",
    "pit_stops_strategy",
    "season_history",
    "retirements_reliability",
    "podium_prediction",
    "out_of_scope",
]


def item_to_intent(item_num: int) -> str:
    """Map Item# (1..40) deterministically to one of the 10 intents (4 items each)."""
    idx = (item_num - 1) // 4
    if not (0 <= idx < len(INTENT_ORDER)):
        raise ValueError(f"Item# out of expected range 1..40: {item_num}")
    return INTENT_ORDER[idx]


def _load_rater_csv(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return rows
        fluency_col = next(
            (c for c in reader.fieldnames if "fluency" in c.lower()),
            None,
        )
        causal_col = next(
            (c for c in reader.fieldnames if "causal" in c.lower()),
            None,
        )
        if fluency_col is None or causal_col is None:
            raise ValueError(f"Expected fluency and causal columns in {path}, got {reader.fieldnames}")
        for raw in reader:
            item_num = int(str(raw["Item#"]).strip())
            model = str(raw["Model"]).strip()
            fluency = float(str(raw[fluency_col]).strip())
            causal = str(raw[causal_col]).strip().upper()
            rows.append(
                {
                    "item": item_num,
                    "intent": item_to_intent(item_num),
                    "model": model,
                    "fluency": fluency,
                    "causal": causal,
                }
            )
    return rows


def quadratic_weighted_kappa(y1: List[int], y2: List[int], min_rating: int = 1, max_rating: int = 5) -> float:
    """Compute quadratic-weighted Cohen's kappa over integer ordinal ratings."""
    if not y1 or len(y1) != len(y2):
        return 0.0
    n = len(y1)
    k = max_rating - min_rating + 1
    obs = [[0] * k for _ in range(k)]
    h1 = [0] * k
    h2 = [0] * k
    for a, b in zip(y1, y2):
        ia, ib = a - min_rating, b - min_rating
        obs[ia][ib] += 1
        h1[ia] += 1
        h2[ib] += 1

    num = 0.0
    den = 0.0
    denom_scale = float((k - 1) ** 2)
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / denom_scale
            expected = (h1[i] * h2[j]) / float(n)
            num += w * obs[i][j]
            den += w * expected
    return 1.0 - (num / den) if den > 0 else 1.0


def aggregate_qualitative_scores(
    rater1_path: Path,
    rater2_path: Optional[Path] = None,
) -> Dict[str, object]:
    r1_rows = _load_rater_csv(rater1_path)
    r2_rows: Optional[List[Dict[str, object]]] = None
    if rater2_path is not None and rater2_path.exists():
        r2_rows = _load_rater_csv(rater2_path)

    r1_by_intent: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    r1_by_model: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in r1_rows:
        r1_by_intent[str(row["intent"])].append(row)
        r1_by_model[str(row["model"])].append(row)

    r2_by_intent: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    if r2_rows is not None:
        for row in r2_rows:
            r2_by_intent[str(row["intent"])].append(row)

    per_intent = []
    for i, intent in enumerate(INTENT_ORDER):
        item_start, item_end = i * 4 + 1, i * 4 + 4
        bucket1 = r1_by_intent[intent]
        f1 = [float(r["fluency"]) for r in bucket1]
        c1_y = sum(1 for r in bucket1 if r["causal"] == "Y")
        mean1 = statistics.mean(f1) if f1 else 0.0

        mean2: Optional[float] = None
        if r2_rows is not None:
            f2 = [float(r["fluency"]) for r in r2_by_intent[intent]]
            mean2 = statistics.mean(f2) if f2 else 0.0

        per_intent.append(
            {
                "intent": intent,
                "items": f"{item_start}-{item_end}",
                "n_rows": len(bucket1),
                "r1_mean": mean1,
                "r2_mean": mean2,
                "causal_y": c1_y,
            }
        )

    all_f1 = [float(r["fluency"]) for r in r1_rows]
    overall_r1 = statistics.mean(all_f1) if all_f1 else 0.0
    overall_r2 = (
        statistics.mean([float(r["fluency"]) for r in r2_rows])
        if r2_rows is not None and r2_rows
        else None
    )
    overall_causal_y = sum(1 for r in r1_rows if r["causal"] == "Y")

    per_model = []
    for model in sorted(r1_by_model.keys()):
        bucket = r1_by_model[model]
        vals = [float(r["fluency"]) for r in bucket]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cy = sum(1 for r in bucket if r["causal"] == "Y")
        per_model.append(
            {
                "model": model,
                "n_rows": len(bucket),
                "mean": statistics.mean(vals),
                "min": min(vals),
                "max": max(vals),
                "sd": sd,
                "causal_y": cy,
            }
        )

    inter_rater: Optional[Dict[str, float]] = None
    if r2_rows is not None:
        r1_map: Dict[Tuple[int, str], int] = {
            (int(r["item"]), str(r["model"])): int(round(float(r["fluency"]))) for r in r1_rows
        }
        r2_map: Dict[Tuple[int, str], int] = {
            (int(r["item"]), str(r["model"])): int(round(float(r["fluency"]))) for r in r2_rows
        }
        common = sorted(set(r1_map.keys()) & set(r2_map.keys()))
        y1 = [r1_map[k] for k in common]
        y2 = [r2_map[k] for k in common]
        exact = sum(1 for a, b in zip(y1, y2) if a == b) / len(common) if common else 0.0
        within1 = sum(1 for a, b in zip(y1, y2) if abs(a - b) <= 1) / len(common) if common else 0.0
        qwk = quadratic_weighted_kappa(y1, y2)
        inter_rater = {
            "n_paired": float(len(common)),
            "exact_pct": exact * 100.0,
            "within1_pct": within1 * 100.0,
            "qwk": qwk,
        }

    return {
        "r1_rows": r1_rows,
        "r2_present": r2_rows is not None,
        "per_intent": per_intent,
        "overall": {
            "n_rows": len(r1_rows),
            "r1_mean": overall_r1,
            "r2_mean": overall_r2,
            "causal_y": overall_causal_y,
        },
        "per_model": per_model,
        "inter_rater": inter_rater,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate qualitative rubric scores (40 items x 4 models).")
    default_dir = Path(__file__).resolve().parent / "results"
    parser.add_argument("--rater1", type=Path, default=default_dir / "qual_scores_rater1.csv")
    parser.add_argument("--rater2", type=Path, default=default_dir / "qual_scores_rater2.csv")
    args = parser.parse_args(argv)

    summary = aggregate_qualitative_scores(args.rater1, args.rater2)

    print(f"Loaded Rater 1: {args.rater1} ({summary['overall']['n_rows']} rows)")
    if summary["r2_present"]:
        print(f"Loaded Rater 2: {args.rater2}")
    else:
        print(f"Rater 2 file not found ({args.rater2}); reporting single-rater scores with '---' for Rater 2.")

    print("\n=== 1. Per-Intent Summary (Table 6 — across all 4 models; 16 ratings/intent) ===")
    print(f"{'Intent':<26} {'Items':<7} {'R1 Mean':>8} {'R2 Mean':>8} {'Causal Y':>10}")
    print("-" * 65)
    for rec in summary["per_intent"]:
        r2_str = f"{rec['r2_mean']:.2f}" if rec["r2_mean"] is not None else "---"
        causal_str = f"{rec['causal_y']}/{rec['n_rows']}"
        print(f"{rec['intent']:<26} {rec['items']:<7} {rec['r1_mean']:>8.2f} {r2_str:>8} {causal_str:>10}")
    ov = summary["overall"]
    ov_r2 = f"{ov['r2_mean']:.2f}" if ov["r2_mean"] is not None else "---"
    ov_causal = f"{ov['causal_y']}/{ov['n_rows']}"
    print("-" * 65)
    print(f"{'OVERALL (40 items)':<26} {'1-40':<7} {ov['r1_mean']:>8.2f} {ov_r2:>8} {ov_causal:>10}")

    print("\n=== 2. Per-Model Summary (40 items per model, Rater 1) ===")
    print(f"{'Model':<24} {'Mean':>6} {'Min':>5} {'Max':>5} {'SD':>6} {'Causal Y':>10}")
    print("-" * 62)
    for rec in sorted(summary["per_model"], key=lambda x: x["mean"], reverse=True):
        c_str = f"{rec['causal_y']}/{rec['n_rows']}"
        print(
            f"{rec['model']:<24} {rec['mean']:>6.2f} {rec['min']:>5.0f} "
            f"{rec['max']:>5.0f} {rec['sd']:>6.2f} {c_str:>10}"
        )

    if summary["inter_rater"] is not None:
        ir = summary["inter_rater"]
        print("\n=== 3. Inter-Rater Agreement (Rater 1 vs Rater 2) ===")
        print(f"Paired ratings          : {int(ir['n_paired'])}")
        print(f"Exact agreement         : {ir['exact_pct']:.2f}%")
        print(f"Within-1 agreement      : {ir['within1_pct']:.2f}%")
        print(f"Quadratic-weighted kappa: {ir['qwk']:.4f}")
    else:
        print("\n=== 3. Inter-Rater Agreement ===")
        print("Skipped (qual_scores_rater2.csv not present).")


if __name__ == "__main__":
    main()
