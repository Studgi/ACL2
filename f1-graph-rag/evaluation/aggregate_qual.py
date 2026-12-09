# evaluation/aggregate_qual.py
"""
Aggregates hand-scored qualitative rubric CSVs (`qual_scores_rater1.csv` and,
when present, `qual_scores_rater2.csv`) across the 40 qualitative items
(4 items per intent x 10 intents x 4 models = 160 ratings per rater).

Enforces strict 1..5 integer fluency values (never '.0' floats), writes
normalized CSVs plus `qual_scores_merged.csv` when both raters exist, and
prints half-up rounded integers alongside 2-decimal means (`int (mean)`).

Run:
    python -m evaluation.aggregate_qual
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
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


def round_half_up_int(val: float) -> int:
    """Round a fluency average half-up to a strict 1..5 integer."""
    rounded = int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return max(1, min(5, rounded))


def format_int_and_mean(val: Optional[float]) -> str:
    if val is None:
        return "---"
    return f"{round_half_up_int(val)} ({val:.2f})"


def _parse_strict_fluency_int(raw_val: object) -> int:
    val = float(str(raw_val).strip())
    ival = round_half_up_int(val)
    if not (1 <= ival <= 5):
        raise ValueError(f"Fluency rating must be in 1..5, got {raw_val!r}")
    return ival


def _load_rater_csv(path: Path) -> Tuple[List[Dict[str, object]], str, str]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {path}")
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
            fluency = _parse_strict_fluency_int(raw[fluency_col])
            causal = str(raw[causal_col]).strip().upper()
            if causal not in {"Y", "N"}:
                raise ValueError(f"Causal flag must be Y or N, got {causal!r} in {path}")
            rows.append(
                {
                    "item": item_num,
                    "intent": item_to_intent(item_num),
                    "model": model,
                    "fluency": fluency,
                    "causal": causal,
                }
            )
    return rows, fluency_col, causal_col


def _write_strict_rater_csv(
    path: Path,
    rows: List[Dict[str, object]],
    fluency_col: str,
    causal_col: str,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Item#", "Model", fluency_col, causal_col])
        for r in rows:
            writer.writerow([int(r["item"]), str(r["model"]), int(r["fluency"]), str(r["causal"])])


def write_merged_csv(
    merged_path: Path,
    r1_rows: List[Dict[str, object]],
    r2_rows: List[Dict[str, object]],
) -> None:
    r2_map: Dict[Tuple[int, str], Dict[str, object]] = {
        (int(r["item"]), str(r["model"])): r for r in r2_rows
    }
    with merged_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Item#",
                "Intent",
                "Model",
                "Rater1_Fluency(1-5)",
                "Rater2_Fluency(1-5)",
                "Causal_Language_Flag(Y/N)",
            ]
        )
        for r1 in r1_rows:
            key = (int(r1["item"]), str(r1["model"]))
            r2 = r2_map[key]
            causal = "Y" if (r1["causal"] == "Y" or r2["causal"] == "Y") else "N"
            writer.writerow(
                [
                    int(r1["item"]),
                    str(r1["intent"]),
                    str(r1["model"]),
                    int(r1["fluency"]),
                    int(r2["fluency"]),
                    causal,
                ]
            )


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
    *,
    normalize_csvs: bool = True,
    merged_path: Optional[Path] = None,
) -> Dict[str, object]:
    r1_rows, r1_fcol, r1_ccol = _load_rater_csv(rater1_path)
    if normalize_csvs:
        _write_strict_rater_csv(rater1_path, r1_rows, r1_fcol, r1_ccol)

    r2_rows: Optional[List[Dict[str, object]]] = None
    if rater2_path is not None and rater2_path.exists():
        r2_rows, r2_fcol, r2_ccol = _load_rater_csv(rater2_path)
        if normalize_csvs:
            _write_strict_rater_csv(rater2_path, r2_rows, r2_fcol, r2_ccol)
        if merged_path is not None:
            write_merged_csv(merged_path, r1_rows, r2_rows)

    r1_by_intent: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    r1_by_model: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in r1_rows:
        r1_by_intent[str(row["intent"])].append(row)
        r1_by_model[str(row["model"])].append(row)

    r2_by_intent: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    r2_by_model: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    if r2_rows is not None:
        for row in r2_rows:
            r2_by_intent[str(row["intent"])].append(row)
            r2_by_model[str(row["model"])].append(row)

    per_intent = []
    for i, intent in enumerate(INTENT_ORDER):
        item_start, item_end = i * 4 + 1, i * 4 + 4
        bucket1 = r1_by_intent[intent]
        f1 = [int(r["fluency"]) for r in bucket1]
        c1_y = sum(1 for r in bucket1 if r["causal"] == "Y")
        mean1 = statistics.mean(f1) if f1 else 0.0

        mean2: Optional[float] = None
        if r2_rows is not None:
            f2 = [int(r["fluency"]) for r in r2_by_intent[intent]]
            mean2 = statistics.mean(f2) if f2 else 0.0

        per_intent.append(
            {
                "intent": intent,
                "items": f"{item_start}-{item_end}",
                "n_rows": len(bucket1),
                "r1_int": round_half_up_int(mean1),
                "r1_mean": mean1,
                "r2_int": round_half_up_int(mean2) if mean2 is not None else None,
                "r2_mean": mean2,
                "causal_y": c1_y,
            }
        )

    all_f1 = [int(r["fluency"]) for r in r1_rows]
    overall_r1 = statistics.mean(all_f1) if all_f1 else 0.0
    overall_r2 = (
        statistics.mean([int(r["fluency"]) for r in r2_rows])
        if r2_rows is not None and r2_rows
        else None
    )
    overall_causal_y = sum(1 for r in r1_rows if r["causal"] == "Y")

    per_model = []
    for model in sorted(r1_by_model.keys()):
        b1 = r1_by_model[model]
        v1 = [int(r["fluency"]) for r in b1]
        sd1 = statistics.stdev(v1) if len(v1) > 1 else 0.0
        cy = sum(1 for r in b1 if r["causal"] == "Y")
        m2_mean = statistics.mean([int(r["fluency"]) for r in r2_by_model[model]]) if r2_rows is not None else None
        per_model.append(
            {
                "model": model,
                "n_rows": len(b1),
                "mean": statistics.mean(v1),
                "r2_mean": m2_mean,
                "min": min(v1),
                "max": max(v1),
                "sd": sd1,
                "causal_y": cy,
            }
        )

    inter_rater: Optional[Dict[str, float]] = None
    if r2_rows is not None:
        r1_map: Dict[Tuple[int, str], int] = {
            (int(r["item"]), str(r["model"])): int(r["fluency"]) for r in r1_rows
        }
        r2_map: Dict[Tuple[int, str], int] = {
            (int(r["item"]), str(r["model"])): int(r["fluency"]) for r in r2_rows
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
            "r1_int": round_half_up_int(overall_r1),
            "r1_mean": overall_r1,
            "r2_int": round_half_up_int(overall_r2) if overall_r2 is not None else None,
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
    parser.add_argument("--merged", type=Path, default=default_dir / "qual_scores_merged.csv")
    args = parser.parse_args(argv)

    summary = aggregate_qualitative_scores(
        args.rater1,
        args.rater2,
        normalize_csvs=True,
        merged_path=args.merged,
    )

    print(f"Loaded & normalized Rater 1: {args.rater1} ({summary['overall']['n_rows']} rows, strict 1..5 ints)")
    if summary["r2_present"]:
        print(f"Loaded & normalized Rater 2: {args.rater2} (strict 1..5 ints)")
        print(f"Wrote merged CSV           : {args.merged} (strict 1..5 ints)")
    else:
        print(f"Rater 2 file not found ({args.rater2}); reporting single-rater scores with '---' for Rater 2.")

    print("\n=== 1. Per-Intent Summary (Table 6 — across all 4 models; 16 ratings/intent) ===")
    print(f"{'Intent':<26} {'Items':<7} {'R1 int (mean)':>14} {'R2 int (mean)':>14} {'Causal Y':>10}")
    print("-" * 77)
    for rec in summary["per_intent"]:
        r1_str = format_int_and_mean(rec["r1_mean"])
        r2_str = format_int_and_mean(rec["r2_mean"])
        causal_str = f"{rec['causal_y']}/{rec['n_rows']}"
        print(f"{rec['intent']:<26} {rec['items']:<7} {r1_str:>14} {r2_str:>14} {causal_str:>10}")
    ov = summary["overall"]
    ov_r1 = format_int_and_mean(ov["r1_mean"])
    ov_r2 = format_int_and_mean(ov["r2_mean"])
    ov_causal = f"{ov['causal_y']}/{ov['n_rows']}"
    print("-" * 77)
    print(f"{'OVERALL (40 items)':<26} {'1-40':<7} {ov_r1:>14} {ov_r2:>14} {ov_causal:>10}")

    print("\n=== 2. Per-Model Summary (40 items per model) ===")
    print(f"{'Model':<24} {'R1 Mean':>8} {'R2 Mean':>8} {'Min':>5} {'Max':>5} {'R1 SD':>6} {'Causal Y':>10}")
    print("-" * 72)
    for rec in sorted(summary["per_model"], key=lambda x: x["mean"], reverse=True):
        c_str = f"{rec['causal_y']}/{rec['n_rows']}"
        r2_m = f"{rec['r2_mean']:.2f}" if rec["r2_mean"] is not None else "---"
        print(
            f"{rec['model']:<24} {rec['mean']:>8.2f} {r2_m:>8} {rec['min']:>5d} "
            f"{rec['max']:>5d} {rec['sd']:>6.2f} {c_str:>10}"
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
