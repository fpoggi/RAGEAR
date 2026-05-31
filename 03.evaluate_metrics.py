#!/usr/bin/env python3
"""Step 03 - Metric-based evaluation of course recommendations.

Usage:
    python 03.evaluate_metrics.py
    python 03.evaluate_metrics.py -r ranking.json -e evaluations.json -q queries.csv -k 5 10 20 -o results.json
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_RANKING = ROOT / "data/01.output_recommendation_rankings/ranking_rager_350.json"
DEFAULT_EVALUATIONS = ROOT / "data/02.output_llm_evaluations"
DEFAULT_QUERYLIST = ROOT / "data/03.input_queries.csv"
DEFAULT_OUTPUT = ROOT / "data/03.output_ranking_metrics/ranking_rager_350_metrics.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 03: metric-based evaluation of course recommendations"
    )
    parser.add_argument(
        "-r", "-rec", dest="ranking", default=DEFAULT_RANKING,
        help=f"JSON file with recommendation results (step 01 output). Default: {DEFAULT_RANKING}",
    )
    parser.add_argument(
        "-e", "-eval", dest="evaluations", default=DEFAULT_EVALUATIONS,
        help=(
            "JSON file or directory with LLM evaluations (step 02 output). "
            f"Default: {DEFAULT_EVALUATIONS}"
        ),
    )
    parser.add_argument(
        "-q", "-querylist", dest="querylist", default=DEFAULT_QUERYLIST,
        help=(
            "CSV file with list of queries to evaluate (must have 'ID' column). "
            f"Default: {DEFAULT_QUERYLIST}"
        ),
    )
    parser.add_argument(
        "-k", "--topk", nargs="+", type=int, default=[5, 10, 20], metavar="K",
        help="Top-K cutoff values for metrics (default: 5 10 20)",
    )
    parser.add_argument(
        "-t", "--threshold", type=int, default=3,
        help="Minimum user_score to count a course as relevant for binary metrics (default: 3)",
    )
    parser.add_argument(
        "-o", "--output", metavar="FILE", default=DEFAULT_OUTPUT,
        help=f"Output JSON file. Default: {DEFAULT_OUTPUT}",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def _dcg(scores):
    return sum(s / math.log2(i + 2) for i, s in enumerate(scores))


def ndcg_at_k(ranked_scores, ideal_scores, k):
    actual = _dcg(ranked_scores[:k])
    ideal = _dcg(sorted(ideal_scores, reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def precision_at_k(ranked_rel, k):
    return sum(ranked_rel[:k]) / k


def recall_at_k(ranked_rel, total_relevant, k):
    if total_relevant == 0:
        return 0.0
    return sum(ranked_rel[:k]) / total_relevant


def ap_at_k(ranked_rel, total_relevant, k):
    if total_relevant == 0:
        return 0.0
    hits, cumulative = 0, 0.0
    for i, r in enumerate(ranked_rel[:k]):
        if r:
            hits += 1
            cumulative += hits / (i + 1)
    return cumulative / total_relevant


def mrr(ranked_rel):
    for i, r in enumerate(ranked_rel):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def compute_metrics(ranked_courses, eval_entry, k_values, threshold):
    score_lookup = {e["course_id"]: e["user_score"] for e in eval_entry["evaluations"]}

    ranked_scores = [score_lookup.get(c["course_id"], 0) for c in ranked_courses]
    ranked_rel = [1 if s >= threshold else 0 for s in ranked_scores]
    ideal_scores = list(score_lookup.values())
    total_relevant = sum(1 for s in ideal_scores if s >= threshold)

    metrics = {"mrr": round(mrr(ranked_rel), 6)}
    for k in k_values:
        metrics[f"ndcg@{k}"] = round(ndcg_at_k(ranked_scores, ideal_scores, k), 6)
        metrics[f"precision@{k}"] = round(precision_at_k(ranked_rel, k), 6)
        metrics[f"recall@{k}"] = round(recall_at_k(ranked_rel, total_relevant, k), 6)
        metrics[f"map@{k}"] = round(ap_at_k(ranked_rel, total_relevant, k), 6)
    return metrics


def mean_metrics(metrics_list):
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    return {k: round(sum(m[k] for m in metrics_list) / len(metrics_list), 6) for k in keys}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_pair_evaluations(evaluations_dir):
    pair_files = sorted(
        path for path in evaluations_dir.glob("*.json") if path.name != "evaluations.json"
    )
    if not pair_files:
        raise FileNotFoundError(f"No per-pair evaluation JSON files found in {evaluations_dir}")

    by_query = {}
    evaluations_by_query = defaultdict(list)
    for pair_file in pair_files:
        result = load_json(pair_file)
        query_id = str(result["query_id"])
        by_query.setdefault(
            query_id,
            {
                "query_id": query_id,
                "question": result.get("question", ""),
            },
        )
        evaluations_by_query[query_id].append(
            {
                "course_id": result["course_id"],
                "user_score": int(result["user_score"]),
                "agent": result.get("agent", ""),
                "motivation": result.get("motivation", ""),
            }
        )

    def sort_key(query_id):
        return (0, int(query_id)) if query_id.isdigit() else (1, query_id)

    aggregated = []
    for query_id in sorted(by_query, key=sort_key):
        entry = by_query[query_id]
        entry["evaluations"] = sorted(
            evaluations_by_query[query_id],
            key=lambda evaluation: evaluation["course_id"],
        )
        aggregated.append(entry)
    return aggregated


def load_evaluations(path):
    if path.is_dir():
        aggregate_file = path / "evaluations.json"
        if aggregate_file.is_file():
            return load_json(aggregate_file)
        return aggregate_pair_evaluations(path)
    return load_json(path)


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(aggregate, num_evaluated, num_skipped):
    print(f"\nQueries evaluated: {num_evaluated}  |  skipped: {num_skipped}\n", file=sys.stderr)
    methods = list(aggregate.keys())
    if not methods:
        return
    metric_keys = list(aggregate[methods[0]].keys())
    col = 20
    header = f"{'Metric':<{col}}" + "".join(f"{m:>{col}}" for m in methods)
    print(header, file=sys.stderr)
    print("-" * len(header), file=sys.stderr)
    for mk in metric_keys:
        row = f"{mk:<{col}}" + "".join(f"{aggregate[m][mk]:>{col}.4f}" for m in methods)
        print(row, file=sys.stderr)
    print(file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    k_values = sorted(set(args.topk))
    ranking_path = Path(args.ranking)
    evaluations_path = Path(args.evaluations)
    querylist_path = Path(args.querylist)
    output_path = Path(args.output) if args.output else None

    try:
        ranking_data = load_json(ranking_path)
        eval_data = load_evaluations(evaluations_path)
    except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    # Index evaluations by 0-based int ID and by question text (fallback)
    eval_by_id = {}
    eval_by_question = {}
    for entry in eval_data:
        eid = int(entry["query_id"])
        eval_by_id[eid] = entry
        eval_by_question[entry["question"].strip()] = entry

    # Load query IDs to evaluate from CSV (0-based, column "ID")
    valid_query_ids = set()
    try:
        with querylist_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                valid_query_ids.add(int(row["ID"]))
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    results_by_method = defaultdict(list)
    per_query_results = []
    skipped = 0

    for ranking_entry in ranking_data:
        # ranking uses 1-based IDs; eval/CSV use 0-based IDs
        ranking_id = int(ranking_entry["query_id"])
        eval_id = ranking_id - 1

        if eval_id not in valid_query_ids:
            continue

        # Look up evaluation: first by ID, then by question text
        eval_entry = eval_by_id.get(eval_id)
        if eval_entry is None:
            eval_entry = eval_by_question.get(ranking_entry["question"].strip())
        if eval_entry is None:
            print(
                f"Warning: no evaluation found for ranking query_id={ranking_id} "
                f"(eval_id={eval_id}), skipping",
                file=sys.stderr,
            )
            skipped += 1
            continue

        query_result = {
            "query_id": eval_id,
            "question": ranking_entry["question"],
            "methods": {},
        }

        for method, ranked_courses in ranking_entry["methods"].items():
            m = compute_metrics(ranked_courses, eval_entry, k_values, args.threshold)
            query_result["methods"][method] = m
            results_by_method[method].append(m)

        per_query_results.append(query_result)

    aggregate = {method: mean_metrics(ml) for method, ml in results_by_method.items()}

    print_summary(aggregate, len(per_query_results), skipped)

    output = {
        "config": {
            "ranking_file": str(ranking_path),
            "eval_file": str(evaluations_path),
            "querylist_file": str(querylist_path),
            "k_values": k_values,
            "relevance_threshold": args.threshold,
            "num_queries_evaluated": len(per_query_results),
            "num_queries_skipped": skipped,
        },
        "aggregate": aggregate,
        "per_query": per_query_results,
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {output_path}", file=sys.stderr)
    else:
        print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
