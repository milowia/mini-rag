"""
src/eval/run_eval.py

Evaluation harness: runs golden queries through the pipeline,
computes NDCG / MRR / Recall@K, and prints a report.

Usage:
    python -m src.eval.run_eval --queries data/eval/golden_queries.json

Golden queries format (data/eval/golden_queries.json):
[
  {
    "query": "diffuseur électrique parfum maison",
    "user_type": "retailer",
    "relevant_product_ids": ["GR595FF0GVDZ0NAFAMZ", "BR146FF10VQZWNAFAMZ"],
    "filters": {}
  },
  ...
]

How to build the golden set (fast approach for MVP):
1. Run a handful of searches manually via the API
2. Inspect results, mark which product IDs are relevant
3. Save as JSON — 20-30 queries is enough for early signal
"""

import json
import logging
import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.retrieval.hybrid import hybrid_search
from src.reranking.reranker import rerank
from src.eval.metrics import compute_all_metrics, aggregate_metrics

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger(__name__)
console = Console()


def run_eval(queries_path: str, top_k: int = 20, rerank_top_n: int = 5) -> dict:
    with open(queries_path, encoding="utf-8") as f:
        golden = json.load(f)

    console.print(f"\n[bold cyan]🔍 Running eval on {len(golden)} queries...[/bold cyan]\n")
    
    per_query_metrics = []
    results_log = []

    for item in golden:
        query = item["query"]
        user_type = item.get("user_type", "retailer")
        relevant_ids = item["relevant_product_ids"]
        filters = item.get("filters", {})

        t0 = time.time()

        # Retrieval
        candidates = hybrid_search(
            query=query,
            user_type=user_type,
            filters=filters,
            top_k=top_k,
        )
        retrieved_ids_full = [c["product_id"] for c in candidates]

        # Rerank
        top = rerank(query=query, candidates=candidates, top_n=rerank_top_n)
        retrieved_ids_reranked = [r["product_id"] for r in top]

        latency_ms = int((time.time() - t0) * 1000)

        # Metrics — compute on full retrieval (recall), reranked (ndcg)
        metrics = compute_all_metrics(retrieved_ids_reranked, relevant_ids)
        metrics["recall_20"] = sum(1 for pid in retrieved_ids_full if pid in set(relevant_ids)) / max(len(relevant_ids), 1)
        metrics["latency_ms"] = latency_ms

        per_query_metrics.append(metrics)
        results_log.append({
            "query": query,
            "metrics": metrics,
            "retrieved_ids": retrieved_ids_reranked,
        })

    aggregated = aggregate_metrics(per_query_metrics)

    # --- Pretty table ---
    table = Table(title="Search Quality Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right")
    table.add_column("Target", justify="right", style="dim")
    
    targets = {
        "ndcg_5": "≥ 0.72",
        "ndcg_10": "≥ 0.68",
        "mrr": "≥ 0.65",
        "recall_5": "—",
        "recall_10": "—",
        "recall_20": "≥ 0.85",
        "latency_ms": "≤ 800",
    }

    for key, val in aggregated.items():
        color = "green" if _is_good(key, val) else "red"
        table.add_row(key, f"[{color}]{val:.4f}[/{color}]", targets.get(key, "—"))

    console.print(table)

    # --- Per-query breakdown ---
    console.print("\n[bold]Per-query breakdown:[/bold]")
    for r in results_log:
        m = r["metrics"]
        icon = "✅" if m["ndcg_5"] >= 0.5 else "⚠️ "
        console.print(
            f"  {icon} [{m['ndcg_5']:.2f} NDCG@5] [{m['mrr']:.2f} MRR] "
            f"'{r['query'][:60]}'"
        )

    return aggregated


def _is_good(metric: str, val: float) -> bool:
    thresholds = {
        "ndcg_5": 0.72, "ndcg_10": 0.68, "mrr": 0.65, "recall_20": 0.85
    }
    if metric in thresholds:
        return val >= thresholds[metric]
    if metric == "latency_ms":
        return val <= 800
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/eval/golden_queries.json")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--rerank-top-n", type=int, default=5)
    args = parser.parse_args()

    run_eval(args.queries, args.top_k, args.rerank_top_n)
