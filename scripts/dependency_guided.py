"""Command-line entry point for dependency-guided stage DOP prediction."""
import argparse
import json
import math
import os
from graphlib import TopologicalSorter
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from config.main_config import DOP_SETS
from core.onnx_manager import ONNXModelManager
from optimization.cost_aware_dop_prediction import CostAwareDOPPrediction, EvaluationResult
from optimization.optimizer import (
    _enforce_serial_dop_constraints, _root_pipeline_thread_ids_from_nodes,
    _thread_block_must_be_serial, compute_optimal_dops_for_query,
)
from optimization.pipeline_rates import PipelineEdgeRates
from optimization.threading_utils import update_thread_blocks
from optimization.tree_updater import build_query_trees


def read_plans(path):
    frame = pd.read_csv(path, sep=";", dtype={"child_plan": "string"})
    numeric = ["query_id", "plan_id", "query_dop", "dop", "estimate_rows", "width", "up_dop", "down_dop"]
    missing = set(numeric + ["operator_type", "child_plan"]) - set(frame)
    if missing or frame.empty:
        raise ValueError(f"Expected a nonempty semicolon-separated plan with header. Missing columns: {sorted(missing)}")
    for name in numeric:
        values = pd.to_numeric(frame[name], errors="raise")
        if not values.map(math.isfinite).all() or (values < 0).any():
            raise ValueError(f"{name} must contain finite, nonnegative numbers")
        if name not in ("estimate_rows", "width") and (values % 1 != 0).any():
            raise ValueError(f"{name} must contain integers")
        frame[name] = values
    if (frame[["dop", "query_dop"]] < 1).any().any() or frame.operator_type.fillna("").str.strip().eq("").any():
        raise ValueError("Every node needs positive DOPs and an operator type")
    if frame.duplicated(["query_id", "plan_id"]).any() or frame.groupby("query_id").query_dop.nunique().gt(1).any():
        raise ValueError("Supply one plan per query_id with unique plan_id values")
    # Run with estimates only, even when given an export containing native timings.
    frame["actual_rows"] = frame["estimate_rows"]
    for name in ("execution_time", "stream_data_send_time", "stream_quota_time", "peak_mem", "build_time", "hash_time"):
        frame[name] = 0
    if "estimate_costs" not in frame:
        frame["estimate_costs"] = 0
    for qid, group in frame.groupby("query_id"):
        graph = {int(row.plan_id): [int(v) for v in str(row.child_plan).split(",")]
                 if pd.notna(row.child_plan) and str(row.child_plan).strip() else []
                 for row in group.itertuples()}
        children = [child for values in graph.values() for child in values]
        if (set(children) - graph.keys() or len(set(children)) != len(children)
                or len(graph.keys() - set(children)) != 1):
            raise ValueError(f"Query {qid}: child_plan must form a single tree of existing plan IDs")
        tuple(TopologicalSorter(graph).static_order())
    return frame


def predict(nodes, sla_seconds):
    for node in nodes:
        if node.dop == 1:
            node.is_parallel = False
    blocks = update_thread_blocks(nodes, prediction_dops=sorted({1, *DOP_SETS}))
    roots = _root_pipeline_thread_ids_from_nodes(nodes)
    domains = {i: [1] if _thread_block_must_be_serial(block, roots) else sorted(DOP_SETS)
               for i, block in blocks.items()}
    work = {(child.thread_id, parent.thread_id): float(parent.estimate_rows * parent.width)
            for parent in nodes for child in parent.child_plans if parent.thread_id != child.thread_id}
    rates = PipelineEdgeRates(blocks, work)

    def initial():
        compute_optimal_dops_for_query(blocks)
        _enforce_serial_dop_constraints(blocks, nodes)
        return {i: block.optimal_dop for i, block in blocks.items()}

    def evaluate(dop):
        def finish(i):
            block = blocks[i]
            return float(block.pred_dop_exec_time[dop[i]]) + max(
                (finish(child) for child in block.child_thread_ids), default=0.0)
        latency = max(finish(i) for i in roots)
        return EvaluationResult(latency, sum(dop.values()) * latency / 1000.0)

    predictor = CostAwareDOPPrediction(domains, list(work), reference_dop=initial,
                                       edge_rates=rates, evaluate_query=evaluate,
                                       is_feasible=lambda d: all(d[i] in domain for i, domain in domains.items()))
    result = predictor.search(sla_seconds * 1000)
    return {"query_id": int(nodes[0].query_id), "stage_dops": result.dop_config,
            "stage_plan_ids": {i: sorted(int(n.plan_id) for n in b.nodes) for i, b in blocks.items()},
            "predicted_latency_seconds": result.predicted_latency / 1000,
            "predicted_cost_dop_seconds": result.predicted_cost,
            "sla_feasible": result.sla_feasible, "termination_reason": result.termination_reason}


def run():
    parser = argparse.ArgumentParser(description="Predict stage DOPs from physical query plans.")
    parser.add_argument("--algorithm", required=True, choices=["dependency-guided"])
    parser.add_argument("--input", required=True, type=Path, help="Semicolon-separated physical plan CSV")
    parser.add_argument("--model-dir", required=True, type=Path, help="Root of the pretrained operator model folders")
    parser.add_argument("--sla-seconds", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON file")
    args = parser.parse_args()
    if not math.isfinite(args.sla_seconds) or args.sla_seconds <= 0:
        parser.error("--sla-seconds must be positive and finite")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input")
    try:
        plans = read_plans(args.input)
        manager = ONNXModelManager(str(args.model_dir / "operator_non_dop_aware"),
                                   str(args.model_dir / "operator_dop_aware"))
        trees = build_query_trees(plans, manager, use_estimates=True)
        queries = [predict(nodes, args.sla_seconds) for nodes in trees.values()]
        payload = json.dumps({"algorithm": args.algorithm, "sla_seconds": args.sla_seconds,
                              "queries": queries}, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.output.parent, delete=False, mode="w", encoding="utf-8") as tmp:
            try:
                tmp.write(payload)
                tmp.close()
                os.replace(tmp.name, args.output)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    for query in queries:
        print(f"Query {query['query_id']}: stage DOPs {query['stage_dops']}; SLA feasible: {query['sla_feasible']}")
    print(f"Saved recommendations to {args.output.resolve()}")
