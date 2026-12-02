"""Prediction-only service rates for the pipelines on each side of a Stream.

Stage latency tables remain untouched. Boundaries follow pdg_builder's existing
convention: include the first materialized operator and stop. A whole-operator
model is used at that endpoint; no untrained build/probe phase split is invented.
"""
from __future__ import annotations

import math
from numbers import Real


def _is_stream(node):
    name = node.operator_type.lower()
    return 'streaming' in name or name == 'stream' or name.startswith('stream ')


class PipelineEdgeRates:
    def __init__(self, blocks, edge_work):
        self.blocks = blocks
        self.work = dict(edge_work)
        self.pairs = {}
        self._own_cache = {}
        expected = {(child, tid) for tid, tb in blocks.items() for child in tb.child_thread_ids}
        for edge in expected:
            value = self.work.get(edge)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'Positive estimated edge_work required for {edge}')
        for c, block in blocks.items():
            for stream in block.nodes:
                for child in stream.child_plans:
                    if child.thread_id == c:
                        continue
                    edge = child.thread_id, c
                    if not _is_stream(stream) or edge not in expected:
                        raise ValueError(f'Cross-stage edge must have a Stream boundary: {edge}')
                    if edge in self.pairs:
                        raise ValueError(f'Multiple Stream boundaries for stage pair {edge}; explicit per-Stream keys required')
                    producer = self._down(child, edge[0])
                    consumer = self._up(stream, c)
                    self.pairs[edge] = (tuple(producer), tuple(consumer))
        if set(self.pairs) != expected:
            raise ValueError(f'Missing Stream topology for edges {expected - set(self.pairs)}')

    def _down(self, root, stage):
        result, seen, active = [], set(), set()

        def visit(node):
            if node.thread_id != stage:
                return
            key = id(node)
            if key in active:
                raise ValueError('Cycle in producer pipeline')
            if key in seen:
                return
            seen.add(key)
            active.add(key)
            result.append(node)
            if not node.materialized and not _is_stream(node):
                for child in node.child_plans:
                    visit(child)
            active.remove(key)

        visit(root)
        return result

    def _up(self, stream, stage):
        result, seen = [], set()
        node = stream
        while node is not None and node.thread_id == stage:
            if id(node) in seen:
                raise ValueError('Cycle in consumer pipeline')
            if node is not stream and _is_stream(node):
                break
            seen.add(id(node))
            result.append(node)
            if node.materialized:
                break
            node = node.parent_node
        return result

    def operator_time(self, node, dop):
        """Recover own predicted work from an already merged subtree table."""
        key = id(node), dop
        if key not in self._own_cache:
            try:
                total = float(node.pred_dop_exec_map[dop])
                children = sum(float(ch.pred_dop_exec_map[dop]) for ch in node.child_plans
                               if ch.thread_id == node.thread_id)
            except KeyError as exc:
                raise ValueError(f'Missing operator prediction: plan {node.plan_id}, DOP {dop}') from exc
            value = total - children
            tolerance = max(1e-6, abs(total) * 1e-9)
            if not math.isfinite(value) or value < -tolerance:
                raise ValueError(f'Invalid own operator prediction: plan {node.plan_id}, DOP {dop}')
            self._own_cache[key] = max(0.0, value)
        return self._own_cache[key]

    def durations(self, edge, dop):
        p, c = edge
        producer, consumer = self.pairs[edge]
        values = tuple(sum(self.operator_time(node, dop[stage]) for node in nodes)
                       for stage, nodes in [(p, producer), (c, consumer)])
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f'Nonpositive pipeline service time at edge {edge}')
        return values

    def __call__(self, edge, dop):
        pt, ct = self.durations(edge, dop)
        return self.work[edge] / pt, self.work[edge] / ct

    def describe(self, dop):
        output = []
        for edge, pair in sorted(self.pairs.items()):
            pt, ct = self.durations(edge, dop)
            p, c = edge
            def details(nodes, stage):
                return [dict(plan_id=int(n.plan_id), operator=n.operator_type,
                             breaker=bool(n.materialized), own_prediction_ms=self.operator_time(n, dop[stage]))
                        for n in nodes]
            output.append(dict(edge=list(edge), estimated_bytes=float(self.work[edge]),
                producer_dop=int(dop[p]), consumer_dop=int(dop[c]),
                producer_pipeline_ms=pt, consumer_pipeline_ms=ct,
                producer_stage_ms=float(self.blocks[p].pred_dop_exec_time[dop[p]]),
                consumer_stage_ms=float(self.blocks[c].pred_dop_exec_time[dop[c]]),
                producer_nodes=details(pair[0], p), consumer_nodes=details(pair[1], c)))
        return output
