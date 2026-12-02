"""Cost-aware, SLA-constrained single-stage DOP search.

This module deliberately does not choose a latency/cost estimator or a hardware
budget. Callers supply their existing *full-query* evaluator, legal DOP domains,
and feasibility checker. Latency and SLO must use the same unit; cost is returned
unchanged. No model, billing formula, PADG, or legacy search is implemented here.
"""
from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

DopConfig = Dict[int, int]
ConfigKey = Tuple[Tuple[int, int], ...]
Edge = Tuple[int, int]  # (producer stage, consumer stage), never plan-parent order
RECOVERY = "performance_recovery"
REDUCTION = "cost_reduction"


@dataclass(frozen=True)
class SearchConfig:
    initial_step: int = 8
    minimum_step: int = 1
    step_reduction_factor: int = 2
    rate_match_tolerance: float = 0.05
    latency_gain_threshold: float = 0.01
    cost_gain_threshold: float = 0.01
    latency_tie_tolerance: float = 0.001
    max_iterations: int = 100
    max_evaluations: int = 1000
    max_lookahead_depth: int = 2  # 1 disables lookahead
    max_lookahead_candidates: int = 20  # maximum evaluated paths per layer

    max_backtracks: int = 8  # 0 preserves the original single-path search
    max_backtrack_depth: int = 16  # retained decision checkpoints
    max_backtrack_branches: int = 3  # alternatives retained per checkpoint
    initialization: str = "reference"  # appended to preserve positional configuration arguments
    initial_parallel_dop: Optional[int] = None  # None preserves maximum-domain initialization

    def __post_init__(self):
        if self.initialization not in ("reference", "high_dop"):
            raise ValueError("initialization must be reference or high_dop")
        if self.initial_parallel_dop is not None and (
                isinstance(self.initial_parallel_dop, bool)
                or not isinstance(self.initial_parallel_dop, Integral)
                or self.initial_parallel_dop < 1):
            raise ValueError("initial_parallel_dop must be a positive integer or None")
        for name in ("initial_step", "minimum_step", "max_iterations", "max_evaluations",
                     "max_lookahead_depth", "max_lookahead_candidates"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.step_reduction_factor, bool)
                or not isinstance(self.step_reduction_factor, Integral)
                or self.step_reduction_factor < 2):
            raise ValueError("step_reduction_factor must be an integer >= 2")
        if self.initial_step < self.minimum_step:
            raise ValueError("initial_step must be >= minimum_step")
        if (isinstance(self.max_backtracks, bool)
                or not isinstance(self.max_backtracks, Integral) or self.max_backtracks < 0):
            raise ValueError("max_backtracks must be a nonnegative integer")
        for name in ("max_backtrack_depth", "max_backtrack_branches"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rate_match_tolerance", "latency_gain_threshold",
                     "cost_gain_threshold", "latency_tie_tolerance"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or not 0 <= value < 1):
                raise ValueError(f"{name} must be finite and in [0, 1)")


@dataclass(frozen=True)
class EvaluationResult:
    latency: float
    cost: float


@dataclass(frozen=True)
class CandidateAction:
    stage_id: int
    old_dop: int
    new_dop: int
    direction: int
    requested_step: int
    origin_edges: Tuple[Edge, ...] = ()
    matched_rate: bool = False


@dataclass
class SearchResult:
    dop_config: DopConfig
    predicted_latency: float
    predicted_cost: float
    sla_feasible: bool
    search_converged: bool
    evaluation_count: int
    search_time: float
    termination_reason: str
    initial_dop: DopConfig
    search_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _Path:
    dop: DopConfig
    value: EvaluationResult
    actions: Tuple[CandidateAction, ...]


class _BudgetExhausted(Exception):
    pass


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


class CostAwareDOPPrediction:
    """Two one-way phases: recover predicted SLA, then reduce cost within SLA.

    All callbacks must evaluate the same frozen query/model/engine context.
    Each callback receives its own configuration copy. Evaluators maintaining
    mutable plan state must reset that state for every call (see from_piper).
    There is no dependency repair, NSGA-II, beam, or atomic multi-stage action.
    Search termination is local/heuristic, not a global infeasibility proof.
    """

    def __init__(self, stage_domains: Mapping[int, Sequence[int]], dependencies: Sequence[Edge],
                 *, reference_dop: Callable[[], Mapping[int, int]],
                 edge_rates: Callable[[Edge, DopConfig], Tuple[float, float]],
                 evaluate_query: Callable[[DopConfig], EvaluationResult],
                 is_feasible: Callable[[DopConfig], bool],
                 config: Optional[SearchConfig] = None,
                 logger: Optional[logging.Logger] = None):
        self.config = config or SearchConfig()
        self.logger = logger or logging.getLogger(__name__)
        self.domains = {}
        for stage, values in stage_domains.items():
            stage = _integer(stage, "stage ID")
            domain = tuple(sorted({_integer(v, "DOP") for v in values}))
            if not domain or domain[0] < 1:
                raise ValueError("Every stage needs a nonempty positive DOP domain")
            self.domains[stage] = domain
        if not self.domains:
            raise ValueError("At least one stage is required")
        self.edges = tuple(sorted({(_integer(p, "producer"), _integer(c, "consumer"))
                                   for p, c in dependencies}))
        for p, c in self.edges:
            if p == c or p not in self.domains or c not in self.domains:
                raise ValueError(f"Invalid dependency edge: {(p, c)}")
        for callback in (reference_dop, edge_rates, evaluate_query, is_feasible):
            if not callable(callback):
                raise TypeError("Reference, rate, full-query and feasibility callbacks are required")
        self.reference_dop = reference_dop
        self.edge_rates = edge_rates
        self.evaluate_query = evaluate_query
        self.is_feasible = is_feasible

    @staticmethod
    def _key(dop: Mapping[int, int]) -> ConfigKey:
        return tuple(sorted(dop.items()))

    def _record(self, event: str, **values):
        record = dict(event=event, mode=self._mode, **copy.deepcopy(values))
        self._history.append(record)
        self.logger.debug("cost_aware_dop_prediction %s", record)

    def _evaluate(self, dop: DopConfig) -> Optional[EvaluationResult]:
        key = self._key(dop)
        if key in self._cache:
            self._record("cache_hit", dop=dop)
            return self._cache[key]
        if set(dop) != set(self.domains) or any(dop[s] not in self.domains[s] for s in dop):
            self._cache[key] = None
            self._record("rejected", dop=dop, reason="illegal_domain")
            return None
        try:
            feasible = self.is_feasible(dict(dop))
        except Exception as exc:
            self._errors = True
            self._cache[key] = None
            self._record("rejected", dop=dop, reason="feasibility_error", error=str(exc))
            return None
        if not feasible:
            self._cache[key] = None
            self._record("rejected", dop=dop, reason="engine_or_resource_constraint")
            return None
        if self._count >= self.config.max_evaluations:
            raise _BudgetExhausted
        self._count += 1  # failed prediction attempts also consume the budget
        try:
            value = self.evaluate_query(dict(dop))
            if not isinstance(value, EvaluationResult):
                raise TypeError("evaluate_query must return EvaluationResult(latency, cost)")
            if any(isinstance(v, bool) or not isinstance(v, Real)
                   or not math.isfinite(v) or v < 0 for v in (value.latency, value.cost)):
                raise ValueError("Predicted latency and cost must be finite and nonnegative")
            value = EvaluationResult(float(value.latency), float(value.cost))
        except Exception as exc:
            self._errors = True
            self._cache[key] = None
            self._record("evaluation_error", dop=dop, error=str(exc))
            return None
        self._cache[key] = value
        path = _Path(dict(dop), value, ())
        if self._attempt is None or (value.latency, value.cost, key) < (
                self._attempt.value.latency, self._attempt.value.cost, self._key(self._attempt.dop)):
            self._attempt = path
        if value.latency <= self._slo and (self._best is None or (value.cost, value.latency, key) < (
                self._best.value.cost, self._best.value.latency, self._key(self._best.dop))):
            self._best = path
        self._record("evaluation", dop=dop, latency=value.latency, cost=value.cost,
                     sla_feasible=value.latency <= self._slo, evaluation_count=self._count)
        return value

    def _choices(self, dop: DopConfig):
        """Analyze every edge separately; retain edge evidence after deduplication."""
        descending = self.config.initialization == "high_dop"
        direction = -1 if descending else (1 if self._mode == RECOVERY else -1)
        selected = {}  # stage -> (source edges, at least one matched source edge)
        rates = []
        for edge in self.edges:
            p, c = edge
            try:
                rp, rc = self.edge_rates(edge, dict(dop))
                if any(isinstance(v, bool) or not isinstance(v, Real)
                       or not math.isfinite(v) or v < 0 for v in (rp, rc)):
                    raise ValueError("Edge rates must be finite, nonnegative, common-unit values")
                mismatch = abs(rp - rc) / max(rp, rc, 1e-12)
                matched = mismatch <= self.config.rate_match_tolerance
                if descending and self._mode == RECOVERY:
                    # Descending initialization explores only reductions. Try
                    # either endpoint; only full-query latency gains or SLA
                    # feasibility can be accepted by _choose.
                    stages = [p, c]
                elif matched:
                    stages = [p, c]
                elif self._mode == RECOVERY:
                    stages = [p if rp < rc else c]
                else:
                    stages = [c if rp < rc else p]
                rates.append(dict(edge=edge, producer_rate=float(rp), consumer_rate=float(rc),
                                  mismatch=mismatch, matched=matched))
            except Exception as exc:
                # Unknown rates must not silently remove a potentially useful stage.
                self._errors = True
                stages, matched = [p, c], False
                rates.append(dict(edge=edge, error=str(exc)))
            for stage in stages:
                origins, previous_match = selected.setdefault(stage, ([], False))
                origins.append(edge)
                selected[stage] = (origins, previous_match or matched)
        if not self.edges:
            selected = {s: ([], False) for s in self.domains}
        self._record("stage_selection", dop=dop, edge_rates=rates,
                     candidates=[dict(stage_id=s, direction=direction, origin_edges=origins)
                                 for s, (origins, _) in sorted(selected.items())])
        return [(s, direction, tuple(origins), matched)
                for s, (origins, matched) in sorted(selected.items())]

    def _actions(self, dop: DopConfig, step: int):
        for stage, direction, origins, matched in self._choices(dop):
            legal = [v for v in self.domains[stage] if (v - dop[stage]) * direction > 0]
            if not legal:
                continue
            # Snap to an engine-legal value, including sparse/quantized domains.
            target = dop[stage] + direction * step
            new = min(legal, key=lambda v: (abs(v - target), abs(v - dop[stage]), v))
            yield CandidateAction(stage, dop[stage], new, direction, step, origins, matched)

    def _expand(self, parent: _Path, step: int):
        for action in self._actions(parent.dop, step):
            child = self._apply(parent, action)
            if child is not None:
                yield child

    def _apply(self, parent: _Path, action: CandidateAction):
        dop = dict(parent.dop)
        dop[action.stage_id] = action.new_dop
        self._record("candidate", parent=parent.dop, dop=dop, action=asdict(action))
        value = self._evaluate(dop)
        if value is not None:
            self._record("candidate_result", parent=parent.dop, dop=dop,
                         latency=value.latency, cost=value.cost,
                         delta_latency=value.latency - parent.value.latency,
                         delta_cost=value.cost - parent.value.cost,
                         sla_feasible=value.latency <= self._slo)
        return _Path(dop, value, parent.actions + (action,)) if value is not None else None

    def _choose(self, paths: Sequence[_Path], current: EvaluationResult) -> Optional[_Path]:
        if self._mode == REDUCTION:
            good = [p for p in paths if p.value.latency <= self._slo
                    and (current.cost - p.value.cost) / max(current.cost, 1e-12)
                    > self.config.cost_gain_threshold]
            return min(good, key=lambda p: (p.value.cost, p.value.latency, self._key(p.dop))) if good else None
        good = [p for p in paths if p.value.latency <= self._slo
                or (current.latency - p.value.latency) / max(current.latency, 1e-12)
                > self.config.latency_gain_threshold]
        if not good:
            return None
        feasible = [p for p in good if p.value.latency <= self._slo]
        pool = feasible or good
        fastest = min(p.value.latency for p in pool)
        tied = [p for p in pool if p.value.latency <= fastest
                + self.config.latency_tie_tolerance * max(current.latency, 1e-12)]
        return min(tied, key=lambda p: (p.value.cost, p.value.latency, self._key(p.dop)))

    def _lookahead(self, direct: Sequence[_Path], current: EvaluationResult, step: int):
        cfg = self.config
        frontier = sorted((p for p in direct if p.actions[0].matched_rate),
                          key=lambda p: (p.value.latency, p.value.cost, self._key(p.dop)))
        frontier = frontier[:cfg.max_lookahead_candidates]
        for depth in range(2, cfg.max_lookahead_depth + 1):
            layer, seen = [], set()
            for parent in frontier:
                for action in self._actions(parent.dop, step):
                    dop = dict(parent.dop)
                    dop[action.stage_id] = action.new_dop
                    key = self._key(dop)
                    if key in seen:
                        continue
                    seen.add(key)  # includes invalid predictions, not just successful paths
                    child = self._apply(parent, action)
                    if child is not None:
                        layer.append(child)
                    if len(seen) >= cfg.max_lookahead_candidates:
                        break
                if len(seen) >= cfg.max_lookahead_candidates:
                    break
            self._record("lookahead", depth=depth, candidates=[p.dop for p in layer])
            winner = self._choose(layer, current)
            if winner is not None:
                return winner
            frontier = layer
            if not frontier:
                break
        return None

    def _remember_alternatives(self, parent, paths, winner, step):
        if not self.config.max_backtracks:
            return
        remaining = [p for p in paths if self._key(p.dop) != self._key(winner.dop)
                     and self._key(p.dop) not in self._accepted_keys]
        alternatives = []
        while remaining and len(alternatives) < self.config.max_backtrack_branches:
            candidate = self._choose(remaining, parent.value)
            if candidate is None:
                break
            alternatives.append(candidate)
            remaining = [p for p in remaining if self._key(p.dop) != self._key(candidate.dop)]
        if alternatives:
            self._branches.append((parent, self._mode, step, alternatives))
            self._branches = self._branches[-self.config.max_backtrack_depth:]
            self._record("checkpoint", dop=parent.dop, step=step,
                         alternatives=[p.dop for p in alternatives])

    def _backtrack(self, current):
        while self._branches and self._backtrack_count < self.config.max_backtracks:
            parent, mode, step, alternatives = self._branches.pop()
            alternatives = [p for p in alternatives if self._key(p.dop) not in self._accepted_keys]
            if not alternatives:
                continue
            self._mode = mode
            winner = self._choose(alternatives, parent.value)
            if winner is None:
                continue
            remaining = [p for p in alternatives if self._key(p.dop) != self._key(winner.dop)]
            if remaining:
                self._branches.append((parent, mode, step, remaining))
            self._backtrack_count += 1
            self._record("backtrack", from_dop=current.dop, restored_dop=parent.dop,
                         next_dop=winner.dop, step=step, count=self._backtrack_count)
            return parent, winner, step
        return None

    def search(self, latency_slo: float) -> SearchResult:
        """Return the best evaluated feasible config, or the lowest-latency attempt.

        A budget stop is not convergence; no feasible result found is not proof
        that no feasible configuration exists. Prediction failures are logged and
        cached. An invalid initial reference fails explicitly instead of inventing
        a prediction or silently repairing its DOPs.
        """
        if (isinstance(latency_slo, bool) or not isinstance(latency_slo, Real)
                or not math.isfinite(latency_slo) or latency_slo <= 0):
            raise ValueError("latency_slo must be positive and finite")
        started = time.monotonic()
        self._slo, self._mode = float(latency_slo), RECOVERY
        self._cache, self._history = {}, []
        self._branches, self._accepted_keys, self._backtrack_count = [], set(), 0
        self._count, self._best, self._attempt, self._errors = 0, None, None, False
        if self.config.initialization == "high_dop":
            target = self.config.initial_parallel_dop
            initial = {stage: (max(domain) if target is None else
                               min(domain, key=lambda d: (abs(d - target), d)))
                       for stage, domain in self.domains.items()}
        else:
            initial = {_integer(k, "stage ID"): _integer(v, "reference DOP")
                       for k, v in self.reference_dop().items()}
        self._record("initialization", dop=initial, latency_slo=self._slo,
                     strategy=self.config.initialization, initial_step=self.config.initial_step,
                     initial_parallel_dop=self.config.initial_parallel_dop)
        value = self._evaluate(initial)
        if value is None:
            raise ValueError("Invalid initial reference; inspect feasibility/evaluation callback and domains")
        current = _Path(dict(initial), value, ())
        self._accepted_keys.add(self._key(initial))
        if value.latency <= self._slo:
            self._mode = REDUCTION
        self._record("mode", dop=current.dop)
        step, reason, converged = self.config.initial_step, "max_iterations", False
        try:
            for iteration in range(1, self.config.max_iterations + 1):
                self._record("round", iteration=iteration, dop=current.dop, step=step,
                             latency=current.value.latency, cost=current.value.cost)
                direct = list(self._expand(_Path(current.dop, current.value, ()), step))
                direct = [p for p in direct if self._key(p.dop) not in self._accepted_keys]
                winner = self._choose(direct, current.value)
                if winner is None and self._mode == RECOVERY and self.config.max_lookahead_depth > 1:
                    winner = self._lookahead(direct, current.value, step)
                if winner is None:
                    if step > self.config.minimum_step:
                        new_step = max(self.config.minimum_step, step // self.config.step_reduction_factor)
                        self._record("step_reduced", old_step=step, step=new_step,
                                     reason="no_sufficient_global_gain_or_SLA_violation")
                        step = new_step
                        continue
                    restored = self._backtrack(current)
                    if restored is None:
                        reason = ("backtrack_budget" if self._branches else
                                  "no_latency_gain" if self._mode == RECOVERY else "no_cost_gain")
                        converged = not self._errors and not self._branches
                        break
                    current, winner, step = restored
                else:
                    self._remember_alternatives(current, direct, winner, step)
                if winner is not None:
                    path_config, path_trace = dict(current.dop), []
                    for action in winner.actions:
                        path_config[action.stage_id] = action.new_dop
                        ev = self._cache[self._key(path_config)]
                        path_trace.append(dict(action=asdict(action), dop=dict(path_config),
                                               latency=ev.latency, cost=ev.cost))
                    self._record("accepted", before=current.dop, dop=winner.dop, path=path_trace,
                                 delta_latency=winner.value.latency - current.value.latency,
                                 delta_cost=winner.value.cost - current.value.cost)
                    self.logger.info("cost_aware_dop_prediction accepted %s", winner.dop)
                    current = _Path(winner.dop, winner.value, ())
                    self._accepted_keys.add(self._key(current.dop))
                    if self._mode == RECOVERY and current.value.latency <= self._slo:
                        self._mode = REDUCTION
                        self._record("mode", dop=current.dop)
                    step = self.config.initial_step
        except _BudgetExhausted:
            reason = "max_evaluations"
        chosen = self._best or self._attempt
        self._record("termination", reason=reason, search_converged=converged,
                     dop=chosen.dop, latency=chosen.value.latency, cost=chosen.value.cost,
                     sla_feasible=chosen.value.latency <= self._slo, evaluation_count=self._count,
                     backtrack_count=self._backtrack_count, pending_checkpoints=len(self._branches))
        self.logger.info("cost_aware_dop_prediction stopped: %s", reason)
        return SearchResult(dict(chosen.dop), chosen.value.latency, chosen.value.cost,
                            chosen.value.latency <= self._slo, converged, self._count,
                            time.monotonic() - started, reason, dict(initial), copy.deepcopy(self._history))

    @classmethod
    def from_piper(cls, thread_blocks, all_nodes, *, stage_domains, query_evaluator,
                   feasibility_checker, edge_work=None, edge_rate_estimator=None,
                   rate_matching_kwargs=None, config=None, logger=None):
        """Light adapter; legacy code is imported/called, never copied or changed.

        query_evaluator(blocks, nodes, dop) must call the chosen existing full-query
        latency/cost mechanism and return EvaluationResult in its original units.
        It receives fresh graph copies, retaining shared *read-only* ONNX managers.
        feasibility_checker(dop) supplies engine/hardware constraints, not heuristic
        matching intervals. stage_domains must come from legal engine DOPs.

        Supply edge_rate_estimator(edge, dop) in common throughput units,
        or provide edge_work[edge] in common units. The default adapter extracts
        the two adjacent pipelines and divides work by their own predicted work.
        It never uses whole-stage or exec-minus-blocking durations. Missing predictions are
        errors, not zero-cost/instantaneous processing. No guessed work volume,
        latency estimator, monetary formula or resource budget is supplied.
        """
        from optimization.optimizer import (
            compute_optimal_dops_for_query, _enforce_serial_dop_constraints,
            _root_pipeline_thread_ids_from_nodes, _thread_block_must_be_serial,
        )

        def clone(graph):
            blocks, nodes = graph
            memo = {}
            for n in list(nodes) + [n for b in blocks.values() for n in b.nodes]:
                manager = getattr(n, "onnx_manager", None)
                if manager is not None:
                    memo[id(manager)] = manager  # InferenceSession is not deepcopy-able
            return copy.deepcopy(graph, memo)

        snapshot = clone((thread_blocks, all_nodes))
        matching_options = copy.deepcopy(rate_matching_kwargs or {})
        roots = _root_pipeline_thread_ids_from_nodes(snapshot[1])
        for tid, tb in snapshot[0].items():
            if _thread_block_must_be_serial(tb, roots) and set(stage_domains[tid]) != {1}:
                raise ValueError(f"Serial stage {tid} must have domain {{1}}")
        edges = tuple((child, tid) for tid, tb in snapshot[0].items()
                      for child in tb.child_thread_ids)
        if edges and edge_rate_estimator is None and (edge_work is None or any(e not in edge_work for e in edges)):
            raise ValueError("Provide common edge_work or a true edge_rate_estimator")
        work = copy.deepcopy(edge_work or {})
        if edge_rate_estimator is None:
            for edge in edges:
                amount = work[edge]
                if (isinstance(amount, bool) or not isinstance(amount, Real)
                        or not math.isfinite(amount) or amount <= 0):
                    raise ValueError(f"Common work for edge {edge} must be positive and finite")

        def reference():
            blocks, nodes = clone(snapshot)
            compute_optimal_dops_for_query(blocks, **copy.deepcopy(matching_options))
            _enforce_serial_dop_constraints(blocks, nodes)
            return {tid: tb.optimal_dop for tid, tb in blocks.items()}

        pipeline_rates = None
        if edge_rate_estimator is None:
            from optimization.pipeline_rates import PipelineEdgeRates
            pipeline_rates = PipelineEdgeRates(snapshot[0], work)

        def rates(edge, dop):
            if edge_rate_estimator is not None:
                return edge_rate_estimator(edge, dict(dop))
            return pipeline_rates(edge, dict(dop))

        def evaluate(dop):
            blocks, nodes = clone(snapshot)
            return query_evaluator(blocks, nodes, dict(dop))

        return cls(stage_domains, edges, reference_dop=reference, edge_rates=rates,
                   evaluate_query=evaluate, is_feasible=feasibility_checker,
                   config=config, logger=logger)
