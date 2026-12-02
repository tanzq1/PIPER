"""Dedicated tests: synthetic full-query oracles, never SQL or model training."""
import math
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from optimization.cost_aware_dop_prediction import (
    CostAwareDOPPrediction, EvaluationResult, SearchConfig, RECOVERY, REDUCTION,
)


class SearchTests(unittest.TestCase):
    def make(self, domains=None, seed=None, edges=(), oracle=None, rates=None,
             feasible=None, **options):
        domains = domains or {0: range(1, 9), 1: range(1, 9)}
        seed = dict(seed or {s: 1 for s in domains})
        self.calls = []
        self.references = []

        def reference():
            self.references.append(dict(seed))
            return seed

        def evaluate(dop):
            self.calls.append(tuple(sorted(dop.items())))
            return (oracle or (lambda d: EvaluationResult(8 / min(d.values()), sum(d.values()))))(dop)

        return CostAwareDOPPrediction(
            domains, edges, reference_dop=reference,
            edge_rates=rates or (lambda e, d: (d[e[0]], d[e[1]])),
            evaluate_query=evaluate, is_feasible=feasible or (lambda d: True),
            config=SearchConfig(**options),
        )

    @staticmethod
    def first_selection(result):
        return next(e for e in result.search_history if e['event'] == 'stage_selection')

    def test_reference_is_called_once_and_counted(self):
        s = self.make({0: [1]}, oracle=lambda d: EvaluationResult(1, 2))
        r = s.search(2)
        self.assertEqual(self.references, [{0: 1}])
        self.assertEqual(r.initial_dop, {0: 1})
        self.assertEqual(r.evaluation_count, 1)
        self.assertTrue(r.sla_feasible)

    def test_producer_bottleneck_increases_producer(self):
        s = self.make(seed={0: 1, 1: 2}, edges=[(0, 1)], initial_step=1,
                      oracle=lambda d: EvaluationResult(8 / min(d.values()), sum(d.values())))
        r = s.search(2)
        c = self.first_selection(r)['candidates']
        self.assertEqual([(x['stage_id'], x['direction']) for x in c], [(0, 1)])
        self.assertTrue(r.sla_feasible)
        self.assertGreaterEqual(r.dop_config[0], 4)

    def test_consumer_bottleneck_increases_consumer(self):
        s = self.make(seed={0: 2, 1: 1}, edges=[(0, 1)], initial_step=1,
                      oracle=lambda d: EvaluationResult(8 / min(d.values()), sum(d.values())))
        r = s.search(2)
        self.assertEqual(self.first_selection(r)['candidates'][0]['stage_id'], 1)
        self.assertTrue(r.sla_feasible)

    def test_overprovisioned_consumer_decreases(self):
        s = self.make(seed={0: 1, 1: 4}, edges=[(0, 1)],
                      oracle=lambda d: EvaluationResult(1, sum(d.values())))
        r = s.search(2)
        self.assertEqual(self.first_selection(r)['mode'], REDUCTION)
        self.assertEqual(self.first_selection(r)['candidates'][0]['stage_id'], 1)
        self.assertEqual(r.dop_config, {0: 1, 1: 1})

    def test_overprovisioned_producer_decreases(self):
        s = self.make(seed={0: 4, 1: 1}, edges=[(0, 1)],
                      oracle=lambda d: EvaluationResult(1, sum(d.values())))
        r = s.search(2)
        self.assertEqual(self.first_selection(r)['candidates'][0]['stage_id'], 0)
        self.assertEqual(r.dop_config, {0: 1, 1: 1})

    def test_matched_rates_both_candidates_for_recovery(self):
        r = self.make(edges=[(0, 1)], max_evaluations=1).search(1)
        self.assertEqual([(x['stage_id'], x['direction']) for x in self.first_selection(r)['candidates']],
                         [(0, 1), (1, 1)])

    def test_matched_rates_both_candidates_for_reduction(self):
        r = self.make(seed={0: 3, 1: 3}, edges=[(0, 1)], max_iterations=1,
                      oracle=lambda d: EvaluationResult(1, sum(d.values()))).search(2)
        self.assertEqual([(x['stage_id'], x['direction']) for x in self.first_selection(r)['candidates']],
                         [(0, -1), (1, -1)])

    def test_all_dependency_edges_retained_without_averaging(self):
        r = self.make(domains={s: range(1, 9) for s in range(3)}, seed={0: 1, 1: 3, 2: 4},
                      edges=[(0, 1), (0, 2)], max_iterations=1, max_lookahead_depth=1,
                      oracle=lambda d: EvaluationResult(10, sum(d.values()))).search(1)
        selection = self.first_selection(r)
        self.assertEqual(len(selection['candidates']), 1)
        self.assertEqual(selection['candidates'][0]['origin_edges'], [(0, 1), (0, 2)])
        self.assertEqual([e['consumer_rate'] for e in selection['edge_rates']], [3, 4])

    def test_stage_participating_in_two_edges_is_not_voted_out(self):
        r = self.make(domains={s: range(1, 5) for s in range(3)}, seed={0: 1, 1: 3, 2: 1},
                      edges=[(0, 1), (1, 2)], max_iterations=1,
                      oracle=lambda d: EvaluationResult(1, sum(d.values()))).search(2)
        candidate, = self.first_selection(r)['candidates']
        self.assertEqual(candidate['stage_id'], 1)
        self.assertEqual(len(candidate['origin_edges']), 2)

    def test_no_edges_considers_all_stages(self):
        r = self.make(seed={0: 3, 1: 3}, oracle=lambda d: EvaluationResult(1, sum(d.values()))).search(2)
        self.assertEqual(r.dop_config, {0: 1, 1: 1})

    def test_coarse_failure_does_not_discard_small_steps(self):
        r = self.make({0: range(1, 9)}, {0: 8}, initial_step=8,
                      oracle=lambda d: EvaluationResult(16 / d[0], d[0])).search(2.3)
        self.assertEqual(r.dop_config, {0: 7})
        steps = [e['step'] for e in r.search_history if e['event'] == 'step_reduced']
        self.assertTrue(all(s in steps for s in [4, 2, 1]))
        accept_index = next(i for i, e in enumerate(r.search_history) if e['event'] == 'accepted')
        following = next(e for e in r.search_history[accept_index + 1:] if e['event'] == 'round')
        self.assertEqual(following['step'], 8)

    def test_sparse_domains_and_serial_stage(self):
        r = self.make({0: [1], 1: [8, 16, 32]}, {0: 1, 1: 32}, initial_step=3,
                      oracle=lambda d: EvaluationResult(1, sum(d.values()))).search(2)
        self.assertEqual(r.dop_config, {0: 1, 1: 8})
        for key in self.calls:
            d = dict(key)
            self.assertEqual(d[0], 1)
            self.assertIn(d[1], [8, 16, 32])

    def test_resource_illegal_configs_never_reach_predictor(self):
        r = self.make({0: range(1, 10)}, {0: 2}, feasible=lambda d: d[0] <= 4,
                      oracle=lambda d: EvaluationResult(10 / d[0], d[0])).search(1)
        self.assertTrue(all(dict(c)[0] <= 4 for c in self.calls))
        self.assertFalse(r.sla_feasible)
        self.assertEqual(r.dop_config, {0: 4})

    def test_global_cost_overrules_local_dop_saving(self):
        r = self.make({0: [1, 2, 3]}, {0: 3},
                      oracle=lambda d: EvaluationResult(1, 100 if d[0] == 3 else 200)).search(2)
        self.assertEqual(r.dop_config, {0: 3})
        self.assertFalse(any(e['event'] == 'accepted' for e in r.search_history))

    def test_cost_reduction_never_accepts_SLA_violation(self):
        r = self.make({0: range(1, 9)}, {0: 8},
                      oracle=lambda d: EvaluationResult(10 / d[0], d[0])).search(2)
        self.assertEqual(r.dop_config, {0: 5})
        for e in r.search_history:
            if e['event'] == 'accepted':
                self.assertEqual(e['mode'], REDUCTION)
                self.assertTrue(all(p['latency'] <= 2 for p in e['path']))

    def test_SLA_crossing_accepted_below_gain_threshold(self):
        r = self.make({0: [1, 2]}, {0: 1}, initial_step=1, latency_gain_threshold=0.5,
                      oracle=lambda d: EvaluationResult(100.5 if d[0] == 1 else 100, d[0])).search(100)
        self.assertTrue(r.sla_feasible)
        self.assertEqual(r.dop_config, {0: 2})

    def test_latency_tie_prefers_lower_cost_without_choosing_infeasible(self):
        def oracle(d):
            if d[0] == 2:
                return EvaluationResult(9, 100)
            if d[1] == 2:
                return EvaluationResult(9.001, 10)
            return EvaluationResult(10, 20)
        r = self.make({0: [1, 2], 1: [1, 2]}, initial_step=1,
                      max_iterations=1, oracle=oracle).search(9.5)
        self.assertEqual(r.dop_config, {0: 1, 1: 2})

    def test_lookahead_crosses_balanced_pipeline_plateau(self):
        r = self.make({0: [1, 2, 3], 1: [1, 2, 3]}, edges=[(0, 1)], initial_step=1).search(4)
        self.assertEqual(r.dop_config, {0: 2, 1: 2})
        first = next(e for e in r.search_history if e['event'] == 'accepted')
        self.assertEqual(len(first['path']), 2)
        previous = first['before']
        for step in first['path']:
            self.assertEqual(sum(previous[s] != step['dop'][s] for s in previous), 1)
            previous = step['dop']

    def test_disabled_lookahead_does_not_fake_feasibility(self):
        r = self.make({0: [1, 2], 1: [1, 2]}, edges=[(0, 1)], initial_step=1,
                      max_lookahead_depth=1).search(4)
        self.assertFalse(r.sla_feasible)
        self.assertTrue(r.search_converged)

    def test_configurable_lookahead_depth_three(self):
        r = self.make({s: [1, 2] for s in range(3)}, edges=[(0, 1), (1, 2)],
                      rates=lambda e, d: (1, 1), initial_step=1, max_lookahead_depth=3,
                      max_lookahead_candidates=50,
                      oracle=lambda d: EvaluationResult(9 / min(d.values()), sum(d.values()))).search(4.5)
        self.assertTrue(r.sla_feasible)
        first = next(e for e in r.search_history if e['event'] == 'accepted')
        self.assertEqual(len(first['path']), 3)

    def test_lookahead_layer_limit_counts_failed_predictions(self):
        def oracle(d):
            return EvaluationResult(100 if sum(d.values()) <= 4 else math.nan, sum(d.values()))
        r = self.make({s: range(1, 6) for s in range(3)}, edges=[(0, 1), (1, 2)],
                      rates=lambda e, d: (1, 1), initial_step=1, max_iterations=1,
                      max_lookahead_depth=4, max_lookahead_candidates=2, oracle=oracle).search(1)
        self.assertLessEqual(r.evaluation_count, 1 + 3 + 2)
        self.assertFalse(r.sla_feasible)
        self.assertTrue(all(len(e['candidates']) <= 2 for e in r.search_history if e['event'] == 'lookahead'))

    def test_evaluation_budget_preserves_feasible_partial_round(self):
        r = self.make({0: [1, 2], 1: [1, 2]}, initial_step=1, max_evaluations=2,
                      oracle=lambda d: EvaluationResult(10 - 6 * (d[0] - 1), sum(d.values()))).search(5)
        self.assertTrue(r.sla_feasible)
        self.assertFalse(r.search_converged)
        self.assertEqual(r.termination_reason, 'max_evaluations')
        self.assertEqual(r.evaluation_count, 2)
        self.assertEqual(r.dop_config, {0: 2, 1: 1})

    def test_budget_without_feasible_solution_returns_best_attempt(self):
        r = self.make({0: [1, 2, 3]}, initial_step=1, max_evaluations=2).search(1)
        self.assertFalse(r.sla_feasible)
        self.assertEqual(r.dop_config, {0: 2})
        self.assertEqual(r.termination_reason, 'max_evaluations')

    def test_iteration_limit_is_not_convergence(self):
        r = self.make({0: range(1, 9)}, initial_step=1, max_iterations=1).search(1)
        self.assertFalse(r.search_converged)
        self.assertEqual(r.termination_reason, 'max_iterations')
        self.assertEqual(r.dop_config, {0: 2})

    def test_successful_predictions_are_not_repeated(self):
        r = self.make({0: range(1, 9)}, {0: 8},
                      oracle=lambda d: EvaluationResult(16 / d[0], d[0])).search(2.3)
        self.assertEqual(len(self.calls), len(set(self.calls)))
        self.assertEqual(r.evaluation_count, len(self.calls))
        self.assertTrue(any(e['event'] == 'cache_hit' for e in r.search_history))

    def test_prediction_errors_cached_and_not_marked_converged(self):
        def oracle(d):
            return EvaluationResult(1, math.nan if d[0] == 1 else d[0])
        r = self.make({0: [1, 2, 3]}, {0: 3}, initial_step=2, oracle=oracle).search(2)
        self.assertEqual(r.dop_config, {0: 2})
        self.assertFalse(r.search_converged)
        self.assertEqual(Counter(self.calls)[((0, 1),)], 1)
        self.assertEqual(r.evaluation_count, 3)

    def test_invalid_initial_prediction_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'Invalid initial'):
            self.make({0: [1]}, oracle=lambda d: EvaluationResult(math.inf, 1)).search(1)

    def test_invalid_initial_reference_not_repaired(self):
        with self.assertRaisesRegex(ValueError, 'Invalid initial'):
            self.make({0: [1, 2]}, {0: 3}).search(1)
        self.assertEqual(self.calls, [])

    def test_rate_error_fallback_is_explicit(self):
        def rates(e, d):
            raise ValueError('unavailable edge rate')
        r = self.make(edges=[(0, 1)], rates=rates, initial_step=1,
                      oracle=lambda d: EvaluationResult(8 / d[0], sum(d.values()))).search(4)
        self.assertTrue(r.sla_feasible)
        self.assertFalse(r.search_converged)
        self.assertTrue(any('error' in edge for e in r.search_history if e['event'] == 'stage_selection'
                            for edge in e['edge_rates']))

    def test_bad_configuration_is_rejected(self):
        for opts in [dict(initial_step=0), dict(minimum_step=9), dict(step_reduction_factor=1),
                     dict(max_evaluations=0), dict(rate_match_tolerance=math.nan),
                     dict(max_lookahead_depth=True)]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                SearchConfig(**opts)
        with self.assertRaises(ValueError):
            self.make({0: []})
        with self.assertRaises(ValueError):
            self.make({0: [True]})
        with self.assertRaises(ValueError):
            self.make({0: [1]}, edges=[(0, 7)])

    def test_invalid_SLO_is_rejected(self):
        s = self.make({0: [1]})
        for slo in [0, -1, math.nan, math.inf, True]:
            with self.subTest(slo=slo), self.assertRaises(ValueError):
                s.search(slo)

    def test_results_and_history_are_consistent_and_reproducible(self):
        s = self.make({0: range(1, 9)}, {0: 8}, oracle=lambda d: EvaluationResult(10 / d[0], d[0]))
        a, b = s.search(2), s.search(2)
        self.assertEqual(a.dop_config, b.dop_config)
        self.assertEqual(a.search_history, b.search_history)
        self.assertEqual(a.evaluation_count, b.evaluation_count)
        end = a.search_history[-1]
        self.assertEqual(end['dop'], a.dop_config)
        self.assertEqual(end['cost'], a.predicted_cost)
        self.assertEqual(end['sla_feasible'], a.sla_feasible)
        a.dop_config[0] = 999
        self.assertNotEqual(s.search(2).dop_config[0], 999)

    def test_phase_switch_is_one_way(self):
        r = self.make(edges=[(0, 1)], rates=lambda e, d: (1, 1), initial_step=1).search(4)
        modes = [e['mode'] for e in r.search_history if e['event'] == 'mode']
        self.assertEqual(modes, [RECOVERY, REDUCTION])
        entered = False
        for e in r.search_history:
            entered = entered or e['mode'] == REDUCTION
            if entered:
                self.assertEqual(e['mode'], REDUCTION)

    def test_callback_mutation_does_not_change_configuration(self):
        def oracle(d):
            result = EvaluationResult(1, sum(d.values()))
            d.clear()
            return result
        def feasible(d):
            d.clear()
            return True
        r = self.make({0: [1, 2]}, {0: 2}, oracle=oracle, feasible=feasible).search(2)
        self.assertEqual(r.dop_config, {0: 1})


class PiperAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from core.thread_block import ThreadBlock
            import optimization.optimizer
        except ImportError as exc:
            raise unittest.SkipTest(f'Optional PIPER runtime dependencies unavailable: {exc}')
        cls.ThreadBlock = ThreadBlock

    def fixture(self):
        class Manager:
            def __deepcopy__(self, memo):
                raise AssertionError('ONNX manager must be shared read-only')
        manager = Manager()
        nodes = [SimpleNamespace(thread_id=0, parent_node=None, onnx_manager=manager),
                 SimpleNamespace(thread_id=1, parent_node=object(), onnx_manager=manager)]
        nodes[1].parent_node = nodes[0]
        for i, node in enumerate(nodes):
            node.plan_id = i
            node.operator_type = 'Vector Streaming LOCAL GATHER' if i == 0 else 'CStore Scan'
            node.materialized = False
            node.child_plans = [nodes[1]] if i == 0 else []
            node.pred_dop_exec_map = {1: 2} if i == 0 else {d: 16 / d for d in [2, 4, 8, 16]}
        blocks = {s: self.ThreadBlock(s, [nodes[s]]) for s in [0, 1]}
        blocks[0].child_thread_ids = {1}
        blocks[0].pred_dop_exec_time = {1: 2}
        blocks[1].pred_dop_exec_time = {d: 16 / d for d in [2, 4, 8, 16]}
        self.original = blocks
        self.graph_calls = []

        def evaluate(tb, ns, dop):
            self.assertIsNot(tb, blocks)
            self.assertIs(tb[1].nodes[0], ns[1])
            self.assertIs(ns[1].parent_node, ns[0])
            self.assertIs(ns[1].onnx_manager, manager)
            self.assertEqual(tb[1].optimal_dop, None)
            tb[1].optimal_dop = 999
            self.graph_calls.append(dop)
            return EvaluationResult(16 / dop[1], sum(dop.values()))

        return blocks, nodes, evaluate

    def test_uses_legacy_seed_and_adjacent_pipeline_rates(self):
        blocks, nodes, evaluate = self.fixture()
        def seed(tb, **kwargs):
            tb[0].optimal_dop, tb[1].optimal_dop = 1, 8
            tb[1].candidate_optimal_dops = [8]  # must NOT become a search bound
        with patch('optimization.optimizer.compute_optimal_dops_for_query', side_effect=seed) as legacy:
            s = CostAwareDOPPrediction.from_piper(
                blocks, nodes, stage_domains={0: [1], 1: [2, 4, 8, 16]},
                query_evaluator=evaluate, feasibility_checker=lambda d: sum(d.values()) <= 32,
                edge_work={(1, 0): 100})
            self.assertEqual(s.edges, ((1, 0),))
            self.assertEqual(s.edge_rates((1, 0), {0: 1, 1: 8}), (50, 50))
            r = s.search(4)
            self.assertEqual(legacy.call_count, 1)
        self.assertEqual(r.dop_config, {0: 1, 1: 4})
        self.assertEqual(blocks[1].optimal_dop, None)
        self.assertEqual(blocks[1].candidate_optimal_dops, [])

    def test_refuses_ambiguous_rate_units(self):
        blocks, nodes, evaluate = self.fixture()
        with self.assertRaisesRegex(ValueError, 'edge_work'):
            CostAwareDOPPrediction.from_piper(blocks, nodes, stage_domains={0: [1], 1: [2, 8]},
                query_evaluator=evaluate, feasibility_checker=lambda d: True)

    def test_serial_domain_is_required(self):
        blocks, nodes, evaluate = self.fixture()
        with self.assertRaisesRegex(ValueError, 'Serial stage'):
            CostAwareDOPPrediction.from_piper(blocks, nodes, stage_domains={0: [1, 8], 1: [2, 8]},
                query_evaluator=evaluate, feasibility_checker=lambda d: True,
                edge_work={(1, 0): 100})

    def test_bad_edge_work_rejected_and_custom_rates_supported(self):
        blocks, nodes, evaluate = self.fixture()
        for amount in [0, -1, math.inf, True]:
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                CostAwareDOPPrediction.from_piper(blocks, nodes, stage_domains={0: [1], 1: [2, 8]},
                    query_evaluator=evaluate, feasibility_checker=lambda d: True,
                    edge_work={(1, 0): amount})
        s = CostAwareDOPPrediction.from_piper(blocks, nodes, stage_domains={0: [1], 1: [2, 8]},
                query_evaluator=evaluate, feasibility_checker=lambda d: True,
                edge_rate_estimator=lambda e, d: (3, 7))
        self.assertEqual(s.edge_rates((1, 0), {0: 1, 1: 8}), (3, 7))


if __name__ == '__main__':
    unittest.main()
