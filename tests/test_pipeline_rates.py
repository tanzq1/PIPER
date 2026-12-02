import copy
import math
from types import SimpleNamespace as N
import unittest

from optimization.pipeline_rates import PipelineEdgeRates


def fixture():
    def node(pid, stage, own, name='Project', breaker=False, children=()):
        n=N(plan_id=pid, thread_id=stage, operator_type=name, materialized=breaker,
            child_plans=list(children), parent_node=None, pred_dop_exec_map={})
        for ch in children:
            ch.parent_node=n
        for d in [1, 2, 8]:
            n.pred_dop_exec_map[d]=own/d+sum(ch.pred_dop_exec_map[d] for ch in children if ch.thread_id==stage)
        return n
    scan=node(1,1,12,'CStore Scan')
    sort=node(2,1,4,'Vector Sort',True,[scan])
    project=node(3,1,2,children=[sort])
    stream=node(4,0,3,'Vector Streaming LOCAL REDISTRIBUTE',children=[project])
    other_scan=node(5,2,500,'CStore Scan')
    other_stream=node(6,0,100,'Vector Streaming BROADCAST',children=[other_scan])
    join=node(7,0,5,'Vector Hash Join',True,[stream,other_stream])
    top=node(8,0,1000,children=[join])
    blocks={0:N(nodes=[stream,other_stream,join,top], child_thread_ids={1,2},pred_dop_exec_time=top.pred_dop_exec_map),
            1:N(nodes=[scan,sort,project],child_thread_ids=set(),pred_dop_exec_time=project.pred_dop_exec_map),
            2:N(nodes=[other_scan],child_thread_ids=set(),pred_dop_exec_time=other_scan.pred_dop_exec_map)}
    return blocks,{n.plan_id:n for b in blocks.values() for n in b.nodes}


class PipelineRatesTests(unittest.TestCase):
    def test_excludes_sibling_and_breaker_other_side(self):
        blocks,_=fixture()
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        a=r.describe({0:1,1:1,2:1})[0]
        self.assertEqual([n['plan_id'] for n in a['producer_nodes']],[3,2])
        self.assertEqual([n['plan_id'] for n in a['consumer_nodes']],[4,7])
        self.assertEqual(r.durations((1,0),{0:1,1:1,2:1}),(6,8))
        self.assertEqual(r((1,0),{0:1,1:1,2:1}),(20,15))
        self.assertNotEqual(a['producer_pipeline_ms'],a['producer_stage_ms'])
        self.assertNotEqual(a['consumer_pipeline_ms'],a['consumer_stage_ms'])

    def test_uses_each_stage_dop_and_not_cumulative_node_times(self):
        blocks,_=fixture()
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        self.assertEqual(r.durations((1,0),{0:2,1:8,2:1}),(.75,4))

    def test_predictions_and_topology_are_not_mutated(self):
        blocks,nodes=fixture()
        before={k:dict(n.pred_dop_exec_map) for k,n in nodes.items()}
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        for d in [1,2,8]:r((1,0),{0:d,1:d,2:d})
        self.assertEqual(before,{k:n.pred_dop_exec_map for k,n in nodes.items()})

    def test_real_cardinality_and_runtime_poison_have_no_effect(self):
        blocks,nodes=fixture()
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        before=r((1,0),{0:2,1:8,2:1})
        for n in nodes.values():
            n.execution_time=n.actual_rows=n.build_time=n.send_time=math.nan
            n.true_dop_exec_map={1:1e99}
        fresh=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        self.assertEqual(before,fresh((1,0),{0:2,1:8,2:1}))

    def test_missing_prediction_is_error(self):
        blocks,nodes=fixture()
        del nodes[2].pred_dop_exec_map[8]
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        with self.assertRaisesRegex(ValueError,'Missing operator prediction'):
            r((1,0),{0:1,1:8,2:1})

    def test_missing_or_nonstream_topology_is_error(self):
        blocks,nodes=fixture()
        nodes[4].operator_type='Project'
        with self.assertRaisesRegex(ValueError,'Stream boundary'):
            PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})

    def test_invalid_own_prediction_is_error(self):
        blocks,nodes=fixture()
        nodes[3].pred_dop_exec_map[1]=1
        r=PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})
        with self.assertRaisesRegex(ValueError,'Invalid own'):
            r((1,0),{0:1,1:1,2:1})

    def test_bad_volume_and_duplicate_exchange_rejected(self):
        for v in [0,-1,True,math.nan]:
            blocks,_=fixture()
            with self.assertRaises(ValueError):PipelineEdgeRates(blocks,{(1,0):v,(2,0):120})
        blocks,nodes=fixture()
        blocks[0].nodes.append(nodes[4])
        with self.assertRaisesRegex(ValueError,'Multiple Stream'):
            PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})

    def test_cycle_is_rejected(self):
        blocks,nodes=fixture()
        nodes[3].child_plans=[nodes[3]]
        with self.assertRaisesRegex(ValueError,'Cycle'):
            PipelineEdgeRates(blocks,{(1,0):120,(2,0):120})


if __name__=='__main__':unittest.main()
