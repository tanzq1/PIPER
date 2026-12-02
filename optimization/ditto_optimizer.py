"""Ditto DoP/time-model adaptation, upstream Apache-2.0, commit352b95b.

Ported equations: include/scheduler.hpp TimeModel and DistributeParallelismByCost.
OpenGauss executes and places stages; cloud grouping/placement is not reproduced.
"""
import math
from statistics import median

COMPONENTS=('pre','read1','read2','compute','write')

def fit_inverse(points):
    """Upstream OLS y=a/d+b; generalized from four to N profiling degrees."""
    x=[1./d for d,y in points];y=[y for d,y in points];n=len(x)
    if len(set(x))==1:return 0.,sum(y)/n
    denominator=n*sum(v*v for v in x)-sum(x)**2
    a=(n*sum(u*v for u,v in zip(x,y))-sum(x)*sum(y))/denominator
    return a,(sum(y)-a*sum(x))/n

def stage_models(query):
    out={}
    for stage in query['groups']:
        bydegree={}
        for sample in query['samples']:
            r=sample['stages'].get(stage)
            if r:bydegree.setdefault(r['dop'],[]).append(r)
        assert bydegree,('missing profiling stage',stage)
        serial=query['serial'][stage]
        assert serial or len(bydegree)>=2,('insufficient profile degrees',stage)
        aggregated={d:{k:median(r['components_ms'][k] for r in rs) for k in COMPONENTS}
                    for d,rs in bydegree.items()}
        coeff={k:fit_inverse([(d,v[k]) for d,v in aggregated.items()]) for k in COMPONENTS}
        # SetWeights, SingleStageGroup/RCW: abs(read1.a+read2.a+compute.a+write.a).
        time_weight=abs(sum(coeff[k][0] for k in COMPONENTS if k!='pre'))
        # User requested time/DoP only: replace all memory resource factors by1.
        weight=time_weight+abs(coeff['pre'][0])
        out[stage]=dict(serial=serial,coefficients=coeff,
                        cost_weight=weight,profile_dops=sorted(bydegree),
                        profile_runs=sum(len(v) for v in bydegree.values()))
    return out

def cost_ratio(models,slots=192,minimum=8,maximum=128):
    """Native square-root cost ratio, fixed -2 serial reserve, then engine repair."""
    parallel=[s for s,v in models.items() if not v['serial']]
    budget=slots-2
    assert len(parallel)*minimum<=budget
    weights={s:math.sqrt(models[s]['cost_weight']) for s in parallel}
    total=sum(weights.values())
    if parallel and total==0:
        raise ValueError('All time coefficients are zero: DoP ratio is undefined')
    ratios={s:weights[s]/total for s in parallel}
    raw={s:(1 if v['serial'] else max(1,int(budget*ratios[s]))) for s,v in models.items()}
    allocation={s:(1 if v['serial'] else min(maximum,max(minimum,raw[s]))) for s,v in models.items()}
    # Replace S3 input-chunk divisibility with openGauss legal stage degrees.
    # Only repair a budget overflow introduced by the minimum degree floor.
    while sum(allocation[s] for s in parallel)>budget:
        choices=[s for s in parallel if allocation[s]>minimum]
        assert choices
        s=min(choices,key=lambda s:((allocation[s]-1-budget*ratios[s])**2-
                                  (allocation[s]-budget*ratios[s])**2,s))
        allocation[s]-=1
    return dict(ratios=ratios,native_integer_dops=raw,dops=allocation,
                parallel_budget=budget,fixed_serial_reserve=2,slots=slots)

def predict(models,dops,groups,reference):
    byid={int(r['plan_id']):r for r in reference}
    membership={p:s for s,ps in groups.items() for p in ps}
    children={s:set() for s in groups}
    for p,r in byid.items():
        for c in r['child_plan'].split(','):
            if c and membership[p]!=membership[int(c)]:children[membership[p]].add(membership[int(c)])
    times={}
    for s,m in models.items():
        d=dops[s];c=m['coefficients']
        pre=c['pre'][0]/d+c['pre'][1]
        rcw=sum(c[k][0]/d+c[k][1] for k in COMPONENTS if k!='pre')
        times[s]=abs(pre)+abs(rcw)  # ElasticNimble, per-stage RCW/Pre.
    memo={}
    def finish(s):
        if s not in memo:memo[s]=times[s]+max((finish(c) for c in children[s]),default=0.)
        return memo[s]
    latency=max(finish(s) for s in groups)
    return dict(stage_times_ms=times,query_latency_ms=latency,
                unified_predicted_cost_usd=sum(dops.values())*latency/1000)

def minimize_cost(models,groups,reference,maximum_slots=192):
    """Sweep the native ratio's scalar budget for the shared DOP-second objective.

    This budget sweep adapts the original fixed-budget/memory-cost algorithm;
    it is not claimed to be the cloud scheduler or an exhaustive stage search.
    """
    n=sum(not m['serial'] for m in models.values());candidates=[];seen=set()
    for slots in range(8*n+2,maximum_slots+1) if n else [2]:
        allocation=cost_ratio(models,slots=slots)
        key=tuple(sorted(allocation['dops'].items()))
        if key in seen:continue
        seen.add(key)
        pred=predict(models,allocation['dops'],groups,reference)
        candidates.append(dict(**allocation,**pred))
    assert candidates
    best=min(candidates,key=lambda x:(x['unified_predicted_cost_usd'],x['query_latency_ms'],tuple(sorted(x['dops'].items()))))
    return best,candidates
