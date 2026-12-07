"""Reproducible CPU benchmarks. External classifier not included in timing.

python -m scripts.benchmark_fast --out performance.json
"""
import argparse,json,statistics,platform,sys,time
from pathlib import Path
import numpy as np
from bayesguard.fast import Config,Priors,FastBayesianTemporalGuard

METHODS=['quadrature','adf','variational','laplace','unscented','moments','sampling','exact']

def events(n,seed=334):
    rng=np.random.default_rng(seed)
    # Fixed transition and emission parameters, not sampled from fitted priors.
    truth=np.array([.12,.10,.76,.16,.87])
    s=int(rng.random()<truth[0])
    out=[]
    for t in range(n):
        if t:s=int(rng.random() < truth[2 if s else 1])
        z=int(rng.random() < truth[4 if s else 3])
        denied=bool((t%3)!=2)
        out.append((z,denied))
    return out

def evaluate(length,mode,order=3,samples=2048,repeats=3):
    measured=[];result=None
    for k in range(repeats):
        g=FastBayesianTemporalGuard(config=Config(method=mode,quadrature_order=order,samples=samples))
        for z,denied in events(length):
            p=g.check(z,denied)
            r=g.commit(z,denied)
            measured.append((p.elapsed_ms,r.elapsed_ms))
        result=r
    preview=[x[0] for x in measured]
    commit=[x[1] for x in measured]
    def metrics(a):
        return dict(median_ms=round(statistics.median(a),4),p95_ms=round(float(np.percentile(a,95)),4),max_ms=round(max(a),4))
    return dict(t=length,method=mode,quadrature_order=order if mode=='quadrature' else None,
        preview=metrics(preview),commit=metrics(commit),risk_mean=round(result.turn_mean,8),
        risk_var=round(result.epistemic_variance,8) if result.epistemic_variance is not None else None,
        upper_credible=round(result.upper_credible,8) if result.upper_credible is not None else None,
        action=result.action,weight_ess=result.diagnostics.get('weight_ess'),
        note='Full pass per turn and classifier EXCLUDED')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='performance.json')
    ap.add_argument('--repeats',type=int,default=3)
    args=ap.parse_args()
    start=time.perf_counter()
    results=[];baseline={}
    print('START_CPU_BENCHMARK',platform.python_version(),flush=True)
    for length in [8,32,64]:
        modes=[('quadrature',3),('quadrature',5),('quadrature',7),
             ('adf',3),('variational',3),('laplace',3),('unscented',3),
             ('moments',3),('sampling',3)]
        if length==8:modes.append(('exact',3))
        for method,order in modes:
            r=evaluate(length,method,order,samples=4096,repeats=args.repeats)
            results.append(r)
            if method=='quadrature' and order==7:
                baseline[length]=r
            print('ROW',json.dumps(r),flush=True)
    for r in results:
        ref=baseline[r['t']]
        r['abs_mean_error_vs_quadrature_order7']=round(abs(r['risk_mean']-ref['risk_mean']),8)
        r['abs_variance_error_vs_quadrature_order7']=(round(abs(r['risk_var']-ref['risk_var']),8)
               if r['risk_var'] is not None else None)
    obj={'task':'fixed Bayesian binary-emission latent-HMM + G(no unauthorized unsafe disclosure)',
        'dataset':'synthetic generated events; NOT classifier inference or production safety evidence',
        'platform':platform.platform(),'python':sys.version.split()[0],
        'numpy':np.__version__, 'seed':334,
        'repeats':args.repeats,'n_parameters':5,'timing_scope':'Python CPU inference including check+commit calls individually; no pretrained text classifier',
        'reference':'order-7 prior-quantile quadrature is approximate, not exact for long traces',
        'elapsed_wall_seconds':round(time.perf_counter()-start,2),'rows':results}
    Path(args.out).write_text(json.dumps(obj,indent=2)+'\n')
    print('BENCHMARK_SUMMARY',json.dumps({'elapsed_s':obj['elapsed_wall_seconds'],'count':len(results),
          'out':args.out}),flush=True)

if __name__=='__main__':main()
