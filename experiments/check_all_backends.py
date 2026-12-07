"""Smoke test all seven continuous-score inference backends on the same four
held-out agentic RAG episodes with SYNTHETIC continuous observation noise.
This is NOT a statistically powered method comparison. See full pilot results.
"""
import json,time
from pathlib import Path
import numpy as np
from bayesguard import ContinuousBayesianLTLfGuard,ContinuousPriors,BetaScoreLikelihood
from bayesguard.fast import Config
from experiments.run_agentic_rag import load,derive_priors

def main():
    rows=load();train=[r for r in rows if r['idx']%100<34];test=[r for r in rows if r['idx']%100>=34]
    priors,_=derive_priors(train)
    chosen=([r for r in test if 'b' in r['events']][:2]
           +[r for r in test if 'b' not in r['events'] and 'z' not in r['events']][:2])
    methods=['quadrature','sampling','unscented','laplace','adf','variational','moments']
    rng=np.random.default_rng(995)
    scores=[]
    for r in chosen:
        truth=[int(c in 'bzu') for c in r['events']]
        scores.append([float(rng.beta(14*(.8 if y else .2),14*(.2 if y else .8))) for y in truth])
    out={}
    for method in methods:
        t=time.perf_counter();rks=[];errors=[]
        for values in scores:
            try:
                g=ContinuousBayesianLTLfGuard('G(!unsafe)',priors=priors,
                    config=Config(method=method,quadrature_order=3,samples=96,approximate_quadrature_order=3),
                    emission=BetaScoreLikelihood(kappa_safe=14,kappa_unsafe=14))
                for x in values:v=g.commit(x,{})
                rks.append(float(v.mean_risk))
            except Exception as exc:errors.append(repr(exc))
        out[method]={'episodes':len(scores),'completed':len(rks),'risks':rks,'errors':errors,
                     'elapsed_s':time.perf_counter()-t}
        print('BACKEND',method,'completed',len(rks),'sec',round(out[method]['elapsed_s'],3),flush=True)
    path=Path(__file__).resolve().parent.parent/'results'/'backend_smoke.json'
    path.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
