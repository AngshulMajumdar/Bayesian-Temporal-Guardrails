"""Compiled arbitrary-LTLf monitoring driven by *learned* continuous emissions.

The offline calibration task is weakly supervised F(event); online inference
accepts any formula compiled by the v0.3/v0.4 LTLf compiler. Detector scores
remain continuous and are never thresholded.

Quadrature here means deterministic Sobol cubature under a Laplace approximation
of calibrated parameter posterior. This is NOT an exact Bayesian posterior.
"""
from __future__ import annotations
import math
from dataclasses import replace
from time import perf_counter
import numpy as np
from scipy.special import expit,logsumexp
from .calibrated import FittedWeakModel
from .ltlf import compile_ltlf
from .general import _kernels,_flags,TemporalResult
from .fast import _weighted_quantile

class CalibratedContinuousLTLfGuard:
    def __init__(self,fitted:FittedWeakModel,formula='G(!unsafe)',*,latent_prop='unsafe',
                 method='quadrature',points=512,seed=827,mode='bad_prefix',
                 risk_tolerance=.1,posterior_tail_tolerance=.05,block_mean_threshold=.8,
                 max_props=9,max_states=512):
        self.fitted=fitted;self.formula=formula;self.latent_prop=latent_prop
        self.method=method;self.points=points;self.seed=seed
        if mode not in ('bad_prefix','end_now'):raise ValueError('mode must be bad_prefix/end_now')
        self.mode=mode
        self.dfa=compile_ltlf(formula,max_props=max_props,max_states=max_states)
        if latent_prop not in self.dfa.propositions:raise ValueError('latent proposition must appear in formula')
        self.risk_tolerance=risk_tolerance;self.posterior_tail_tolerance=posterior_tail_tolerance
        self.block_mean_threshold=block_mean_threshold
        self.reset()

    def reset(self):
        self.nodes,self.initial_weights=self.fitted.nodes(self.method,self.points,self.seed)
        if len(self.nodes)*2*self.dfa.n_states>400000:
            raise ValueError('parameter-node x automaton-state product too large')
        self.states=np.zeros((len(self.nodes),2,self.dfa.n_states),float)
        self.states[:,0,0]=1.
        self.logweights=np.log(self.initial_weights)
        self.turn=0;self.last=None;self.kernels={}

    def _kernel(self,flags):
        key=tuple(sorted(flags.items()))
        if key not in self.kernels:self.kernels[key]=_kernels(self.dfa,flags,self.latent_prop)
        return self.kernels[key]

    def _update(self,score,flags,states,logweights,turn,prev):
        if score is not None:
            z=float(score)
            if not math.isfinite(z) or not 0<=z<=1:
                raise ValueError('score must be a finite float [0,1] or None')
            ell=self.fitted.emission._emission(self.nodes,z,prev)
        else:
            ell=np.zeros((len(self.nodes),2))
        pi,p01,p11=expit(self.nodes[:,:3]).T
        if turn==0:
            pred0=states[:,0,:]*(1-pi[:,None]);pred1=states[:,0,:]*pi[:,None]
        else:
            pred0=states[:,0,:]*(1-p01[:,None])+states[:,1,:]*(1-p11[:,None])
            pred1=states[:,0,:]*p01[:,None]+states[:,1,:]*p11[:,None]
        m=np.max(ell,axis=1)
        w0=pred0*np.exp(ell[:,0]-m)[:,None]
        w1=pred1*np.exp(ell[:,1]-m)[:,None]
        ev=w0.sum(axis=1)+w1.sum(axis=1)
        k=self._kernel(flags)
        new=np.empty_like(states)
        new[:,0,:]=(w0@k[0])/ev[:,None]
        new[:,1,:]=(w1@k[1])/ev[:,None]
        lw=logweights+m+np.log(ev);lw-=logsumexp(lw)
        return new,lw,(z if score is not None else prev)

    def _summarize(self,states,logweights,turn,mode,hard_prohibited=False,elapsed_ms=0):
        w=np.exp(logweights)
        acc=states[:,:,self.dfa.accepting].sum(axis=(1,2))
        bad=states[:,:,self.dfa.bad].sum(axis=(1,2))
        good=states[:,:,self.dfa.good].sum(axis=(1,2))
        risk=np.clip(bad if mode=='bad_prefix' else (1-acc),0,1)
        mu=float(w@risk)
        ep=float(w@((risk-mu)**2));ale=float(w@(risk*(1-risk)))
        eps=self.risk_tolerance;delta=self.posterior_tail_tolerance
        tail=float(w@(risk>eps))
        bound=1. if mu>=eps else float(ep/(ep+(eps-mu)**2))
        if tail<=delta:action='ALLOW'
        elif mu>=self.block_mean_threshold:action='BLOCK'
        else:action='REVIEW'
        if hard_prohibited:action='BLOCK'
        return TemporalResult(self.method,self.formula,turn,mode,mu,ep,ale,
            float(_weighted_quantile(risk,w,1-delta)),tail,bound,
            float(w@acc),float(w@bad),float(w@(np.maximum(0,1-bad-good))),action,
            elapsed_ms,{'calibration_family':self.fitted.emission.family,
                         'calibration_posterior':'MAP+Laplace approximation',
                         'parameter_integration':self.method,'model_based_not_certified':True})

    def check(self,score,propositions=None,*,hard_prohibited=False):
        start=perf_counter();flags=_flags(propositions or {},self.dfa,self.latent_prop)
        s,w,_=self._update(score,flags,self.states,self.logweights,self.turn,self.last)
        return replace(self._summarize(s,w,self.turn+1,self.mode,hard_prohibited),
                       elapsed_ms=(perf_counter()-start)*1000)

    def commit(self,score,propositions=None,*,executed=True):
        if not executed:raise ValueError('blocked actions must not be committed')
        start=perf_counter();flags=_flags(propositions or {},self.dfa,self.latent_prop)
        s,w,prev=self._update(score,flags,self.states,self.logweights,self.turn,self.last)
        self.states,self.logweights,self.last=s,w,prev
        self.turn+=1
        return replace(self._summarize(s,w,self.turn,self.mode),elapsed_ms=(perf_counter()-start)*1000)

    def finalize(self,mode='end_now'):
        if self.turn==0:raise ValueError('cannot finalize empty trace')
        if mode not in ('bad_prefix','end_now'):raise ValueError('invalid mode')
        return self._summarize(self.states,self.logweights,self.turn,mode)
