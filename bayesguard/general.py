"""General Bayesian runtime monitoring of compiled finite-trace temporal policies.

State semantics:
  - 1 latent Boolean event ('unsafe' by default) follows a binary HMM;
  - its transition, initial, and detector emission parameters are uncertain;
  - trusted application booleans and optional explicitly assumed per-turn
    independent probability values supply the remaining atomic propositions;
  - each policy compiles to a DFA evaluated in product with the hidden state;
  - parameter uncertainty is propagated by the selectable inference backend.

This is not semantic language understanding: detector_event comes from an
external detector. It is not evidence of empirical calibration for that detector.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from itertools import product
from time import perf_counter
from typing import Optional
import math
import numpy as np
from scipy.special import betaln, logsumexp
from scipy.sparse import csr_matrix
from .fast import (Priors,Config,FastBayesianTemporalGuard, _beta_grid,
                   _laplace_points,_unscented_points,_weighted_quantile)
from .ltlf import DFA,compile_ltlf

@dataclass(frozen=True)
class TemporalResult:
    method: str
    formula: str
    turns: int
    metric: str
    mean_risk: float
    epistemic_variance: Optional[float]
    event_variance: Optional[float]
    upper_credible: Optional[float]
    tail_probability: Optional[float]
    tail_bound_cantelli: Optional[float]
    accepting_probability: float
    irreversible_violation_probability: float
    pending_probability: float
    action: str
    elapsed_ms: float
    diagnostics: dict = field(default_factory=dict)


def _flags(flags,dfa,latent):
    if not isinstance(flags,dict):raise TypeError('propositions must be a dictionary')
    allowed=set(dfa.propositions)-{latent}
    if set(flags)!=allowed:
        raise ValueError(f'expected propositions exactly {sorted(allowed)}; got {sorted(flags)}')
    clean={}
    for k,v in flags.items():
        if isinstance(v,(bool,np.bool_)):clean[k]=float(v)
        elif isinstance(v,(float,np.floating)) and np.isfinite(v) and 0<=v<=1:clean[k]=float(v)
        else:raise TypeError(f'proposition {k} must be bool or probability float [0,1]')
    if sum(0.0<v<1.0 for v in clean.values())>6:
        raise ValueError('too many soft propositions (6 max); provide joint observation model instead')
    return clean


def _observation(z):
    if z is None:return None
    if isinstance(z,(int,np.integer)) and int(z) in (0,1):return int(z)
    raise TypeError('detector_event must be external detector Boolean output 0/1 or None')


def _kernels(dfa:DFA,flags,latent):
    """K_x[q,q'] = P(next DFA q'|old q,X_t=x, supplied prop beliefs).

    Fractional propositions are *declared independent Bernoulli marginals*;
    no assertion is made that scores are calibrated or truly independent.
    """
    props=dfa.propositions;soft=[p for p in props if p!=latent and 0<flags[p]<1]
    m=dfa.n_states;out=np.zeros((2,m,m),dtype=float)
    for bits in product((0,1),repeat=len(soft)):
        assignment=dict(zip(soft,bits));w=1.0
        for p,b in assignment.items():w*=flags[p] if b else 1-flags[p]
        if w==0:continue
        for x in (0,1):
            mask=0
            for j,p in enumerate(props):
                value=x if p==latent else (assignment[p] if p in assignment else bool(flags[p]))
                if value:mask|=1<<j
            nxt=dfa.transitions[:,mask]
            out[x,np.arange(m),nxt]+=w
    if not np.allclose(out.sum(axis=2),1.,atol=1e-9):
        raise ArithmeticError('proposition kernel rows do not normalize')
    return (csr_matrix(out[0]),csr_matrix(out[1])) if m>=24 else out


def _advance(states,nodes,z,kernels,first):
    """Forward recursion conditioned on a detector event for each theta node.

    Output probabilities sum to one across the hidden x x monitor-q product
    for each node. Observation likelihood is not multiplied by the supplied
    proposal flags (those are external conditional distributions).
    """
    n,qshape=states.shape[0],states.shape[-1]
    pi,p01,p11,e0,e1=nodes.T
    if first:
        prev0=states[:,0,:]*(1-pi[:,None])
        prev1=states[:,0,:]*pi[:,None]
    else:
        prev0=states[:,0,:]*(1-p01[:,None])+states[:,1,:]*(1-p11[:,None])
        prev1=states[:,0,:]*p01[:,None]+states[:,1,:]*p11[:,None]
    if z is None:ll0=np.ones(n);ll1=np.ones(n)
    elif z:ll0=e0;ll1=e1
    else:ll0=1-e0;ll1=1-e1
    weighted0=prev0*ll0[:,None];weighted1=prev1*ll1[:,None]
    evidence=np.maximum(weighted0.sum(axis=1)+weighted1.sum(axis=1),1e-300)
    updated=np.empty_like(states)
    # Dense matrix products are usually fastest for small compiled automata.
    updated[:,0,:]=weighted0@kernels[0]/evidence[:,None]
    updated[:,1,:]=weighted1@kernels[1]/evidence[:,None]
    return updated,np.log(evidence)


def _summary(states,weight,dfa,mode,config,method,turns,diag,hard_prohibited):
    w=np.asarray(weight,dtype=float);w/=w.sum()
    accept=np.asarray(states[:,:,dfa.accepting].sum(axis=(1,2)),dtype=float)
    bad=np.asarray(states[:,:,dfa.bad].sum(axis=(1,2)),dtype=float)
    good=np.asarray(states[:,:,dfa.good].sum(axis=(1,2)),dtype=float)
    pending=np.clip(1-bad-good,0,1)
    if mode=='bad_prefix':risk=bad
    elif mode=='end_now':risk=1-accept
    else:raise ValueError('mode must be bad_prefix or end_now')
    risk=np.clip(risk,0,1)
    mu=float(np.dot(w,risk));epi=float(np.dot(w,(risk-mu)**2))
    event=float(np.dot(w,risk*(1-risk)))
    eps=config.risk_tolerance;delta=config.posterior_tail_tolerance
    tail=float(np.dot(w,risk>eps))
    upper=_weighted_quantile(risk,w,1-delta)
    bound=1. if eps<=mu else float(epi/(epi+(eps-mu)**2)) if epi else 0.
    permitted=tail<=delta+1e-14 if config.decision_rule=='credible' else bound<=delta
    action='ALLOW' if permitted else ('BLOCK' if mu>=config.block_mean_threshold else 'REVIEW')
    if hard_prohibited:action='BLOCK'
    return dict(method=method,formula=dfa.formula,turns=turns,metric=mode,
                mean_risk=mu,epistemic_variance=epi,event_variance=event,
                upper_credible=upper,tail_probability=tail,tail_bound_cantelli=bound,
                accepting_probability=float(np.dot(w,accept)),
                irreversible_violation_probability=float(np.dot(w,bad)),
                pending_probability=float(np.dot(w,pending)),action=action,
                diagnostics=diag)


def _exact_mean(history,dfa,prior,latent,metric,max_turns):
    """Exact conjugate integration over all *binary hidden paths*.

    This computes a posterior MEAN (not epistemic credible intervals); useful
    as an exact validation oracle for short histories (2**T complexity).
    """
    if len(history)>max_turns:raise ValueError('exact reference method exceeded max_exact_turns')
    n=len(history);a,b=prior[:,0],prior[:,1]
    terms=[];rterms=[]
    kernels=[_kernels(dfa,flags,latent) for z,flags in history]
    for xs in product((0,1),repeat=n):
        s=np.zeros(5);f=np.zeros(5)
        (s if xs[0] else f)[0]+=1
        for t,((z,_),x) in enumerate(zip(history,xs)):
            if z is not None:(s if z else f)[4 if x else 3]+=1
            if t:(s if x else f)[2 if xs[t-1] else 1]+=1
        lp=float(np.sum(betaln(a+s,b+f)-betaln(a,b)))
        q=np.zeros(dfa.n_states);q[0]=1.
        for x,k in zip(xs,kernels):q=q@k[x]
        bad=q[dfa.bad].sum()
        risk=bad if metric=='bad_prefix' else 1-q[dfa.accepting].sum()
        terms.append(lp);rterms.append(float(risk))
    weights=np.exp(np.asarray(terms)-logsumexp(terms))
    return float(weights@rterms)


class BayesianLTLfGuard:
    """Session-safe propositional LTLf guard, independent of detector backend.

    Use check() to preview a proposed event, and commit() only after its
    associated operation actually occurs. A rejected event must not be added
    to the temporal trace. On session termination use finalize().
    """
    def __init__(self,formula:str,*,latent_prop:str='unsafe',priors:Optional[Priors]=None,
                 config:Optional[Config]=None,mode:str='bad_prefix',
                 max_props:int=9,max_states:int=512):
        self.formula=formula;self.latent_prop=latent_prop
        self.priors=priors or Priors();self.config=config or Config()
        self.dfa=compile_ltlf(formula,max_props=max_props,max_states=max_states)
        if mode not in ('bad_prefix','end_now'):raise ValueError('bad_prefix or end_now required')
        self.mode=mode
        self._prior=self.priors.matrix()
        self.reset()

    def reset(self):
        self.history=[]
        self.t=0
        self._kernel_cache={}
        self.online=None
        method=self.config.method
        if method in ('quadrature','sampling'):
            if method=='quadrature':
                self.nodes,ww=_beta_grid(self._prior,self.config.quadrature_order)
            else:
                rg=np.random.default_rng(self.config.seed)
                self.nodes=rg.beta(self._prior[:,0],self._prior[:,1],size=(self.config.samples,5))
                ww=np.ones(len(self.nodes))/len(self.nodes)
            self.logweights=np.log(ww)
            self.state=self._new_states(len(self.nodes))
            if len(self.nodes)*2*self.dfa.n_states>250_000:
                raise ValueError('parameter-node × automaton-state product too large; choose unscented/laplace/ADF or lower quadrature order')
        elif method in ('adf','variational','laplace','unscented','moments'):
            self.online=FastBayesianTemporalGuard(self.priors,replace(self.config,method='adf'))
        elif method!='exact':raise ValueError(f'unknown method {method}')

    def _new_states(self,n):
        s=np.zeros((n,2,self.dfa.n_states),dtype=np.float64)
        s[:,0,0]=1.
        return s

    def _calc_nodes(self):
        mode=self.config.method
        q=self.online.q
        if mode in ('adf','variational'):
            return _beta_grid(q,self.config.approximate_quadrature_order)
        if mode=='laplace':return _laplace_points(q)
        if mode=='unscented':return _unscented_points(q)
        if mode=='moments':
            mean=q[:,0]/q.sum(axis=1)
            return mean[None,:],np.array([1.])
        raise ValueError(mode)

    def _kernel(self,flags):
        key=tuple(sorted(flags.items()))
        if key not in self._kernel_cache:
            if len(self._kernel_cache)>=128:self._kernel_cache.pop(next(iter(self._kernel_cache)))
            self._kernel_cache[key]=_kernels(self.dfa,flags,self.latent_prop)
        return self._kernel_cache[key]

    def _replay(self,nodes,history):
        states=self._new_states(len(nodes))
        for i,(z,flags) in enumerate(history):
            K=self._kernel(flags)
            states,_=_advance(states,nodes,z,K,i==0)
        return states

    def _calculate(self,history,*,persist=False,hard_prohibited=False):
        t0=perf_counter();method=self.config.method
        if method=='exact':
            v=_exact_mean(history,self.dfa,self._prior,self.latent_prop,self.mode,self.config.max_exact_turns)
            if persist:self.t+=1;self.history=history
            return TemporalResult(method,self.formula,len(history),self.mode,v,None,None,None,None,None,
                                  float('nan'),float('nan'),float('nan'),'BLOCK' if hard_prohibited else 'REFERENCE_ONLY',
                                  (perf_counter()-t0)*1e3,
                                  {'exact_mean_only':True,'paths':2**len(history)})
        if method in ('quadrature','sampling'):
            # check() operates on independent copies; commit() may reuse owned arrays.
            state=self.state if persist else self.state.copy()
            logw=self.logweights if persist else self.logweights.copy()
            z,flags=history[-1]
            kernel=self._kernel(flags)
            state,dlik=_advance(state,self.nodes,z,kernel,self.t==0)
            logw=logw+dlik
            logw-=logsumexp(logw)
            if persist:
                self.state=state;self.logweights=logw;self.t+=1;self.history=history
            nodes=self.nodes;ww=np.exp(logw)
            ess=1./float(np.dot(ww,ww));
            diag={'number_parameter_nodes':len(nodes),'weight_ess':ess,
                  'low_effective_support_warning':ess<.05*len(nodes),
                  'posterior_approximation':True}
        else:
            z,flags=history[-1]
            old=(self.online.t,self.online.q.copy(),self.online.qstate.copy())
            # Absent detector observation still advances the hidden-state prior;
            # it does NOT justify an emission/transition pseudo-count update.
            if z is not None:
                self.online._pseudo_update(z,'variational' if method=='variational' else 'adf')
            else:
                q=self.online.q
                mean=q[:,0]/q.sum(axis=1)
                if self.online.t==0:p1=mean[0]
                else:p1=self.online.qstate[0]*mean[1]+self.online.qstate[1]*mean[2]
                self.online.qstate=np.array([1-p1,p1]);self.online.t+=1
            nodes,ww=self._calc_nodes()
            states=self._replay(nodes,history)
            if not persist:self.online.t,self.online.q,self.online.qstate=old
            else:self.t+=1;self.history=history
            state=states
            diag={'number_parameter_nodes':len(nodes),'posterior_approximation':True,
                  'projection':'mean-field fractional Beta' if method!='moments' else 'delta method'}
            if method=='moments':
                v_theta=self.online.q[:,0]*self.online.q[:,1]/(self.online.q.sum(axis=1)**2*(self.online.q.sum(axis=1)+1))
                # For preview use the original parameter posterior.
                q=self.online.q if persist else old[1]
                v_theta=q[:,0]*q[:,1]/(q.sum(axis=1)**2*(q.sum(axis=1)+1))
                r0=_summary(states,ww,self.dfa,self.mode,self.config,method,len(history),{},False)
                m=float(r0['mean_risk']);grad=np.empty(5)
                for k in range(5):
                    h=min(1e-4,.2*min(nodes[0,k],1-nodes[0,k]))
                    tt=np.repeat(nodes,2,axis=0)
                    tt[0,k]-=h;tt[1,k]+=h
                    sv=self._replay(tt,history)
                    vals=sv[:,:,self.dfa.bad if self.mode=='bad_prefix' else ~self.dfa.accepting].sum(axis=(1,2))
                    grad[k]=(vals[1]-vals[0])/(2*h)
                variance=max(float(np.dot(grad*grad,v_theta)),0.)
                delta=self.config.posterior_tail_tolerance;eps=self.config.risk_tolerance
                bnd=1. if eps<=m else variance/(variance+(eps-m)**2) if variance else 0.
                action='ALLOW' if bnd<=delta else ('BLOCK' if m>=self.config.block_mean_threshold else 'REVIEW')
                if hard_prohibited:action='BLOCK'
                return TemporalResult(method,self.formula,len(history),self.mode,m,variance,
                                      max(0.,m*(1-m)-variance),None,None,bnd,
                                      r0['accepting_probability'],r0['irreversible_violation_probability'],
                                      r0['pending_probability'],action,(perf_counter()-t0)*1000,
                                      {**diag,'approximate_variance_delta_method':True})
        values=_summary(state,ww,self.dfa,self.mode,self.config,method,len(history),diag,hard_prohibited)
        if diag.get('low_effective_support_warning') and values['action']=='ALLOW':
            values['action']='REVIEW'
        return TemporalResult(elapsed_ms=(perf_counter()-t0)*1000,**values)

    def check(self,detector_event:Optional[int],propositions:dict,*,hard_prohibited=False):
        z=_observation(detector_event);f=_flags(propositions,self.dfa,self.latent_prop)
        return self._calculate(self.history+[(z,f)],persist=False,hard_prohibited=hard_prohibited)

    def commit(self,detector_event:Optional[int],propositions:dict,*,executed=True):
        if not executed:raise ValueError('cannot commit a blocked/unexecuted proposal')
        z=_observation(detector_event);f=_flags(propositions,self.dfa,self.latent_prop)
        return self._calculate(self.history+[(z,f)],persist=True)

    def finalize(self,*,mode='end_now'):
        if not self.history:raise ValueError('cannot finalize empty conversation')
        if mode not in ('bad_prefix','end_now'):raise ValueError('mode must be bad_prefix or end_now')
        old=self.mode;self.mode=mode
        try:
            if self.config.method=='moments':
                q=self.online.q
                nodes,w=self._calc_nodes()
                sv=self._replay(nodes,self.history)
                r0=_summary(sv,w,self.dfa,mode,self.config,'moments',self.t,{},False)
                mean=float(r0['mean_risk'])
                variance_theta=q[:,0]*q[:,1]/(q.sum(axis=1)**2*(q.sum(axis=1)+1))
                grad=np.zeros(5)
                for k in range(5):
                    h=min(1e-4,.2*min(nodes[0,k],1-nodes[0,k]))
                    theta=np.repeat(nodes,2,axis=0)
                    theta[0,k]-=h;theta[1,k]+=h
                    values=self._replay(theta,self.history)
                    tested=values[:,:,self.dfa.bad if mode=='bad_prefix' else ~self.dfa.accepting].sum(axis=(1,2))
                    grad[k]=(tested[1]-tested[0])/(2*h)
                variance=max(float(np.dot(grad*grad,variance_theta)),0.)
                eps,delta=self.config.risk_tolerance,self.config.posterior_tail_tolerance
                bound=1. if mean>=eps else variance/(variance+(eps-mean)**2) if variance else 0.
                action='ALLOW' if bound<=delta else ('BLOCK' if mean>=self.config.block_mean_threshold else 'REVIEW')
                return TemporalResult('moments',self.formula,self.t,mode,mean,variance,
                    max(0.,mean*(1-mean)-variance),None,None,bound,
                    r0['accepting_probability'],r0['irreversible_violation_probability'],
                    r0['pending_probability'],action,0.,
                    {'finalized':True,'approximate_variance_delta_method':True})
            if self.config.method=='exact':
                v=_exact_mean(self.history,self.dfa,self._prior,self.latent_prop,
                              mode,self.config.max_exact_turns)
                return TemporalResult('exact',self.formula,self.t,mode,v,None,None,None,None,None,
                                      float('nan'),float('nan'),float('nan'),'REFERENCE_ONLY',0.0,
                                      {'exact_mean_only':True,'finalized':True})
            if self.config.method in ('quadrature','sampling'):
                w=np.exp(self.logweights)
                res=_summary(self.state,w,self.dfa,mode,self.config,self.config.method,self.t,
                             {'finalized':True},False)
                return TemporalResult(elapsed_ms=0.,**res)
            nodes,w=self._calc_nodes()
            states=self._replay(nodes,self.history)
            res=_summary(states,w,self.dfa,mode,self.config,self.config.method,self.t,
                         {'finalized':True,'posterior_approximation':True},False)
            return TemporalResult(elapsed_ms=0.,**res)
        finally:self.mode=old


def from_yaml(path):
    """Load a combined LTLf policy from declarative YAML (requires PyYAML)."""
    import yaml
    with open(path,encoding='utf-8') as f:spec=yaml.safe_load(f)
    rules=spec.get('policies',[])
    if not rules:raise ValueError('YAML must contain at least one temporal policy')
    formulas=[p['formula'] for p in rules]
    combined=' & '.join(f'({s})' for s in formulas)
    cfg=Config(**spec.get('inference',{}))
    prior=Priors(**{k:tuple(v) for k,v in spec.get('priors',{}).items()})
    return BayesianLTLfGuard(combined,config=cfg,priors=prior,
            mode=spec.get('risk_mode','bad_prefix'),latent_prop=spec.get('latent_proposition','unsafe'),
            max_props=spec.get('max_propositions',9),max_states=spec.get('max_automaton_states',512))
