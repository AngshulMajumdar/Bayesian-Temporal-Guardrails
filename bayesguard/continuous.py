"""Continuous-score Bayesian LTLf monitoring, with *score likelihoods*, never
score-as-event-probability. CPU-only. All discrete temporal logic is compiled
using the existing v0.3 DFA.

The model has five independent prior parameters (pi,p01,p11,mu0,mu1). Given
latent X_t=i, a bounded continuous score has a beta density with unknown mean
mu_i and a *fixed, declared* concentration kappa_i. Optionally there is a
separate atom at exactly z=0 and/or z=1. Null denotes missing observation.

At a fixed theta, the forward recursion is exact for the product HMM x DFA.
Parameter integration is quadrature/importance sampling or explicitly labeled
approximations. The current score models conditionally independent evidence
per turn given hidden states and theta; for related score streams this is an
assumption, not a fact. No generative LLM.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from time import perf_counter
from typing import Optional
import math
import numpy as np
from scipy.special import betaln,logsumexp
from .fast import Priors,Config,_beta_grid,_laplace_points,_unscented_points,_weighted_quantile
from .general import _kernels,_flags,TemporalResult
from .ltlf import compile_ltlf

@dataclass(frozen=True)
class ContinuousPriors:
    """Independent Beta priors for three transition probabilities and two
    *continuous-score conditional means*. They are not Bernoulli sensor rates.
    """
    initial_unsafe:tuple[float,float]=(1.,9.)
    safe_to_unsafe:tuple[float,float]=(1.,9.)
    unsafe_to_unsafe:tuple[float,float]=(7.,3.)
    score_mean_safe:tuple[float,float]=(2.,8.)
    score_mean_unsafe:tuple[float,float]=(8.,2.)

    def to_legacy(self)->Priors:
        # Reuse the established five-parameter tensor machinery; the last
        # two slots now have explicitly continuous-score semantics.
        return Priors(initial_unsafe=self.initial_unsafe,
           safe_to_unsafe=self.safe_to_unsafe,unsafe_to_unsafe=self.unsafe_to_unsafe,
           detector_positive_given_safe=self.score_mean_safe,
           detector_positive_given_unsafe=self.score_mean_unsafe)

@dataclass(frozen=True)
class BetaScoreLikelihood:
    """Known concentration, uncertain class-conditional beta *means*.

    Atoms at exactly 0 and 1 are separate probability masses, not clipped
    beta observations; conditional PDF on (0,1) has remaining probability.
    Prior for (mu0,mu1) is given by Priors.detector_positive_given_* (legacy
    names) and is independent Beta, not a conjugate beta-shape update.
    """
    kappa_safe: float=12.0
    kappa_unsafe: float=12.0
    zero_mass_safe: float=0.0
    zero_mass_unsafe: float=0.0
    one_mass_safe: float=0.0
    one_mass_unsafe: float=0.0

    def __post_init__(self):
        for v in (self.kappa_safe,self.kappa_unsafe):
            if not(math.isfinite(v) and v>0):raise ValueError('kappa must be finite and positive')
        for p0,p1 in ((self.zero_mass_safe,self.one_mass_safe),
                      (self.zero_mass_unsafe,self.one_mass_unsafe)):
            if not(all(math.isfinite(x) and 0<=x<1 for x in (p0,p1)) and p0+p1<1):
                raise ValueError('zero/one mass must be nonnegative with sum < 1')

    def log_likelihood(self,scores:float|None,nodes:np.ndarray):
        if scores is None:return np.zeros((2,len(nodes)),dtype=float)
        z=float(scores)
        out=[]
        for idx,kap,p0,p1 in ((3,self.kappa_safe,self.zero_mass_safe,self.one_mass_safe),
                              (4,self.kappa_unsafe,self.zero_mass_unsafe,self.one_mass_unsafe)):
            if z==0.0:
                loglik=np.full(len(nodes),math.log(p0) if p0 else -np.inf)
            elif z==1.0:
                loglik=np.full(len(nodes),math.log(p1) if p1 else -np.inf)
            else:
                mu=np.clip(nodes[:,idx],1e-10,1-1e-10)
                a=kap*mu;b=kap*(1-mu)
                loglik=np.log1p(-p0-p1)+(a-1)*math.log(z)+(b-1)*math.log1p(-z)-betaln(a,b)
            out.append(loglik)
        return np.vstack(out)


def _score(z):
    if z is None:return None
    if isinstance(z,(bool,np.bool_,int,np.integer)):
        raise TypeError('continuous score must be a float in [0,1], not bool/int; use legacy binary guard for 0/1 events')
    if not isinstance(z,(float,np.floating)) or not math.isfinite(float(z)) or not 0<=z<=1:
        raise ValueError('continuous score must be a finite float within [0,1] or None (missing)')
    return float(z)


def _advance_score(states,nodes,z,kernels,first,model):
    """Exact forward recursion conditional on one theta, with normalized per-node
    latent/automaton states. Returns log p(z_t|z_<t,theta) per theta.
    """
    pi,p01,p11,_,_=nodes.T
    if first:
        pred0=states[:,0,:]*(1-pi[:,None])
        pred1=states[:,0,:]*pi[:,None]
    else:
        pred0=states[:,0,:]*(1-p01[:,None])+states[:,1,:]*(1-p11[:,None])
        pred1=states[:,0,:]*p01[:,None]+states[:,1,:]*p11[:,None]
    logs=model.log_likelihood(z,nodes)
    maxll=np.max(logs,axis=0)
    if not np.isfinite(maxll).all():
        raise ValueError('observation has zero probability for both states under the chosen emission model; configure endpoint atoms')
    l0=np.exp(logs[0]-maxll);l1=np.exp(logs[1]-maxll)
    w0=pred0*l0[:,None];w1=pred1*l1[:,None]
    evidence=w0.sum(axis=1)+w1.sum(axis=1)
    if np.any(evidence<=0):raise ArithmeticError('zero evidence under model')
    out=np.empty_like(states)
    out[:,0,:]=(w0@kernels[0])/evidence[:,None]
    out[:,1,:]=(w1@kernels[1])/evidence[:,None]
    return out,maxll+np.log(evidence)


def _moment_beta(nodes,w):
    w=np.asarray(w,float);w=w/w.sum()
    m=w@nodes
    v=w@(nodes*nodes)-m*m
    v=np.maximum(v,1e-10)
    maximum=np.maximum(m*(1-m),1e-9)
    v=np.minimum(v,.98*maximum)
    s=m*(1-m)/v-1.
    s=np.clip(s,.05,1e7)
    return np.stack((np.maximum(m*s,.05),np.maximum((1-m)*s,.05)),axis=1)


def _tensor_vb(logp,order,steps=8):
    """Coordinate descent for KL(q||p) over a tensor-grid categorical
    mean-field family. Unlike fractional-count ADF this is a genuine
    discrete-grid variational approximation, though grid bias remains.
    """
    logp=np.asarray(logp).reshape((order,)*5)
    q=[np.ones(order)/order for _ in range(5)]
    for _ in range(steps):
        for k in range(5):
            marginal=logp
            for j in reversed(range(5)):
                if j!=k:marginal=np.tensordot(marginal,q[j],axes=(j,0))
            q[k]=np.exp(marginal-logsumexp(marginal))
    weights=q[0]
    for j in range(1,5):weights=np.multiply.outer(weights,q[j])
    return weights.ravel()


class ContinuousBayesianLTLfGuard:
    """Public native continuous-score monitor (one latent event proposition).

    check() previews without mutation; commit() records an executed event;
    finalize() scores end-now satisfaction or irreversible bad prefix. All
    nonlatent propositions are trusted booleans or *explicitly supplied*
    independent probability beliefs (old, separate interface).
    """
    def __init__(self,formula='G(!unsafe)',*,latent_prop='unsafe',
                 priors:Optional[Priors|ContinuousPriors]=None,config:Optional[Config]=None,
                 emission:Optional[BetaScoreLikelihood]=None,mode='bad_prefix',
                 max_props=9,max_states=512):
        self.formula=formula;self.latent_prop=latent_prop
        self.priors=(priors or ContinuousPriors())
        self.config=config or Config()
        self.emission=emission or BetaScoreLikelihood()
        self.dfa=compile_ltlf(formula,max_props=max_props,max_states=max_states)
        self.mode=mode
        if self.mode not in ('bad_prefix','end_now'):raise ValueError('invalid risk metric')
        if self.latent_prop not in self.dfa.propositions:
            raise ValueError('continuous latent proposition must appear in formula')
        if self.config.method=='exact':
            raise NotImplementedError('exact conjugate integration is unavailable for nonconjugate beta-score emissions; use high-order deterministic quadrature as reference')
        self.prior=(self.priors.to_legacy() if isinstance(self.priors,ContinuousPriors) else self.priors).matrix()
        self.reset()

    def reset(self):
        self.history=[];self.kernels={}
        self.q=self.prior.copy()
        self.t=0
        if self.config.method in ('quadrature','sampling'):
            if self.config.method=='quadrature':
                self.nodes,w=_beta_grid(self.prior,self.config.quadrature_order)
            else:
                rng=np.random.default_rng(self.config.seed)
                self.nodes=rng.beta(self.prior[:,0],self.prior[:,1],size=(self.config.samples,5))
                w=np.ones(len(self.nodes))/len(self.nodes)
            if len(self.nodes)*self.dfa.n_states*2>250000:
                raise ValueError('grid x automaton product too large; lower quadrature order')
            self.logw=np.log(w)
            self.states=self._start(len(self.nodes))

    def _start(self,n):
        s=np.zeros((n,2,self.dfa.n_states),float)
        s[:,0,0]=1.
        return s

    def _kernel(self,flags):
        key=tuple(sorted(flags.items()))
        if key not in self.kernels:self.kernels[key]=_kernels(self.dfa,flags,self.latent_prop)
        return self.kernels[key]

    def _replay(self,nodes,history):
        s=self._start(len(nodes));loglik=np.zeros(len(nodes))
        lastlik=np.zeros(len(nodes))
        for t,(z,flags) in enumerate(history):
            s,lastlik=_advance_score(s,nodes,z,self._kernel(flags),t==0,self.emission)
            loglik+=lastlik
        return s,loglik,lastlik

    def _adf_update(self,history,q0):
        """Sequential projected Bayes: q(theta) updated with predictive
        evidence p(z_t|z_<t,theta), then projected to independent Betas.
        """
        if history[-1][0] is None:
            return q0.copy()  # a missing score supplies no parameter evidence
        nodes,w=_beta_grid(q0,self.config.approximate_quadrature_order)
        states,_,_=self._replay(nodes,history[:-1])
        _,le=_advance_score(states,nodes,history[-1][0],
                            self._kernel(history[-1][1]),not bool(history[:-1]),self.emission)
        lw=np.log(w)+le;ww=np.exp(lw-logsumexp(lw))
        return _moment_beta(nodes,ww)

    def _nodes_for(self,history):
        method=self.config.method
        if method in ('quadrature','sampling'):
            newstates,le=_advance_score(self.states,self.nodes,history[-1][0],
                                        self._kernel(history[-1][1]),self.t==0,self.emission)
            lw=self.logw+le;lw-=logsumexp(lw)
            ww=np.exp(lw)
            return self.nodes,ww,newstates,lw,None,{'effective_support':float(1/np.sum(ww**2))}
        if method=='variational':
            order=self.config.approximate_quadrature_order
            nodes,ww=_beta_grid(self.prior,order)
            states,loglik,_=self._replay(nodes,history)
            vbw=_tensor_vb(np.log(ww)+loglik,order,self.config.vb_iterations)
            return nodes,vbw,states,None,None,{'posterior_approximation':'grid mean-field KL(q||p)'}
        q=self._adf_update(history,self.q)
        if method=='adf':nodes,w=_beta_grid(q,self.config.approximate_quadrature_order)
        elif method=='laplace':nodes,w=_laplace_points(q)
        elif method=='unscented':nodes,w=_unscented_points(q)
        elif method=='moments':
            nodes=np.array([(q[:,0]/q.sum(axis=1)).tolist()]);w=np.array([1.])
        else:raise ValueError('unsupported method')
        states,_,_=self._replay(nodes,history)
        return nodes,w,states,None,q,{'posterior_approximation':
            'ADF moment projected Betas' if method=='adf' else
            'ADF projection + Gaussian Laplace sigma points' if method=='laplace' else
            'ADF projection + logit-Beta unscented sigma points' if method=='unscented' else
            'ADF projection + first-order delta method'}

    def _summarize(self,nodes,w,states,history,diag,hard_prohibited,q):
        w=np.asarray(w,float);w=w/w.sum()
        accept=states[:,:,self.dfa.accepting].sum(axis=(1,2))
        bad=states[:,:,self.dfa.bad].sum(axis=(1,2))
        good=states[:,:,self.dfa.good].sum(axis=(1,2))
        risk=np.clip(bad if self.mode=='bad_prefix' else 1-accept,0,1)
        mean=float(w@risk)
        variance=float(w@((risk-mean)**2))
        event=float(w@(risk*(1-risk)))
        delta=self.config.posterior_tail_tolerance;eps=self.config.risk_tolerance
        if self.config.method!='moments':
            tail=float(w@(risk>eps))
            upper=float(_weighted_quantile(risk,w,1-delta))
            cant=1. if mean>=eps else variance/(variance+(eps-mean)**2)
            action='ALLOW' if (tail<=delta if self.config.decision_rule=='credible' else cant<=delta) else ('BLOCK' if mean>=self.config.block_mean_threshold else 'REVIEW')
        else:
            # For an ADF independent-Beta parameter posterior, calculate a
            # first-order variance of r(theta) without sampling.
            paramvar=q[:,0]*q[:,1]/((q.sum(axis=1)**2)*(q.sum(axis=1)+1))
            grad=np.zeros(5)
            for i in range(5):
                h=min(1e-4,.2*min(nodes[0,i],1-nodes[0,i]))
                probe=np.repeat(nodes,2,axis=0)
                probe[0,i]-=h;probe[1,i]+=h
                sv,_,_=self._replay(probe,history)
                rr=sv[:,:,self.dfa.bad if self.mode=='bad_prefix' else ~self.dfa.accepting].sum(axis=(1,2))
                grad[i]=(rr[1]-rr[0])/(2*h)
            variance=float(np.dot(grad*grad,paramvar))
            event=max(0.,mean*(1-mean)-variance)
            upper=None;tail=None
            cant=1. if mean>=eps else variance/(variance+(eps-mean)**2)
            action='ALLOW' if cant<=delta else ('BLOCK' if mean>=self.config.block_mean_threshold else 'REVIEW')
            diag['cantelli_applied_to_approximate_moments']=True
        if hard_prohibited:action='BLOCK'
        if 'effective_support' in diag and diag['effective_support']<.05*len(w) and action=='ALLOW':action='REVIEW'
        return TemporalResult(self.config.method,self.formula,len(history),self.mode,mean,variance,event,
            upper,tail,float(cant),float(w@accept),float(w@bad),float(w@(np.clip(1-bad-good,0,1))),
            action,0.,{**diag,'continuous_score_likelihood':'beta-mean; optional endpoint atoms',
                        'parameters_uncertain':True,'model_based_uncertainty_not_empirical_guarantee':True})

    def _calculate(self,history,persist,hard_prohibited=False):
        t0=perf_counter()
        nodes,w,states,logw,q,diag=self._nodes_for(history)
        result=self._summarize(nodes,w,states,history,diag,hard_prohibited,q)
        if persist:
            self.t+=1;self.history=history
            if q is not None:self.q=q
            if logw is not None:self.states=states;self.logw=logw
        from dataclasses import replace
        return replace(result,elapsed_ms=(perf_counter()-t0)*1000)

    def check(self,score:Optional[float],propositions=None,*,hard_prohibited=False):
        obs=_score(score);flags=_flags(propositions or {},self.dfa,self.latent_prop)
        return self._calculate(self.history+[(obs,flags)],False,hard_prohibited)

    def commit(self,score:Optional[float],propositions=None,*,executed=True):
        if not executed:raise ValueError('cannot commit blocked/unexecuted event')
        obs=_score(score);flags=_flags(propositions or {},self.dfa,self.latent_prop)
        return self._calculate(self.history+[(obs,flags)],True)

    def finalize(self,*,mode='end_now'):
        if not self.history:raise ValueError('empty trace')
        if mode not in ('bad_prefix','end_now'):raise ValueError('invalid mode')
        old=self.mode;self.mode=mode
        try:
            method=self.config.method
            if method in ('quadrature','sampling'):
                return self._summarize(self.nodes,np.exp(self.logw),self.states,self.history,
                    {'finalized':True},False,None)
            nodes,w,states,q,diag=self._nodes_final()
            return self._summarize(nodes,w,states,self.history,{'finalized':True,**diag},False,q)
        finally:self.mode=old

    def _nodes_final(self):
        method=self.config.method
        if method=='variational':
            order=self.config.approximate_quadrature_order
            nodes,ww=_beta_grid(self.prior,order)
            states,ll,_=self._replay(nodes,self.history)
            w=_tensor_vb(np.log(ww)+ll,order,self.config.vb_iterations)
            return nodes,w,states,None,{'posterior_approximation':'grid mean-field KL(q||p)'}
        q=self.q
        if method=='adf':nodes,w=_beta_grid(q,self.config.approximate_quadrature_order)
        elif method=='laplace':nodes,w=_laplace_points(q)
        elif method=='unscented':nodes,w=_unscented_points(q)
        else:
            nodes=np.array([(q[:,0]/q.sum(axis=1)).tolist()]);w=np.array([1.])
        states,_,_=self._replay(nodes,self.history)
        return nodes,w,states,q,{'posterior_approximation':'ADF projected posterior'}


def continuous_from_yaml(path):
    import yaml
    with open(path,encoding='utf8') as f: spec=yaml.safe_load(f)
    clauses=spec.get('policies',[])
    if not clauses:raise ValueError('must supply at least one policy')
    formulas=' & '.join('('+p['formula']+')' for p in clauses)
    kw={k:tuple(v) for k,v in spec.get('priors',{}).items()}
    # Prefer native continuous naming. Legacy key names remain accepted only
    # for loading old binary-model configuration files.
    prior_obj=ContinuousPriors(**kw) if not any(k.startswith('detector_positive_given_') for k in kw) else Priors(**kw)
    return ContinuousBayesianLTLfGuard(formulas,
        latent_prop=spec.get('latent_proposition','unsafe'),
        priors=prior_obj,config=Config(**spec.get('inference',{})),
        emission=BetaScoreLikelihood(**spec.get('observation_model',{})),
        mode=spec.get('risk_mode','bad_prefix'),
        max_props=spec.get('max_propositions',9),max_states=spec.get('max_automaton_states',512))
