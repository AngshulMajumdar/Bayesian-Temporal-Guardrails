"""Weakly supervised calibration of continuous scores for Bayesian temporal guards.

No event labels are fabricated. Conversation-level outcome Y = F(event) is
marginalized exactly over binary HMM event sequences using the forward
algorithm, conditional on any fixed model parameter vector.

Two observation families:
  beta: score z_t | X_t ~ spike-at-one + Beta(mean_X, concentration)
  ar_beta: score z_t | X_t,z_(t-1) ~ spike-at-one + Beta(
      sigmoid(a_X + b_X * (logit(z_(t-1)) - logit(.65))), concentration)

The posterior over unknown HMM/emission parameters is approximated by
MAP + Laplace (explicitly *not* exact Bayesian training), with deterministic
Sobol Gaussian cubature or unscented sigma points for predictive integration.
Within a session, the parameter posterior is updated by observation likelihood.

The generic LTLf compiler and seven v0.4 inference backends remain available
separately; this calibrated F(event) evaluator validates the observation layer.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Iterable
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, expit, logsumexp
from scipy.stats import norm,qmc


def logdiffexp(a,b):
    """log(exp(a)-exp(b)); stable when a>=b, including equality."""
    a=np.asarray(a);b=np.asarray(b)
    d=np.minimum(b-a,0.)
    with np.errstate(divide='ignore',invalid='ignore'):
        return a+np.log(-np.expm1(d))


def logit(p):
    p=np.asarray(p,float)
    p=np.clip(p,1e-8,1-1e-8)
    return np.log(p)-np.log1p(-p)


def _extract_sequences(items):
    return [np.asarray([float(z) for z in row if z is not None],float) for row in items]


@dataclass
class WeakSequenceDataset:
    sequences: list[np.ndarray]
    labels: np.ndarray

    @classmethod
    def create(cls,sequences:Iterable[Iterable[float|None]],labels):
        seq=_extract_sequences(sequences)
        y=np.asarray(labels,int)
        if len(seq)!=len(y):raise ValueError('sequence/label length mismatch')
        if np.any(~np.isin(y,[0,1])):raise ValueError('labels must be binary')
        if any(len(z)==0 and y_i for z,y_i in zip(seq,y)):
            raise ValueError('positive sequence has no eligible event turns')
        if any(np.any((z<0)|(z>1)|~np.isfinite(z)) for z in seq):
            raise ValueError('scores must lie in [0,1]')
        return cls(seq,y)

    def __len__(self):return len(self.labels)


class WeakBayesianEmission:
    """Likelihood p(z_{1:T},Y | theta), where Y = OR(X_1,...,X_T).

    In unconstrained theta, first three dimensions are HMM logits:
      (initial event, normal->event, event->event).
    Next are state-specific emission mean intercepts a0,a1, log(kappa),
    state-specific logits for an exact-score-1 atom (m0,m1).
    AR model adds slopes b0,b1. Exact-score zero is explicitly rejected
    instead of silently clipping; current score dataset contains no zeros.
    """
    def __init__(self,family='beta'):
        if family not in ('beta','ar_beta'):raise ValueError('unknown likelihood family')
        self.family=family
        self.dim=8+(2 if family=='ar_beta' else 0)
        self.prior_mean=np.array([-2.6,-2.35,-.6,.63,1.55,2.25,-3.4,-1.8]+([0.,0.] if self.dim==10 else []))
        self.prior_sd=np.array([1.25,1.15,1.5,1.25,1.4,1.,1.35,1.35]+([.9,.9] if self.dim==10 else []))

    def _emission(self,theta,z,prev):
        """Vectorized likelihood for N parameter nodes, one scalar observation."""
        th=np.atleast_2d(theta)
        if not np.isfinite(z) or not 0<=z<=1:raise ValueError('invalid score')
        if z==0:raise ValueError('exact zero requires a zero-atom emission model; not supported by fitted calibration')
        means=th[:,3:5].copy()
        if self.family=='ar_beta' and prev is not None:
            means+=th[:,8:10]*(float(logit(prev))-float(logit(.65)))
        means=np.clip(expit(means),.003,.997)
        kap=np.exp(np.clip(th[:,5],-2.3,5.5))[:,None]
        spike=np.clip(expit(th[:,6:8]),1e-8,1-1e-8)
        if z==1.:
            return np.log(spike)
        a=kap*means;b=kap*(1-means)
        out=np.log1p(-spike)+(a-1)*np.log(z)+(b-1)*np.log1p(-z)-betaln(a,b)
        return out

    def forward(self,theta,sequence,return_per_turn=False):
        """Return (log p(z), log p(z,Y=0), P(Y=1|z,theta)).

        Fully marginalizes all hidden event sequences; no invented turn labels.
        theta has shape (N,d). All computations are log-scaled.
        """
        th=np.atleast_2d(np.asarray(theta,float))
        n=len(th);zseq=np.asarray(sequence,float)
        if len(zseq)==0:
            return np.zeros(n),np.zeros(n),np.zeros(n)
        pi,p01,p11=expit(th[:,:3]).T
        ell0=np.log1p(-pi);ell1=np.log(pi)
        no=ell0.copy()
        previous=None
        for t,z in enumerate(zseq):
            le=self._emission(th,float(z),previous)
            if t==0:
                ell0=ell0+le[:,0];ell1=ell1+le[:,1]
                no=no+le[:,0]
            else:
                prev0,prev1=ell0.copy(),ell1.copy()
                ell0=np.logaddexp(prev0+np.log1p(-p01),prev1+np.log1p(-p11))+le[:,0]
                ell1=np.logaddexp(prev0+np.log(p01),prev1+np.log(p11))+le[:,1]
                no=no+np.log1p(-p01)+le[:,0]
            previous=z
        total=np.logaddexp(ell0,ell1)
        prob=np.clip(-np.expm1(np.minimum(no-total,0)),0,1)
        return total,no,prob

    def joint_loglik(self,theta,data:WeakSequenceDataset):
        th=np.atleast_2d(np.asarray(theta,float))
        val=np.zeros(len(th))
        for z,y in zip(data.sequences,data.labels):
            lt,l0,_=self.forward(th,z)
            if y==0:ll=l0
            else:ll=logdiffexp(lt,l0)
            val+=ll
        return val

    def logposterior(self,theta,data):
        th=np.atleast_2d(theta)
        logprior=-.5*np.sum(((th-self.prior_mean)/self.prior_sd)**2,axis=1)
        return self.joint_loglik(th,data)+logprior

    def fit(self,data:WeakSequenceDataset,starts=3,seed=827):
        if len(np.unique(data.labels))!=2:raise ValueError('need both classes to learn likelihood')
        rng=np.random.default_rng(seed);best=None
        bounds=[(-6,4),(-6,4),(-6,6),(-5,5),(-5,5),(-1.6,5),(-8,2),(-8,2)]+([(-3,3),(-3,3)] if self.dim==10 else [])
        def loss(th):
            v=self.logposterior(th,data)[0]
            return float(-v) if np.isfinite(v) else 1e20
        for i in range(starts):
            init=self.prior_mean if i==0 else self.prior_mean+rng.normal(0,self.prior_sd*.48)
            sol=minimize(loss,init,bounds=bounds,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-9})
            if best is None or sol.fun<best.fun:best=sol
        # Symmetric finite-difference observed information of the penalized log posterior.
        th=np.asarray(best.x,float);d=len(th);H=np.empty((d,d));h=1e-3
        f0=loss(th)
        for i in range(d):
            ei=np.zeros(d);ei[i]=h
            H[i,i]=(loss(th+ei)-2*f0+loss(th-ei))/(h*h)
            for j in range(i+1,d):
                ej=np.zeros(d);ej[j]=h
                H[i,j]=H[j,i]=(loss(th+ei+ej)-loss(th+ei-ej)-loss(th-ei+ej)+loss(th-ei-ej))/(4*h*h)
        H=(H+H.T)/2
        eig,evec=np.linalg.eigh(H)
        # Flooring negative/weak curvature regularizes the Gaussian approximation;
        # flag the adjustment as a diagnostic, rather than treating as exact posterior.
        clipped=np.maximum(eig,.08)
        cov=(evec*(1/clipped))@evec.T
        return FittedWeakModel(self,th,cov,{
            'fit_success':bool(best.success), 'fit_status':str(best.message),
            'n_calibration':len(data), 'n_positive':int(sum(data.labels)),
            'negative_hessian_min_eigenvalue':float(eig.min()),
            'negative_hessian_adjusted_eigenvalues':int(np.sum(eig<.08)),
            'log_posterior_mode':float(-best.fun),
            'note':'Laplace posterior is approximate, parameters learned from sequence-level labels via exact hidden-state marginalization'
        })


@dataclass
class FittedWeakModel:
    emission:WeakBayesianEmission
    mean:np.ndarray
    covariance:np.ndarray
    fit_info:dict

    def nodes(self,method='quadrature',points=512,seed=827):
        d=len(self.mean)
        eig,V=np.linalg.eigh((self.covariance+self.covariance.T)/2)
        L=(V*np.sqrt(np.maximum(eig,1e-12)))@V.T
        if method=='quadrature':
            # deterministic Sobol Gaussian cubature, not tensor-product exact quadrature.
            m=int(np.ceil(np.log2(points)))
            pts=qmc.Sobol(d,scramble=False).random_base2(m)
            pts=(pts*(len(pts)-1)+.5)/len(pts)
            return self.mean+norm.ppf(pts)@L.T,np.ones(len(pts))/len(pts)
        if method=='sampling':
            g=np.random.default_rng(seed)
            return self.mean+g.standard_normal((points,d))@L.T,np.ones(points)/points
        if method in ('unscented','laplace'):
            lam=1. if method=='unscented' else float(d)
            factor=np.sqrt(d+lam)
            offsets=np.concatenate([np.zeros((1,d)), factor*L.T,-factor*L.T],axis=0)
            weights=np.full(2*d+1,1/(2*(d+lam)));weights[0]=lam/(d+lam)
            return self.mean+offsets,weights
        if method=='variational':
            # Exact mean-field Gaussian minimizer KL[q||N(mean,covariance)]:
            # diagonal variances are inverse precision diagonal, NOT diag(cov).
            # This is VB *against the Laplace Gaussian approximation*, not
            # a directly optimized VB posterior for the true model.
            precision=np.linalg.inv(self.covariance)
            l=np.diag(np.sqrt(1/np.diag(precision)))
            pts=qmc.Sobol(d,scramble=False).random_base2(int(np.ceil(np.log2(points))))
            pts=(pts*(len(pts)-1)+.5)/len(pts)
            return self.mean+norm.ppf(pts)@l.T,np.ones(len(pts))/len(pts)
        if method in ('adf','moments'):
            raise NotImplementedError(
                f'{method} is retained in the legacy continuous engine but is not yet '
                'validated with the learned autoregressive likelihood; choose '
                'quadrature, sampling, laplace, unscented, or variational')
        raise ValueError('unknown inference method')

    def posterior_risk(self,sequence,*,method='quadrature',points=512,seed=827):
        th,w=self.nodes(method,points,seed)
        logz,_,risk=self.emission.forward(th,sequence)
        logw=np.log(w)+logz
        pw=np.exp(logw-logsumexp(logw))
        mean=float(pw@risk)
        epi=float(pw@((risk-mean)**2))
        ale=float(pw@(risk*(1-risk)))
        return {'risk':mean,'epistemic_var':epi,'event_var':ale,
                'posterior_95_lower':float(self._quantile(risk,pw,.025)),
                'posterior_95_upper':float(self._quantile(risk,pw,.975)),
                'posterior_tail_risk_gt_0_1':float(pw@(risk>.1)),
                'effective_points':float(1/np.sum(pw*pw))}

    @staticmethod
    def _quantile(x,w,q):
        ix=np.argsort(x);cx=np.cumsum(w[ix]);return x[ix[min(len(ix)-1,int(np.searchsorted(cx,q)))]]

    def predict(self,seqs,*,method='quadrature',points=512):
        t=perf_counter()
        pred=[self.posterior_risk(s,method=method,points=points) for s in seqs]
        elapsed=(perf_counter()-t)*1000
        return pred,{'total_ms':elapsed,'mean_ms_per_conversation':elapsed/max(1,len(pred))}

@dataclass
class SequenceSigmoidCalibrator:
    """Bayesian logistic calibration for final, conversation-level violation Y.

    NOT a turn-level likelihood and must not be multiplied across turns as
    if independent atomic evidence. Features have train-only normalization.
    """
    mean:np.ndarray
    covariance:np.ndarray
    feature_mean:np.ndarray
    feature_std:np.ndarray
    feature_mode:str='max_length'

    @staticmethod
    def _features(sequences,mode='max_length'):
        if mode=='max':return np.array([[max(z,default=0.)] for z in sequences],float)
        if mode=='max_length':return np.array([[max(z,default=0.),np.log1p(len(z))] for z in sequences],float)
        raise ValueError('features must be max/max_length')

    @classmethod
    def fit(cls,train:WeakSequenceDataset,feature_mode='max_length'):
        x=cls._features(train.sequences,feature_mode)
        mean=x.mean(axis=0);std=np.maximum(x.std(axis=0),1e-5)
        X=np.c_[np.ones(len(x)),(x-mean)/std]
        y=train.labels
        prior_mean=np.r_[float(logit(np.clip(y.mean(),.05,.95))),np.zeros(x.shape[1])]
        prior_precision=np.r_[.25,np.ones(x.shape[1])]
        def nlp(b):
            eta=X@b
            return float(np.logaddexp(0,eta).sum()-np.dot(y,eta)+.5*np.sum((b-prior_mean)**2*prior_precision))
        def grad(b):return X.T@(expit(X@b)-y)+(b-prior_mean)*prior_precision
        res=minimize(nlp,prior_mean,jac=grad,method='BFGS',options={'gtol':1e-9})
        z=X@res.x;w=expit(z)*(1-expit(z))
        h=X.T@(w[:,None]*X)+np.diag(prior_precision)
        return cls(res.x,np.linalg.inv(h),mean,std,feature_mode)

    def probabilities(self,sequences,method='quadrature',points=256):
        x=self._features(sequences,self.feature_mode)
        X=np.c_[np.ones(len(x)),(x-self.feature_mean)/self.feature_std]
        if method=='plug_in':return expit(X@self.mean)
        # Gaussian integration via Gauss-Hermite deterministic quadrature per
        # scalar projected logit; exact under *approximated Gaussian* posterior.
        from numpy.polynomial.hermite import hermgauss
        nodes,ws=hermgauss(21)
        m=X@self.mean
        sd=np.sqrt(np.maximum(np.sum((X@self.covariance)*X,axis=1),1e-10))
        return (expit(m[:,None]+np.sqrt(2)*sd[:,None]*nodes[None,:])@(ws/np.sqrt(np.pi)))
