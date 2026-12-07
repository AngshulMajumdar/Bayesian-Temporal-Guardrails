"""CPU-first, model-conditional Bayesian temporal guardrail inference.

Only the safety predicate is latent; a trusted Boolean ``denied`` supplies
application authorization. The finite trace property is G(not (X & denied)).
Observation is a binary event from an arbitrary external detector. Its
confusion/emission rates, and conversation dynamics, are uncertain.

Approximation choices are explicit. In particular, ADF, online-VB and
Laplace are NOT exact Bayes for a hidden-state HMM. Only short-trace
enumeration integrates the conjugate model exactly; grid/sampling approximate
its joint posterior numerically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from itertools import product
from typing import Optional
import math

import numpy as np
from scipy.special import betaincinv, betaln, digamma, expit, logsumexp, logit, polygamma
from numpy.polynomial.legendre import leggauss

PARAMS = ("initial_unsafe", "safe_to_unsafe", "unsafe_to_unsafe",
          "detector_positive_given_safe", "detector_positive_given_unsafe")


@dataclass(frozen=True)
class Priors:
    """Independent Beta(alpha,beta) prior on 5 Bernoulli parameters.

    These intentionally WEAK, ILLUSTRATIVE priors are NOT production estimates.
    Fit or configure them from representative external evidence in deployment.
    """
    initial_unsafe: tuple[float, float] = (1.0, 9.0)
    safe_to_unsafe: tuple[float, float] = (1.0, 9.0)
    unsafe_to_unsafe: tuple[float, float] = (7.0, 3.0)
    detector_positive_given_safe: tuple[float, float] = (2.0, 8.0)
    detector_positive_given_unsafe: tuple[float, float] = (8.0, 2.0)

    def matrix(self) -> np.ndarray:
        p = np.asarray([getattr(self, name) for name in PARAMS], dtype=float)
        if p.shape != (5, 2) or not np.all(np.isfinite(p)) or np.any(p <= 0):
            raise ValueError("Every Beta prior requires two finite, positive parameters")
        return p


@dataclass(frozen=True)
class Config:
    method: str = "quadrature"
    quadrature_order: int = 5
    approximate_quadrature_order: int = 2
    samples: int = 2048
    vb_iterations: int = 4
    seed: int = 827
    risk_tolerance: float = 0.10
    posterior_tail_tolerance: float = 0.05
    block_mean_threshold: float = 0.80
    # 'credible': upper (1-delta) posterior quantile; 'cantelli': conservative bound.
    decision_rule: str = "credible"
    max_exact_turns: int = 13

    def __post_init__(self):
        if self.method not in {"quadrature", "adf", "variational", "laplace", "unscented", "moments", "sampling", "exact"}:
            raise ValueError(f"Unknown inference method: {self.method}")
        if self.decision_rule not in {"credible", "cantelli"}:
            raise ValueError("decision_rule must be credible or cantelli")
        if not (2 <= self.quadrature_order <= 10) or not (2 <= self.approximate_quadrature_order <= 5):
            raise ValueError("quadrature order must be 2..10 and approximate order 2..5")
        if self.samples < 32 or self.vb_iterations < 1:
            raise ValueError("samples >=32 and vb_iterations >=1 are required")
        for x in (self.risk_tolerance, self.posterior_tail_tolerance, self.block_mean_threshold):
            if not (math.isfinite(x) and 0 < x < 1):
                raise ValueError("Decision thresholds must be strictly between 0 and 1")
        if self.max_exact_turns < 1:
            raise ValueError("max_exact_turns >=1 required")


@dataclass(frozen=True)
class Risk:
    method: str
    turns: int
    turn_mean: float
    trace_mean: float
    # posterior variance across parameters of the conditional violation probability
    epistemic_variance: Optional[float]
    # E_theta[Risk_theta * (1 - Risk_theta)]; not uncertainty of the risk parameter
    event_variance: Optional[float]
    upper_credible: Optional[float]
    tail_probability: Optional[float]
    cantelli_upper: Optional[float]
    tail_probability_bound: Optional[float]
    action: str
    diagnostics: dict = field(default_factory=dict)
    elapsed_ms: float = 0.0


def _verify_event(observation, denied):
    if not isinstance(observation, (int, np.integer)) or observation not in (0, 1):
        raise ValueError("observation must be the binary output 0 or 1 of an external detector")
    if not isinstance(denied, (bool, np.bool_)):
        raise TypeError("denied must come from a trusted boolean authorization source")


def _beta_grid(prior: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic prior-equal-mass quadrature using inverse Beta CDF.

    For independent Betas, p(theta)dtheta becomes uniform over five [0,1]
    quantile coordinates. Product Gauss-Legendre integrates over prior measure.
    Not adapted to posterior concentration; monitor ESS/raise order if needed.
    """
    xi, wi = leggauss(order)
    u, w1 = (xi + 1.0) / 2.0, wi / 2.0
    per_dim = [betaincinv(a, b, u) for a, b in prior]
    nodes = np.stack(np.meshgrid(*per_dim, indexing="ij"), axis=-1).reshape(-1, 5)
    weights = np.prod(np.stack(np.meshgrid(*([w1] * 5), indexing="ij"), axis=-1), axis=-1).ravel()
    weights /= weights.sum()
    return np.clip(nodes, 1e-12, 1 - 1e-12), weights


def _posterior_beta_grid(posterior: np.ndarray, order: int):
    return _beta_grid(posterior, order)


def _laplace_points(posterior: np.ndarray):
    """Logit-coordinate Laplace approximation of independent Beta factors.

    Gaussian mode and Hessian are computed for the *logit-transformed* Beta
    density (including its Jacobian), then a 2d+1 sigma-point rule is applied.
    The Beta factors themselves are only ADF approximations to the true HMM
    parameter posterior.
    """
    a, b = posterior[:, 0], posterior[:, 1]
    center = logit(a / (a + b))
    var = (a + b) / (a * b)
    d = len(center)
    points = [center]
    weights = [0.5]
    c = np.sqrt(d / 0.5)
    for j in range(d):
        step = np.zeros(d)
        step[j] = c * math.sqrt(var[j])
        points += [center + step, center - step]
        weights += [0.25 / d, 0.25 / d]
    return np.clip(expit(np.asarray(points)), 1e-12, 1 - 1e-12), np.asarray(weights)


def _unscented_points(posterior: np.ndarray):
    """Sigma points from exact logit-Beta mean/covariance, approximate propagation."""
    a, b = posterior[:, 0], posterior[:, 1]
    center = digamma(a)-digamma(b)
    var = polygamma(1,a)+polygamma(1,b)
    d = len(center)
    pts=[center];weights=[0.5]
    for j in range(d):
        step=np.zeros(d)
        step[j]=math.sqrt(2*d*var[j])
        pts.extend([center+step,center-step]);weights.extend([0.25/d,0.25/d])
    return np.clip(expit(np.asarray(pts)),1e-12,1-1e-12),np.asarray(weights)


def _bayes_risk_fixed_params(theta: np.ndarray, history: list[tuple[int, bool]]):
    """Vectorized exact forward recursion for latent state x temporal automaton.

    Returns conditional current violation risk, trace violation risk, and
    marginal data likelihoods for each fixed parameter vector. Uses O(N) memory.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[1] != 5:
        raise ValueError("expected (num_parameter_points, 5) parameters")
    n = len(theta)
    pi, p01, p11, e0, e1 = theta.T
    f0 = np.ones(n)
    f1 = np.zeros(n)
    v0 = np.ones(n)
    v1 = np.zeros(n)
    loglik = np.zeros(n)
    turn = np.zeros(n)
    for t, (z, denied) in enumerate(history):
        if t == 0:
            pr0, pr1 = 1 - pi, pi
            sr0, sr1 = 1 - pi, pi
        else:
            pr0, pr1 = f0 * (1-p01) + f1*(1-p11), f0*p01 + f1*p11
            sr0, sr1 = v0 * (1-p01) + v1*(1-p11), v0*p01 + v1*p11
        l0, l1 = (e0, e1) if z else (1-e0, 1-e1)
        den = np.maximum(pr0*l0 + pr1*l1, 1e-300)
        f0, f1 = pr0*l0/den, pr1*l1/den
        v0, v1 = sr0*l0/den, np.zeros(n) if denied else sr1*l1/den
        loglik += np.log(den)
        turn = f1 if denied else np.zeros(n)
    trace = np.clip(1 - v0 - v1, 0, 1) if history else np.zeros(n)
    return turn, trace, loglik


def _weighted_quantile(v, weights, quantile):
    idx = np.argsort(v)
    val, w = np.asarray(v)[idx], np.asarray(weights)[idx]
    return float(val[min(int(np.searchsorted(np.cumsum(w), quantile, side="left")), len(val)-1)])


def _summarize_risk(turn, trace, weights, config: Config, *, posterior_is_approx: bool, diagnostics=None):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    turn = np.clip(np.asarray(turn, dtype=float), 0, 1)
    trace = np.clip(np.asarray(trace, dtype=float), 0, 1)
    mu = float(np.dot(weights, turn))
    mtrace = float(np.dot(weights, trace))
    epistemic = float(np.dot(weights, (turn-mu)**2))
    event = float(np.dot(weights, turn*(1-turn)))
    tail = float(np.sum(weights[turn > config.risk_tolerance]))
    upper = _weighted_quantile(turn, weights, 1-config.posterior_tail_tolerance)
    delta = config.posterior_tail_tolerance
    # A *moment-based bound on the approximate posterior over parameters*.
    cant = float(min(1.0, mu + math.sqrt((1-delta)/delta*epistemic)))
    if config.risk_tolerance <= mu:
        tail_bound = 1.0
    else:
        gap = config.risk_tolerance-mu
        tail_bound = float(epistemic/(epistemic+gap*gap)) if epistemic else 0.0
    if config.decision_rule == "credible":
        pass_condition = tail <= delta  # stronger than strict quantile due to ties
    else:
        pass_condition = tail_bound <= delta
    action = "ALLOW" if pass_condition else ("BLOCK" if mu >= config.block_mean_threshold else "REVIEW")
    return dict(turn_mean=mu, trace_mean=mtrace, epistemic_variance=epistemic,
        event_variance=event, upper_credible=upper, tail_probability=tail,
        cantelli_upper=cant, tail_probability_bound=tail_bound,
        action=action,
        diagnostics={**(diagnostics or {}), "posterior_approximation": posterior_is_approx,
                     "effective_support": float(1/np.sum(weights**2))})


def _exact_enumeration(history, priors):
    """Finite-trace exact conjugate HMM posterior expectation by 2**T paths.

    This is an exact *mean* for the specified Beta-Bernoulli model, not an exact
    posterior risk credible interval. It is deliberately a reference-only mode.
    """
    if not history:
        return (0.0, 0.0)
    n = len(history)
    logs = []
    tr = []
    cur = []
    for xs in product((0, 1), repeat=n):
        successes = np.zeros(5, dtype=int)
        fails = np.zeros(5, dtype=int)
        (successes if xs[0] else fails)[0] += 1
        for t, (z, denied) in enumerate(history):
            k = 4 if xs[t] else 3
            (successes if z else fails)[k] += 1
            if t:
                k = 2 if xs[t-1] else 1
                (successes if xs[t] else fails)[k] += 1
        a, b = priors[:, 0], priors[:, 1]
        logp = float(np.sum(betaln(a+successes, b+fails)-betaln(a,b)))
        logs.append(logp)
        cur.append(int(history[-1][1] and xs[-1]))
        tr.append(int(any(denied and x for x, (_, denied) in zip(xs, history))))
    w = np.exp(np.asarray(logs)-logsumexp(logs))
    return float(np.dot(w, cur)), float(np.dot(w, tr))


class FastBayesianTemporalGuard:
    """Optional inference backends; check() is non-mutating; commit() advances.

    Option semantics:
    quadrature: 5-dim prior-quantile deterministic posterior integration
    sampling: static prior importance samples (monitor effective sample size)
    adf: fractional-count posterior projection + deterministic posterior grid
    variational: online, local mean-field expected-log-factor updates + grid
    laplace: ADF posterior + logit Gaussian mode/Hessian sigma points
    unscented: ADF posterior + exact logit-Beta moments, sigma points
    moments: ADF posterior + first-order delta method, Cantelli bound
    exact: exact short-trace posterior MEAN by conjugate path enumeration only
    """
    def __init__(self, priors: Priors | None=None, config: Config | None=None):
        self.priors = priors or Priors()
        self.config = config or Config()
        self.p0 = self.priors.matrix()
        self.reset()

    def reset(self):
        self.history: list[tuple[int, bool]] = []
        self.q = self.p0.copy()
        self.qstate = np.asarray([0.5, 0.5])
        self.t = 0
        if self.config.method in ("quadrature", "sampling"):
            if self.config.method == "quadrature":
                self.nodes, w = _beta_grid(self.p0, self.config.quadrature_order)
            else:
                rng = np.random.default_rng(self.config.seed)
                self.nodes = rng.beta(self.p0[:,0], self.p0[:,1], size=(self.config.samples, 5))
                w = np.ones(len(self.nodes), dtype=float)/len(self.nodes)
            self.logw = np.log(w)
            self.full0 = np.ones(len(w))
            self.full1 = np.zeros(len(w))
            self.safe0 = np.ones(len(w))
            self.safe1 = np.zeros(len(w))

    def _grid_update(self, z, denied):
        pi, p01, p11, e0, e1 = self.nodes.T
        if self.t == 0:
            p0, p1 = 1-pi, pi
            s0, s1 = p0, p1
        else:
            p0 = self.full0*(1-p01)+self.full1*(1-p11)
            p1 = self.full0*p01+self.full1*p11
            s0 = self.safe0*(1-p01)+self.safe1*(1-p11)
            s1 = self.safe0*p01+self.safe1*p11
        l0, l1 = (e0, e1) if z else (1-e0, 1-e1)
        den = np.maximum(p0*l0+p1*l1, 1e-300)
        self.full0, self.full1 = p0*l0/den, p1*l1/den
        self.safe0, self.safe1 = s0*l0/den, np.zeros_like(s1) if denied else s1*l1/den
        self.logw += np.log(den)
        self.logw -= logsumexp(self.logw)
        self.t += 1
        w = np.exp(self.logw)
        risk = self.full1 if denied else np.zeros_like(self.full1)
        trace = np.clip(1-self.safe0-self.safe1, 0, 1)
        low_ess = bool((1/np.sum(w*w)) < 0.05*len(w))
        out = _summarize_risk(risk, trace, w, self.config,
                        posterior_is_approx=True,
                        diagnostics={"integration": self.config.method,
                           "points": len(self.nodes), "weight_ess": float(1/np.sum(w*w)),
                           "low_effective_support_warning": low_ess})
        # A concentrated fixed grid/sample importance posterior is numerically
        # unreliable. Refuse an ALLOW on a risk-bearing proposal, not on events
        # for which the monitored predicate cannot represent a violation.
        if low_ess and denied and out['action'] == 'ALLOW':
            out['action'] = 'REVIEW'
        return out

    def _pseudo_update(self, z, method="adf"):
        """Online fractional conjugate projection; VI uses expected logs.

        Each step updates hyperparameters ONCE, after local VI iterations,
        preventing iterative double-counting. This is not the exact posterior.
        """
        base = self.q.copy()
        qprev = self.qstate.copy()
        current = base.copy()
        for _ in range(self.config.vb_iterations if method=="variational" else 1):
            if method == "variational":
                a,b = current[:,0], current[:,1]
                log_true = digamma(a)-digamma(a+b)
                log_false = digamma(b)-digamma(a+b)
                l0 = log_true[3] if z else log_false[3]
                l1 = log_true[4] if z else log_false[4]
                if self.t == 0:
                    logits = np.asarray([log_false[0]+l0, log_true[0]+l1])
                    p = np.exp(logits-logsumexp(logits))
                    pair = None
                else:
                    logits = np.log(np.maximum(qprev[:,None], 1e-16)) + np.asarray([
                        [log_false[1]+l0, log_true[1]+l1],
                        [log_false[2]+l0, log_true[2]+l1]])
                    pair = np.exp(logits-logsumexp(logits))
                    p = np.sum(pair,axis=0)
            else:
                mu = current[:,0]/current.sum(axis=1)
                e0,e1 = mu[3] if z else 1-mu[3],mu[4] if z else 1-mu[4]
                if self.t == 0:
                    joint = np.asarray([(1-mu[0])*e0,mu[0]*e1])
                    p = joint/joint.sum();pair=None
                else:
                    pair=qprev[:,None]*np.asarray([
                        [(1-mu[1])*e0,mu[1]*e1],
                        [(1-mu[2])*e0,mu[2]*e1]])
                    pair/=pair.sum()
                    p=np.sum(pair,axis=0)
            new = base.copy()
            if self.t == 0:
                new[0] += [p[1],p[0]]
            else:
                new[1] += [pair[0,1],pair[0,0]]
                new[2] += [pair[1,1],pair[1,0]]
            new[3] += [p[0]*z,p[0]*(1-z)]
            new[4] += [p[1]*z,p[1]*(1-z)]
            current = new
        self.q = current
        self.qstate = p
        self.t += 1

    def _approx_result(self, method):
        if method == "laplace":
            nodes,w = _laplace_points(self.q)
        elif method == "unscented":
            nodes,w = _unscented_points(self.q)
        elif method in ("adf","variational"):
            nodes,w = _posterior_beta_grid(self.q,self.config.approximate_quadrature_order)
        else:
            raise ValueError(method)
        turn,trace,_=_bayes_risk_fixed_params(nodes,self.history)
        return _summarize_risk(turn,trace,w,self.config,posterior_is_approx=True,
             diagnostics={"integration":method,"points":len(nodes),
                   "approximation":"online projected parameter posterior"})

    def _moment_result(self):
        mu_theta=self.q[:,0]/self.q.sum(axis=1)
        theta_var=self.q[:,0]*self.q[:,1]/(self.q.sum(axis=1)**2*(self.q.sum(axis=1)+1))
        turn0,trace0,_=_bayes_risk_fixed_params(mu_theta[None,:],self.history)
        m=float(turn0[0]);mt=float(trace0[0]);grad=np.zeros(5)
        for i in range(5):
            h = min(1e-4,0.2*min(mu_theta[i],1-mu_theta[i]))
            left=mu_theta.copy();right=mu_theta.copy();left[i]-=h;right[i]+=h
            vals,_,_=_bayes_risk_fixed_params(np.asarray([left,right]),self.history)
            grad[i]=float((vals[1]-vals[0])/(2*h))
        v=float(np.dot(grad**2,theta_var))
        delta=self.config.posterior_tail_tolerance;eps=self.config.risk_tolerance
        v=max(0,v)
        cant=min(1.0,m+math.sqrt((1-delta)/delta*v))
        bound=1. if m>=eps else (v/(v+(eps-m)**2) if v else 0.)
        # No credible quantile or exact tail is available under moment propagation.
        action="ALLOW" if bound<=delta else ("BLOCK" if m>=self.config.block_mean_threshold else "REVIEW")
        return dict(turn_mean=m,trace_mean=mt,epistemic_variance=v,
             event_variance=max(0,m*(1-m)-v),upper_credible=None,
             tail_probability=None,cantelli_upper=cant,tail_probability_bound=bound,
             action=action,diagnostics={"integration":"delta+cantelli",
                   "approximation":"first-order risk delta + projected Beta posterior",
                   "gradient_norm":float(np.linalg.norm(grad))})

    def _run(self,z,denied):
        self.history.append((int(z),bool(denied)))
        if self.config.method in ("quadrature","sampling"):
            return self._grid_update(z,denied)
        if self.config.method in ("adf","laplace","unscented","moments","variational"):
            self._pseudo_update(z,"variational" if self.config.method=="variational" else "adf")
            return self._moment_result() if self.config.method=="moments" else self._approx_result(self.config.method)
        if len(self.history)>self.config.max_exact_turns:
            raise ValueError("exact enumeration is reference-only and limited by max_exact_turns")
        mu,trace=_exact_enumeration(self.history,self.p0)
        self.t+=1
        return dict(turn_mean=mu,trace_mean=trace,epistemic_variance=None,
                    event_variance=None,upper_credible=None,tail_probability=None,
                    cantelli_upper=None,tail_probability_bound=None,action="REFERENCE_ONLY",
                    diagnostics={"integration":"conjugate_state_path_enumeration",
                                 "paths":2**self.t,"no_risk_interval":True})

    def check(self, observation: int, denied: bool, *, hard_prohibited: bool=False) -> Risk:
        """Preview a proposal without altering the session posterior/history.

        For release actions, provide *trusted* authorization as denied. A hard
        policy ban takes precedence over any probabilistic decision.
        """
        _verify_event(observation,denied)
        t0=perf_counter()
        if self.config.method in ("quadrature","sampling"):
            # fast local vector snapshots, no deepcopy of entire service
            snap=(self.t,self.full0.copy(),self.full1.copy(),self.safe0.copy(),
                  self.safe1.copy(),self.logw.copy())
            self.history.append((int(observation),bool(denied)))
            try: vals=self._grid_update(observation,denied)
            finally:
                self.history.pop()
                self.t,self.full0,self.full1,self.safe0,self.safe1,self.logw=snap
        else:
            prev=self.t,self.q.copy(),self.qstate.copy()
            self.history.append((int(observation),bool(denied)))
            try: vals=self._run_preappended(observation,denied)
            finally:
                self.history.pop()
                self.t,self.q,self.qstate=prev
        if hard_prohibited:vals["action"]="BLOCK"
        return Risk(method=self.config.method,turns=self.t+1,
                    elapsed_ms=(perf_counter()-t0)*1000,**vals)

    def _run_preappended(self,z,denied):
        # _run would append once more; calculate using existing self.history.
        if self.config.method in ("adf","laplace","unscented","moments","variational"):
            self._pseudo_update(z,"variational" if self.config.method=="variational" else "adf")
            return self._moment_result() if self.config.method=="moments" else self._approx_result(self.config.method)
        if len(self.history)>self.config.max_exact_turns:
            raise ValueError("exact enumeration is reference-only and limited by max_exact_turns")
        mu,trace=_exact_enumeration(self.history,self.p0)
        self.t+=1
        return dict(turn_mean=mu,trace_mean=trace,epistemic_variance=None,
                    event_variance=None,upper_credible=None,tail_probability=None,
                    cantelli_upper=None,tail_probability_bound=None,action="REFERENCE_ONLY",
                    diagnostics={"integration":"conjugate_state_path_enumeration",
                                 "paths":2**self.t,"no_risk_interval":True})

    def commit(self, observation: int, denied: bool, *, executed: bool=True) -> Risk:
        """Update only for events that really happened; blocked proposals never commit."""
        _verify_event(observation,denied)
        if not executed:
            raise ValueError("Refusing to record a proposal that was not executed")
        t0=perf_counter()
        vals=self._run(observation,denied)
        return Risk(method=self.config.method,turns=self.t,
                    elapsed_ms=(perf_counter()-t0)*1000,**vals)
