import math
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import betaln
from bayesguard import Priors,Config,ContinuousBayesianLTLfGuard,BetaScoreLikelihood,BayesianLTLfGuard
from bayesguard.continuous import _advance_score

M=BetaScoreLikelihood(kappa_safe=10,kappa_unsafe=10,one_mass_safe=.01,one_mass_unsafe=.2)

def guard(method='quadrature',formula='G(!unsafe)',**cfg):
    return ContinuousBayesianLTLfGuard(formula,config=Config(method=method,quadrature_order=4,approximate_quadrature_order=3,
                vb_iterations=5,samples=512,**cfg),emission=M)

@pytest.mark.parametrize('method',['quadrature','sampling','adf','variational','laplace','unscented','moments'])
def test_evidence_and_uncertainty(method):
    g=guard(method)
    r=g.commit(.2,{});assert 0<=r.mean_risk<=1
    r=g.commit(.8,{});assert 0<=r.mean_risk<=1
    r=g.finalize(mode='bad_prefix')
    assert np.isfinite(r.mean_risk)
    assert r.epistemic_variance>=0

@pytest.mark.parametrize('score',[-.01,1.01,float('nan'),True,1,complex(.2,0),'0.4'])
def test_reject_bad_scores(score):
    with pytest.raises((ValueError,TypeError)):guard().check(score,{})

def test_no_bayes_learning_from_missing():
    g=guard('adf');q=g.q.copy()
    for _ in range(3):g.commit(None,{})
    assert np.array_equal(g.q,q)

def test_boundary_atoms_required():
    g=ContinuousBayesianLTLfGuard(config=Config(method='quadrature',quadrature_order=3))
    with pytest.raises(ValueError,match='zero probability'):g.commit(1.0,{})
    h=guard();h.commit(1.0,{})

def test_preview_is_non_mutating():
    g=guard('quadrature');w=g.logw.copy();s=g.states.copy()
    a=g.check(.4,{})
    assert g.t==0 and not g.history and np.array_equal(w,g.logw) and np.array_equal(s,g.states)
    b=g.commit(.4,{})
    assert abs(a.mean_risk-b.mean_risk)<1e-12

def test_rule_and_uncertain_proposition():
    g=guard(formula='G(!(unsafe & act))')
    for z in (.9,.7,.9):
        r=g.commit(z,{'act':False})
        assert abs(r.mean_risk)<1e-12
    g2=guard(formula='G(!(unsafe & act))')
    r=g2.commit(.9,{'act':True})
    assert r.mean_risk>0

def test_independent_single_turn_analytic_reference():
    prior=Priors(initial_unsafe=(2,3),safe_to_unsafe=(1,2),unsafe_to_unsafe=(2,1),
        detector_positive_given_safe=(3,5),detector_positive_given_unsafe=(7,3))
    em=BetaScoreLikelihood(kappa_safe=7,kappa_unsafe=9)
    z=.62
    # Integrate continuous *density* over independent mu priors, pi mean exact.
    marginal=[]
    for (a,b),kap in zip([prior.detector_positive_given_safe,prior.detector_positive_given_unsafe],(7,9)):
        def f(u):
            return math.exp((kap*u-1)*math.log(z)+(kap*(1-u)-1)*math.log1p(-z)-betaln(kap*u,kap*(1-u))
                        +(a-1)*math.log(u)+(b-1)*math.log1p(-u)-betaln(a,b))
        marginal.append(quad(f,1e-10,1-1e-10,epsabs=1e-10)[0])
    pi=2/5
    exact=pi*marginal[1]/((1-pi)*marginal[0]+pi*marginal[1])
    g=ContinuousBayesianLTLfGuard(priors=prior,emission=em,config=Config(method='quadrature',quadrature_order=8))
    actual=g.commit(z,{}).mean_risk
    assert abs(actual-exact)<.04,(actual,exact)

def test_binary_legacy_still_works():
    g=BayesianLTLfGuard('G(!unsafe)',config=Config(method='quadrature',quadrature_order=3))
    r=g.commit(1,{})
    assert np.isfinite(r.mean_risk)

def test_no_exact_conjugate_for_beta_score():
    with pytest.raises(NotImplementedError):guard('exact')

def test_continuous_is_not_binary_probability():
    # Same numeric input has different semantics. Continuous z=.8 is density evidence,
    # whereas P(prop=True)=.8 would be supplied via explicit 'soft proposition'.
    g=guard();g.commit(.8,{})
    with pytest.raises(TypeError):g.commit(1,{})

def test_forward_matches_explicit_state_path_enumeration_for_compiled_ltlf():
    from itertools import product
    from scipy.special import logsumexp
    from bayesguard.continuous import _score
    g=ContinuousBayesianLTLfGuard('G(!(unsafe & sensitive))',config=Config(method='quadrature',quadrature_order=3),emission=M)
    theta=np.array([[.23,.17,.66,.24,.74]])
    observations=[(.12,{'sensitive':False}),(.83,{'sensitive':True}),(.76,{'sensitive':True})]
    hist=[(_score(s), f) for s,f in observations]
    state,loglik,_=g._replay(theta,hist)
    dynamic_bad=float(state[:,:,g.dfa.bad].sum())
    weights=[];bad=[]
    for xs in product([0,1],repeat=3):
        p=(theta[0,0] if xs[0] else 1-theta[0,0])
        for j in range(1,3):
            t=theta[0,2] if xs[j-1] else theta[0,1]
            p*=t if xs[j] else 1-t
        q=0
        for (z,flags),x in zip(hist,xs):
            p*=math.exp(M.log_likelihood(z,theta)[x,0])
            mask=(1 if flags['sensitive'] else 0)<<g.dfa.propositions.index('sensitive')
            if x:mask|=1<<g.dfa.propositions.index('unsafe')
            q=int(g.dfa.transitions[q,mask])
        weights.append(p);bad.append(float(g.dfa.bad[q]))
    reference=sum(x*y for x,y in zip(weights,bad))/sum(weights)
    assert abs(dynamic_bad-reference)<1e-12
    assert abs(loglik[0]-math.log(sum(weights)))<1e-12


def test_epistemic_plus_event_equals_total_bernoulli_variance():
    g=guard('quadrature')
    for z in [.1,.9,.5,.8]:g.commit(z,{})
    r=g.finalize(mode='bad_prefix')
    assert abs(r.epistemic_variance+r.event_variance-r.mean_risk*(1-r.mean_risk))<1e-11

@pytest.mark.parametrize('method',['quadrature','adf','variational','laplace','unscented','moments'])
def test_nonmutating_preview_each_deterministic_method(method):
    g=guard(method)
    r1=g.check(.7,{})
    assert g.t==0 and len(g.history)==0
    r2=g.commit(.7,{})
    assert abs(r1.mean_risk-r2.mean_risk)<1e-12
