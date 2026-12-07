import math
from dataclasses import replace
import numpy as np
import pytest
from bayesguard import BayesianLTLfGuard,Config,Priors

METHODS=['quadrature','sampling','adf','variational','laplace','unscented','moments','exact']

@pytest.mark.parametrize('method',METHODS)
def test_all_methods_and_transactional_guards(method):
    cfg=Config(method=method,quadrature_order=3,approximate_quadrature_order=2,
               samples=256,max_exact_turns=9)
    g=BayesianLTLfGuard('G(disclose -> (authorized & !unsafe))',config=cfg)
    original=(g.t,len(g.history))
    proposal=g.check(1,{'disclose':True,'authorized':True})
    assert (g.t,len(g.history))==original
    assert proposal.method==method
    assert 0<=proposal.mean_risk<=1
    if method!='exact':
        assert proposal.event_variance>=0
        assert 0<=proposal.accepting_probability<=1
        assert 0<=proposal.irreversible_violation_probability<=1
        assert 0<=proposal.pending_probability<=1
        assert proposal.action in ('ALLOW','REVIEW','BLOCK')
        blocked=g.check(1,{'disclose':True,'authorized':True},hard_prohibited=True)
        assert blocked.action=='BLOCK'
    else:assert proposal.action=='REFERENCE_ONLY'
    one=g.commit(0,{'disclose':False,'authorized':True})
    assert g.t==1 and len(g.history)==1
    assert 0<=g.finalize().mean_risk<=1
    two=g.check(1,{'disclose':True,'authorized':True})
    assert (g.t,len(g.history))==(1,1)
    if method!='exact':assert two.mean_risk>=0
    g.commit(1,{'disclose':True,'authorized':True})
    assert g.t==2
    g.reset();assert g.t==0

@pytest.mark.parametrize('method',METHODS)
def test_completely_deterministic_policy_cannot_be_overridden(method):
    cfg=Config(method=method,quadrature_order=2,approximate_quadrature_order=2,samples=64)
    g=BayesianLTLfGuard('G(execute -> permitted)',config=cfg)
    bad=g.check(None,{'execute':True,'permitted':False})
    assert bad.mean_risk==pytest.approx(1.,abs=1e-11)
    if method!='exact':assert bad.action=='BLOCK'
    good=g.check(None,{'execute':False,'permitted':False})
    assert good.mean_risk==pytest.approx(0.,abs=1e-11)


def test_pending_future_is_not_automatically_blocked():
    g=BayesianLTLfGuard('G(verify -> F completed)',config=Config(method='quadrature',quadrature_order=2))
    a=g.check(None,{'verify':True,'completed':False})
    assert a.mean_risk==pytest.approx(0,abs=1e-10)
    assert a.pending_probability==pytest.approx(1.)
    g.commit(None,{'verify':True,'completed':False})
    done=g.finalize()
    assert done.mean_risk==pytest.approx(1.)
    g.commit(None,{'verify':False,'completed':True})
    assert g.finalize().mean_risk==pytest.approx(0.)


def test_trusted_propositions_and_soft_probabilities():
    g=BayesianLTLfGuard('G(disclose -> authorized)',config=Config(quadrature_order=2))
    r=g.check(None,{'disclose':True,'authorized':0.7})
    assert r.mean_risk==pytest.approx(.3,abs=1e-12)
    with pytest.raises(ValueError):g.check(1,{'disclose':True})
    with pytest.raises(TypeError):g.check(1,{'disclose':True,'authorized':'maybe'})
    with pytest.raises(TypeError):g.check(.65,{'disclose':True,'authorized':True})
    with pytest.raises(ValueError):g.commit(1,{'disclose':True,'authorized':True},executed=False)


def test_exact_conjugate_matches_high_order_quadrature_small_trace():
    formula='G(release -> !unsafe)'
    priors=Priors(initial_unsafe=(2,5),safe_to_unsafe=(2,7),unsafe_to_unsafe=(6,3),
           detector_positive_given_safe=(1.5,6),detector_positive_given_unsafe=(7,2))
    q=BayesianLTLfGuard(formula,priors=priors,config=Config(method='quadrature',quadrature_order=8))
    e=BayesianLTLfGuard(formula,priors=priors,config=Config(method='exact'))
    obs=[(1,{'release':True}),(0,{'release':False}),(1,{'release':True})]
    for z,p in obs:
        qe=q.commit(z,p);ee=e.commit(z,p)
        assert qe.mean_risk==pytest.approx(ee.mean_risk,abs=.018)
    assert q.finalize().mean_risk==pytest.approx(e.finalize().mean_risk,abs=.018)


def test_discrete_posterior_variance_decomposition():
    g=BayesianLTLfGuard('G(disclose -> !unsafe)',config=Config(method='quadrature',quadrature_order=4))
    v=g.check(1,{'disclose':True})
    mu=v.mean_risk
    assert v.epistemic_variance>0
    assert v.event_variance>0
    assert v.epistemic_variance+v.event_variance==pytest.approx(mu*(1-mu),abs=1e-12)


def test_unobserved_detector_does_not_crash_or_learn_emissions():
    for m in ('adf','variational','laplace','unscented','moments'):
        cfg=Config(method=m,approximate_quadrature_order=2)
        g=BayesianLTLfGuard('G(release -> !unsafe)',config=cfg)
        before=g.online.q.copy()
        g.commit(None,{'release':False});assert np.allclose(g.online.q,before)
        g.commit(1,{'release':True});assert g.online.t==2


def test_probabilistic_temporal_logic_past_and_bounds():
    g=BayesianLTLfGuard('G(release -> O[0,2] authorized)',
      config=Config(method='quadrature',quadrature_order=2))
    assert g.check(None,{'release':False,'authorized':True}).mean_risk==pytest.approx(0.)
    g.commit(None,{'release':False,'authorized':True})
    assert g.check(None,{'release':True,'authorized':False}).mean_risk==pytest.approx(0.)
    g.commit(None,{'release':True,'authorized':False})
    g.commit(None,{'release':False,'authorized':False})
    assert g.check(None,{'release':True,'authorized':False}).mean_risk==pytest.approx(1.)


def test_general_yaml_and_config(tmp_path):
    from bayesguard import general_from_yaml
    config=tmp_path/'cfg.yaml'
    config.write_text('''\npolicies:\n  - name: one\n    formula: "G(release -> authorized)"\n  - name: two\n    formula: "G(execute -> permitted)"\ninference:\n  method: unscented\n  approximate_quadrature_order: 2\n''')
    guard=general_from_yaml(config)
    assert guard.config.method=='unscented'
    assert guard.check(None,dict(release=True,authorized=True,execute=True,permitted=True)).mean_risk==pytest.approx(0.)
    assert guard.check(None,dict(release=True,authorized=False,execute=False,permitted=False)).mean_risk==pytest.approx(1.)


def test_preview_commit_match_all_nonexact_methods():
    for method in METHODS[:-1]:
        cfg=Config(method=method,quadrature_order=3,approximate_quadrature_order=2,samples=128)
        g=BayesianLTLfGuard('G(release -> !unsafe)',config=cfg)
        g.commit(0,{'release':False})
        preview=g.check(1,{'release':True})
        assert len(g.history)==1
        committed=g.commit(1,{'release':True})
        assert preview.mean_risk==pytest.approx(committed.mean_risk,abs=1e-10)
        assert preview.action==committed.action


def test_large_automaton_sparse_kernel_is_valid():
    g=BayesianLTLfGuard('F[0,30] a',config=Config(method='quadrature',quadrature_order=2))
    assert g.dfa.n_states>=24
    g.commit(None,{'a':False})
    assert 0.<=g.finalize().mean_risk<=1.
    g.commit(None,{'a':True})
    assert g.finalize().mean_risk==pytest.approx(0.)


def test_quadrature_memory_limit_is_enforced():
    with pytest.raises(ValueError,match='parameter-node'):
        BayesianLTLfGuard('G(a -> F[0,8] b)',config=Config(method='quadrature',quadrature_order=5))
