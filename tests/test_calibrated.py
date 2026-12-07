import itertools
import numpy as np
import pytest
from scipy.special import expit
from bayesguard.calibrated import (WeakBayesianEmission,WeakSequenceDataset,
                                   logdiffexp,SequenceSigmoidCalibrator)
from bayesguard.calibrated_guard import CalibratedContinuousLTLfGuard


def test_hidden_state_marginalization_enumeration():
    # Independent reference over all 2^T sequences.
    m=WeakBayesianEmission('beta');th=m.prior_mean
    seq=[.61,.83,.93];lt,l0,r=m.forward(th,seq)
    p=expit(th[:3]);z=0;no=0
    for states in itertools.product((0,1),repeat=len(seq)):
        prob=(p[0] if states[0] else 1-p[0])
        for a,b in zip(states,states[1:]):prob*= (p[2 if a else 1] if b else (1-p[2 if a else 1]))
        for idx,x in enumerate(states):prob*=np.exp(m._emission(th,seq[idx],seq[idx-1] if idx else None)[0,x])
        z+=prob
        if not any(states):no+=prob
    assert np.isclose(np.exp(lt[0]),z,rtol=1e-12)
    assert np.isclose(np.exp(l0[0]),no,rtol=1e-12)
    assert np.isclose(r[0],1-no/z,rtol=1e-12)


def test_ar_conditional_and_no_event_labels():
    m=WeakBayesianEmission('ar_beta');th=m.prior_mean.copy();th[8]=2.;th[9]=-1.
    a=m._emission(th,.8,.50)
    b=m._emission(th,.8,.92)
    assert not np.allclose(a,b)
    d=WeakSequenceDataset.create([[None,None,.5,.8],[None,None,.7]],[1,0])
    assert d.labels.tolist()==[1,0]
    assert np.isfinite(m.joint_loglik(th,d)).all()


def test_endpoint_atom_and_zero_rejection():
    m=WeakBayesianEmission('beta')
    z=m._emission(m.prior_mean,1.,None)
    assert np.all(np.isfinite(z))
    with pytest.raises(ValueError,match='exact zero'):m._emission(m.prior_mean,0.,None)


def test_positive_bag_no_eligible_turns_rejected():
    with pytest.raises(ValueError):WeakSequenceDataset.create([[None,None]],[1])


def test_logdiffexp_equal():
    assert np.isneginf(logdiffexp(np.array([2.]),np.array([2.]))[0])


def test_fitted_consistency_with_compiled_automaton():
    from bayesguard.calibrated import FittedWeakModel
    m=WeakBayesianEmission('beta');fit=FittedWeakModel(m,m.prior_mean,np.eye(m.dim)*.00001,{})
    seq=[.7,.9,.95]
    r=fit.posterior_risk(seq,method='unscented')['risk']
    guard=CalibratedContinuousLTLfGuard(fit,'G(!unsafe)',method='unscented',mode='bad_prefix')
    for z in seq:guard.commit(z)
    obs=guard.finalize('bad_prefix')
    assert np.isclose(obs.mean_risk,r,rtol=1e-8)
    # The Boolean future obligation remains pending before completion.
    assert guard.dfa.n_states>=2


def test_generic_policy_and_preview_does_not_commit():
    from bayesguard.calibrated import FittedWeakModel
    m=WeakBayesianEmission('beta');fit=FittedWeakModel(m,m.prior_mean,np.eye(m.dim)*.00001,{})
    g=CalibratedContinuousLTLfGuard(fit,'G(!(unsafe & denied))',method='unscented')
    p=g.check(.87,{'denied':True});assert g.turn==0
    q=g.commit(.87,{'denied':True});assert g.turn==1
    assert np.isclose(p.mean_risk,q.mean_risk)
    assert g.finalize('bad_prefix').mean_risk>0
    with pytest.raises(ValueError):g.commit(.7,{'denied':True},executed=False)


def test_offline_fit_parameters_and_uncertainty_valid():
    # No event-level labels are supplied, only bag outcome labels.
    d=WeakSequenceDataset.create([[.51,.6],[.53,.61],[.8,.9],[.9,.93],[.7,.87],[.55,.6]],
                               [0,0,1,1,1,0])
    fit=WeakBayesianEmission('beta').fit(d,starts=1)
    assert np.linalg.eigvalsh(fit.covariance).min()>0
    p=fit.posterior_risk([.8,.93],method='unscented')
    assert 0<=p['risk']<=1
    assert p['epistemic_var']>=0
    c=SequenceSigmoidCalibrator.fit(d)
    assert len(c.probabilities([[.6],[.9,.92]]))==2


def test_variational_projection_and_unsupported_methods_explicit():
    from bayesguard.calibrated import FittedWeakModel
    m=WeakBayesianEmission('beta')
    f=FittedWeakModel(m,m.prior_mean,np.eye(m.dim)*.01,{})
    nodes,w=f.nodes('variational',points=64)
    assert nodes.shape==(64,m.dim) and np.isclose(w.sum(),1)
    for method in ('adf','moments'):
        with pytest.raises(NotImplementedError):f.nodes(method)
