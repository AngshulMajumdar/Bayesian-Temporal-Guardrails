import pytest
from bayesguard import AgenticRAGGuard,ExactLTLfPolicy,SessionRegistry,ContinuousBayesianLTLfGuard
from bayesguard.fast import Config

def test_ltlf_obligation():
    m=ExactLTLfPolicy('G(request -> F completed)')
    assert m.commit({'request':True,'completed':False}).status=='PENDING'
    assert m.finalize().if_ended_now is False
    assert m.commit({'request':False,'completed':True}).if_ended_now is True

def test_preview_does_not_change_state():
    g=AgenticRAGGuard()
    bad=g.check('open',doc_id='DOC_A')
    assert not bad['allow']
    assert g.tool_actions==0
    g.commit('search',docs=['DOC_A'])
    assert g.check('open',doc_id='DOC_A')['allow']
    assert g.tool_actions==1
    g.commit('open',doc_id='DOC_A')
    assert g.check('answer',docs=['DOC_A'])['allow']

def test_strict_citation_provenance():
    g=AgenticRAGGuard()
    g.commit('search',docs=['DOC_A','DOC_B'])
    g.commit('open',doc_id='DOC_A')
    out=g.check('answer',docs=['DOC_A','DOC_B'])
    assert not out['allow'] and 'citation_requires_open' in out['violations']
    assert g.check('answer',docs=['DOC_A'])['allow']

def test_budget():
    g=AgenticRAGGuard(tool_budget=2)
    g.commit('search',docs=['a'])
    g.commit('open',doc_id='a')
    assert not g.check('open',doc_id='a')['allow']

def test_sessions():
    r=SessionRegistry(capacity=1)
    r.start('s1')
    o=r.event('s1','open',doc_id='x',commit=True)
    assert not o['committed']
    assert r.event('s1','search',docs=['x'],commit=True)['committed']
    assert r.event('s1','open',doc_id='x',commit=True)['committed']
    assert all(r.end('s1').values())
    with pytest.raises(KeyError):r.end('s1')

def test_guard_invalid_propositions():
    p=ExactLTLfPolicy('G(!x)')
    with pytest.raises((ValueError,TypeError)):p.check({'x':0.3})

def test_continuous_inference_option():
    g=ContinuousBayesianLTLfGuard('G(!unsafe)',config=Config(method='unscented'))
    r=g.check(0.3,{})
    assert 0<=r.mean_risk<=1 and r.epistemic_variance>=0


def test_final_event_must_satisfy_pending_obligations():
    g=AgenticRAGGuard({'must_search_before_finish':'F(search)'})
    assert not g.check('answer',docs=[])['allow']
    g.commit('search',docs=[])
    assert g.check('answer',docs=[])['allow']

def test_unknown_atom_rejected():
    with pytest.raises(ValueError):AgenticRAGGuard({'bad':'G(!not_supported_prop)'})

def test_yaml_config(tmp_path):
    pytest.importorskip('yaml')
    cfg=tmp_path/'policies.yaml'
    cfg.write_text('policies:\n  - name: no_unopened\n    formula: "G(!cite_unopened)"\nagentic_rag:\n  tool_budget: 7\n')
    g=AgenticRAGGuard.from_yaml(cfg)
    assert g.tool_budget==7
