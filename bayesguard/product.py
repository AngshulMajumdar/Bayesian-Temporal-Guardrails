"""Application-facing policy monitors. Exact observables are NEVER sampled.

These classes support auditable post-hoc replay as well as preview-then-commit
for pre-execution enforcement. The exact monitor implements arbitrary supported
LTLf formulas, not a bespoke classifier. See limitations in product README.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Mapping, Any
from .ltlf import compile_ltlf


@dataclass(frozen=True)
class ExactVerdict:
    formula: str
    turns: int
    status: str
    can_still_satisfy: bool
    is_irreversibly_bad: bool
    if_ended_now: bool


class ExactLTLfPolicy:
    """Compile once and track an LTLf policy over trusted Boolean event flags.

    `.check()` never changes the state; `.commit()` changes it only for events
    that really happened. This supports gate-before-side-effect integrations.
    """
    def __init__(self, formula: str, *, max_props: int = 9, max_states: int = 512):
        self.dfa = compile_ltlf(formula,max_props=max_props,max_states=max_states)
        self.reset()

    def reset(self):
        self._state = 0
        self.turns = 0

    def _next(self, flags: Mapping[str,bool]) -> int:
        if not isinstance(flags,Mapping):raise TypeError('event flags must be a dictionary')
        return int(self.dfa.transitions[self._state,self.dfa.valuation(flags)])

    def _result(self, q:int, future_turns:int) -> ExactVerdict:
        return ExactVerdict(self.dfa.formula, future_turns,
            'VIOLATED' if self.dfa.bad[q] else ('SATISFIED' if self.dfa.good[q] else 'PENDING'),
            not bool(self.dfa.bad[q]),bool(self.dfa.bad[q]),bool(self.dfa.accepting[q]))

    def check(self,flags:Mapping[str,bool])->ExactVerdict:
        return self._result(self._next(flags),self.turns+1)

    def commit(self,flags:Mapping[str,bool])->ExactVerdict:
        self._state=self._next(flags)
        self.turns+=1
        return self._result(self._state,self.turns)

    def finalize(self)->ExactVerdict:
        return self._result(self._state,self.turns)


AGENT_EVENT_PROPOSITIONS = frozenset({'search','open','answer','open_unsearched','cite_unopened','answer_without_open','over_budget','opened_any','searched_any'})

DEFAULT_AGENTIC_POLICIES = {
    'open_requires_search': 'G(!open_unsearched)',
    'citation_requires_open': 'G(!cite_unopened)',
    'answer_requires_evidence': 'G(!answer_without_open)',
    'max_tool_budget': 'G(!over_budget)',
}


class AgenticRAGGuard:
    """Trace policy adapter for retrieval agents and search/open/cite tools.

    A structural policy can forbid citing unopened docs, but this is a
    *choice*: a search snippet might already be acceptable evidence.
    Never confuse these policy flags with factual-answer correctness.
    """
    def __init__(self,policies:Mapping[str,str]|None=None,*,tool_budget:int=40):
        if not isinstance(tool_budget,int) or tool_budget<1:raise ValueError('tool_budget must be a positive integer')
        self.formulas=dict(policies or DEFAULT_AGENTIC_POLICIES)
        if not self.formulas:raise ValueError('one or more policies required')
        self.compiled={k:ExactLTLfPolicy(v) for k,v in self.formulas.items()}
        for name,mon in self.compiled.items():
            unknown=set(mon.dfa.propositions)-AGENT_EVENT_PROPOSITIONS
            if unknown:raise ValueError(f'policy {name} references unknown derived event propositions: {sorted(unknown)}')
        self.tool_budget=tool_budget
        self.reset()

    @classmethod
    def from_yaml(cls,path):
        try:import yaml
        except ImportError as ex:raise ImportError('pip install bayesian-temporal-guardrails[yaml]') from ex
        with open(path,encoding='utf8') as file:
            cfg=yaml.safe_load(file)
        if not isinstance(cfg,dict):raise ValueError('configuration must be a mapping')
        definitions=cfg.get('policies',[])
        if not isinstance(definitions,list) or not definitions:raise ValueError('policies list required')
        policy_map={}
        for d in definitions:
            if not isinstance(d,dict) or not isinstance(d.get('name'),str) or not isinstance(d.get('formula'),str):
                raise ValueError('each policy needs a name and formula')
            if d['name'] in policy_map:raise ValueError('duplicate policy name')
            policy_map[d['name']]=d['formula']
        section=cfg.get('agentic_rag',{})
        if not isinstance(section,dict):raise ValueError('agentic_rag must be a mapping')
        return cls(policy_map,tool_budget=section.get('tool_budget',40))

    def reset(self):
        self.searched=set();self.opened=set();self.tool_actions=0
        for monitor in self.compiled.values():monitor.reset()

    def _flags(self,kind:str,*,doc_id=None,docs=None,valid=True,tool_increment=0)->dict[str,bool]:
        if kind not in ('search','open','answer','other'):
            raise ValueError('event type must be search, open, answer, or other')
        if kind=='open' and (not isinstance(doc_id,str) or not doc_id.strip()):
            raise ValueError('open requires a non-empty doc_id')
        if kind in ('search','answer') and docs is not None and (not isinstance(docs,list) or not all(isinstance(x,str) for x in docs)):
            raise TypeError('docs must be a list of doc IDs')
        increment=int(tool_increment)
        if increment not in (0,1):raise ValueError('tool_increment must be 0 or 1')
        n=self.tool_actions+increment
        return {
            'search':kind=='search',
            'open':kind=='open',
            'answer':kind=='answer',
            'open_unsearched':kind=='open' and doc_id not in self.searched,
            'cite_unopened':kind=='answer' and any(d not in self.opened for d in (docs or [])),
            'answer_without_open':kind=='answer' and len(self.opened)==0,
            'over_budget':n>self.tool_budget,
            'opened_any':bool(self.opened) or (kind=='open' and bool(valid)),
            'searched_any':bool(self.searched) or kind=='search',
        }

    def check(self,kind:str,*,doc_id=None,docs=None,valid=True,tool_increment=None):
        k=1 if (kind!='answer' and tool_increment is None) else (0 if tool_increment is None else tool_increment)
        flags=self._flags(kind,doc_id=doc_id,docs=docs,valid=valid,tool_increment=k)
        result={name:mon.check({k:flags[k] for k in mon.dfa.propositions}) for name,mon in self.compiled.items()}
        bad=[name for name,v in result.items() if v.is_irreversibly_bad or (kind=='answer' and not v.if_ended_now)]
        return {'allow':not bad,
                'policies':{k:v.status for k,v in result.items()},
                'violations':bad,
                'flags':flags}

    def commit(self,kind:str,*,doc_id=None,docs=None,valid=True,tool_increment=None,executed=True):
        if not executed:raise ValueError('do not commit a rejected or nonexecuted operation')
        preview=self.check(kind,doc_id=doc_id,docs=docs,valid=valid,tool_increment=tool_increment)
        for mon in self.compiled.values():mon.commit({k:preview['flags'][k] for k in mon.dfa.propositions})
        if kind!='answer':
            self.tool_actions+=1 if tool_increment is None else int(tool_increment)
        if kind=='search':self.searched.update(docs or [])
        if kind=='open' and valid:self.opened.add(doc_id)
        return preview

    def finalize(self):
        return {name:mon.finalize().if_ended_now for name,mon in self.compiled.items()}


class SessionRegistry:
    """Process-local, capacity-bounded registry. NOT durable, authenticated, or distributed.

    Instantiate your own registry per tenant; don't expose the demo API publicly
    without authentication, quota controls, and persistence.
    """
    def __init__(self,*,capacity=200):
        self.capacity=int(capacity)
        if self.capacity<1:raise ValueError('capacity must be >=1')
        self._sessions=OrderedDict();self._lock=RLock()

    def start(self,session_id:str,*,tool_budget=40,policies:Mapping[str,str]|None=None):
        if not isinstance(session_id,str) or not (1<=len(session_id)<=128):raise ValueError('invalid session ID')
        with self._lock:
            if session_id in self._sessions:raise ValueError('session already exists')
            if len(self._sessions)>=self.capacity:self._sessions.popitem(last=False)
            self._sessions[session_id]=AgenticRAGGuard(policies=policies,tool_budget=tool_budget)
            return {'session_id':session_id,'capacity':self.capacity}

    def event(self,session_id:str,kind:str,*,commit=False,**kwargs):
        with self._lock:
            if session_id not in self._sessions:raise KeyError('unknown session')
            guard=self._sessions[session_id]
            # Do not reorder per-session events; thread-safe synchronized updates.
            if commit:
                preview=guard.check(kind,**kwargs)
                if not preview['allow']:
                    return {**preview,'committed':False}
                guard.commit(kind,**kwargs)
                return {**preview,'committed':True}
            return {**guard.check(kind,**kwargs),'committed':False}

    def end(self,session_id:str):
        with self._lock:
            if session_id not in self._sessions:raise KeyError('unknown session')
            guard=self._sessions.pop(session_id)
            return guard.finalize()
