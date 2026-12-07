"""Independent truth-table oracle for mixed future-outside-past LTLf."""
import itertools
import math
import pytest
import numpy as np
from bayesguard.ltlf import compile_ltlf,parse


def semantic(formula,trace,i=0):
    op=formula.op;a=formula.args;n=len(trace)
    if op=='true':return True
    if op=='false':return False
    if op=='atom':return bool(trace[i].get(a[0],False))
    if op=='not':return not semantic(a[0],trace,i)
    if op=='and':return all(semantic(v,trace,i) for v in a)
    if op=='or':return any(semantic(v,trace,i) for v in a)
    if op=='X':return i+1<n and semantic(a[0],trace,i+1)
    if op=='N':return i+1>=n or semantic(a[0],trace,i+1)
    if op=='F':return any(semantic(a[0],trace,j) for j in range(i,n))
    if op=='G':return all(semantic(a[0],trace,j) for j in range(i,n))
    if op=='U':return any(semantic(a[1],trace,j) and all(semantic(a[0],trace,k) for k in range(i,j)) for j in range(i,n))
    if op=='Y':return i>0 and semantic(a[0],trace,i-1)
    if op=='Z':return i==0 or semantic(a[0],trace,i-1)
    if op=='O':return any(semantic(a[0],trace,j) for j in range(i+1))
    if op=='H':return all(semantic(a[0],trace,j) for j in range(i+1))
    if op=='S':return any(semantic(a[1],trace,j) and all(semantic(a[0],trace,k) for k in range(j+1,i+1)) for j in range(i+1))
    raise ValueError(op)

FORMULAS=[
    'a','!a','a & b','a | b','a -> b','a <-> b',
    'X a','N a','F a','G a','a U b','a R b','a W b',
    'G(a -> F b)','F(a & X b)','G(a -> X b)',
    'F[0,2] a','F[1,3] b','G[0,2] a','G[1,3] (a -> b)',
    'a U[1,3] b','a U[0,2] b','!(a U b)',
    'Y a','Z a','O a','H a','a S b',
    'O[1,2] a','H[0,2] b','a S[0,2] b',
    'G(a -> O b)','G(a -> Y b)','F(Y a & b)','G(a -> (b S a))',
    'G(a -> F(O b))','X (G(a -> O b))',
]
@pytest.mark.parametrize('formula',FORMULAS)
def test_exhaustive(formula):
    d=compile_ltlf(formula)
    ast=parse(formula)
    for length in range(1,5):
        for bits in itertools.product((False,True),repeat=2*length):
            trace=[dict(a=bits[2*i],b=bits[2*i+1]) for i in range(length)]
            t=[{k:v for k,v in step.items() if k in d.propositions} for step in trace]
            assert d.evaluate(t)==semantic(ast,trace), (formula,trace)


def test_past_semantics_and_safe_termination():
    d=compile_ltlf('G(release -> O authorized)')
    assert d.verdict([{'release':False,'authorized':False}])=='PENDING'
    assert d.verdict([{'release':False,'authorized':True},{'release':True,'authorized':False}])!='VIOLATED'
    assert d.verdict([{'release':True,'authorized':False}])=='VIOLATED'
    f=compile_ltlf('G(start -> F finish)')
    assert f.verdict([{'start':True,'finish':False}])=='PENDING'
    assert not f.evaluate([{'start':True,'finish':False}])
    assert f.evaluate([{'start':True,'finish':False},{'start':False,'finish':True}])


def test_unsupported_and_limits():
    for bad in ('Y(F a)','O (X a)','a U[3,1] b','F[0,300] a','G a @ b'):
        with pytest.raises(ValueError):compile_ltlf(bad)
    with pytest.raises(ValueError):compile_ltlf('a | b | c | d',max_props=3)
    with pytest.raises(ValueError):compile_ltlf('a | b',max_states=1)
    d=compile_ltlf('G(a -> b)')
    with pytest.raises(TypeError):d.evaluate([{'a':.4,'b':True}])
