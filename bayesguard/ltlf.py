"""Finite-trace LTL formula compilation via residual/progression automata.

Full propositional future LTLf syntax: !, &, |, ->, <->, X, N (weak
next), F, G, U, R, W; F/G/U may take integer intervals [lo,hi].

Finite traces are nonempty.  The automaton's state after a prefix means
'if the trace terminates NOW, does the formula hold?'. For liveness, its
reachability-based verdict also distinguishes PENDING from irreversible BAD.

A small on-demand residual compiler is provided as a portable fallback when
Spot/MONA is unavailable. Past-time subformulas (Y/Z/O/H/S) with no
future operator *inside* them are compiled as finite-state history registers. It compiles policies ONCE and enforces state/alphabet
limits, rather than evaluating future formulas with an ad hoc lookahead.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import re
import numpy as np


@dataclass(frozen=True)
class F:
    op: str
    args: tuple = ()
    def __str__(self):
        if self.op == 'atom':return self.args[0]
        if not self.args:return self.op
        return self.op + '(' + ','.join(map(str,self.args)) + ')'

T=F('true'); B=F('false'); EPS=F('eps'); NONEMPTY=F('nonempty')


def mk(op,*args):
    if op=='not':
        a=args[0]
        if a==T:return B
        if a==B:return T
        if a.op=='not':return a.args[0]
        return F(op,(a,))
    if op in ('and','or'):
        terms=[]
        for a in args:
            if a.op==op:terms.extend(a.args)
            else:terms.append(a)
        unit=T if op=='and' else B
        zero=B if op=='and' else T
        if zero in terms:return zero
        terms=list(set(x for x in terms if x!=unit))
        if not terms:return unit
        negs={mk('not',v) for v in terms}
        if any(x in negs for x in terms):return zero
        terms.sort(key=str)
        if len(terms)==1:return terms[0]
        return F(op,tuple(terms))
    return F(op,tuple(args))


def NOT(x):return mk('not',x)
def AND(*xs):return mk('and',*xs)
def OR(*xs):return mk('or',*xs)

def _bounded_eventual(lower,upper,p):
    if upper<0:return B
    if lower>0:return mk('X',_bounded_eventual(lower-1,upper-1,p))
    if upper==0:return p
    return OR(p,mk('X',_bounded_eventual(0,upper-1,p)))

def _past_shift(n,a):
    for _ in range(n):a=mk('Y',a)
    return a

def _bounded_past_once(lo,hi,a):
    return OR(*(_past_shift(j,a) for j in range(lo,hi+1)))

def _bounded_past_always(lo,hi,a):
    return AND(*(OR(NOT(_past_shift(j,T)),_past_shift(j,a)) for j in range(lo,hi+1)))

def _bounded_past_since(lo,hi,a,b):
    terms=[]
    for j in range(lo,hi+1):
        terms.append(AND(_past_shift(j,b),*( _past_shift(k,a) for k in range(j))))
    return OR(*terms)

def _bounded_until(lo,hi,a,b):
    if hi<0:return B
    if lo>0:return AND(a,mk('X',_bounded_until(lo-1,hi-1,a,b)))
    if hi==0:return b
    return OR(b,AND(a,mk('X',_bounded_until(0,hi-1,a,b))))

TOKEN=re.compile(r'\s*(<->|->|\&\&|\|\||[()!,&|\[\]]|\d+|[A-Za-z_][A-Za-z0-9_]*|\S)')
class Parser:
    def __init__(self,text):
        if not isinstance(text,str) or not text.strip():raise ValueError('formula must be nonempty')
        self.s=TOKEN.findall(text);self.i=0
        if len(self.s)>4096:raise ValueError('formula too long')
    def peek(self):return self.s[self.i] if self.i<len(self.s) else None
    def take(self,x=None):
        a=self.peek()
        if a is None or (x is not None and a!=x):raise ValueError(f'expected {x or "token"}; got {a!r} at token {self.i}')
        self.i+=1;return a
    def interval(self):
        if self.peek()!='[':return None
        self.take('[');lo=int(self.take());self.take(',');hi=int(self.take());self.take(']')
        if not (0<=lo<=hi<=32):raise ValueError('bounded temporal interval must satisfy 0 <= lower <= upper <= 32')
        return lo,hi
    def expr(self,bp=0):
        tok=self.take()
        if tok=='(':
            lhs=self.expr(0);self.take(')')
        elif tok in ('!','not','NOT'):
            lhs=NOT(self.expr(6))
        elif tok in ('X','N','F','G','Y','Z','O','H'):
            rng=self.interval() if tok in ('F','G','O','H') else None
            a=self.expr(6)
            if rng is not None:
                lo,hi=rng
                if tok=='F':lhs=_bounded_eventual(lo,hi,a)
                elif tok=='G':lhs=NOT(_bounded_eventual(lo,hi,NOT(a)))
                elif tok=='O':lhs=_bounded_past_once(lo,hi,a)
                else:lhs=_bounded_past_always(lo,hi,a)
            else:lhs=mk(tok,a)
        elif tok.lower() in ('true','tt'):lhs=T
        elif tok.lower() in ('false','ff'):lhs=B
        elif re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',tok):lhs=F('atom',(tok,))
        else:raise ValueError(f'unexpected token {tok!r}')
        prec={'<->':1,'->':2,'|':3,'||':3,'or':3,'&':4,'&&':4,'and':4,'U':5,'R':5,'W':5,'S':5}
        while True:
            op=self.peek()
            if op is None or op not in prec or prec[op]<bp:break
            lev=prec[op];self.take()
            rng=self.interval() if op in ('U','S') else None
            rhs=self.expr(lev if op in ('->','U','R','W','S') else lev+1)
            if op in ('&','&&','and'):lhs=AND(lhs,rhs)
            elif op in ('|','||','or'):lhs=OR(lhs,rhs)
            elif op=='->':lhs=OR(NOT(lhs),rhs)
            elif op=='<->':lhs=AND(OR(NOT(lhs),rhs),OR(NOT(rhs),lhs))
            elif op=='U':lhs=_bounded_until(*rng,lhs,rhs) if rng is not None else mk('U',lhs,rhs)
            elif op=='R':lhs=NOT(mk('U',NOT(lhs),NOT(rhs)))
            elif op=='W':lhs=OR(mk('U',lhs,rhs),mk('G',lhs))
            elif op=='S':lhs=_bounded_past_since(*rng,lhs,rhs) if rng is not None else mk('S',lhs,rhs)
        return lhs
    def parse(self):
        v=self.expr()
        if self.peek() is not None:raise ValueError(f'unconsumed token {self.peek()!r}')
        return v


def parse(text):return Parser(text).parse()

@lru_cache(maxsize=100000)
def atoms(formula):
    if formula.op=='atom':return frozenset([formula.args[0]])
    return frozenset().union(*(atoms(x) for x in formula.args if isinstance(x,F)))

@lru_cache(maxsize=500000)
def nullable(a):
    op=a.op
    if op in ('true','eps','G','N'):return True
    if op in ('false','atom','nonempty','X','F','U'):return False
    if op=='not':return not nullable(a.args[0])
    if op=='and':return all(nullable(t) for t in a.args)
    if op=='or':return any(nullable(t) for t in a.args)
    raise ValueError(op)

@lru_cache(maxsize=500000)
def progress(a,mask,propositions):
    op=a.op
    if op in ('true','false'):return a
    if op=='atom':return T if mask&(1<<propositions.index(a.args[0])) else B
    if op=='eps':return B
    if op=='nonempty':return T
    if op=='not':return NOT(progress(a.args[0],mask,propositions))
    if op in ('and','or'):
        return mk(op,*(progress(x,mask,propositions) for x in a.args))
    if op=='X':return AND(NONEMPTY,a.args[0])
    if op=='N':return OR(EPS,a.args[0])
    if op=='F':return OR(progress(a.args[0],mask,propositions),a)
    if op=='G':return AND(progress(a.args[0],mask,propositions),a)
    if op=='U':
        x,y=a.args
        return OR(progress(y,mask,propositions),AND(progress(x,mask,propositions),a))
    raise ValueError(op)

@dataclass
class DFA:
    formula: str
    propositions: tuple[str,...]
    transitions: np.ndarray
    accepting: np.ndarray
    good: np.ndarray
    bad: np.ndarray
    states: tuple

    @property
    def n_states(self):return len(self.states)
    def valuation(self,flags):
        unrecognized=set(flags)-set(self.propositions)
        if unrecognized:raise ValueError(f'unknown propositions: {sorted(unrecognized)}')
        if any(not isinstance(flags.get(p,False),(bool,np.bool_)) for p in self.propositions):
            raise TypeError('exact valuation requires Boolean propositions')
        return sum((1<<j) for j,p in enumerate(self.propositions) if flags.get(p,False))
    def evaluate(self, trace):
        if not trace:raise ValueError('finite traces must contain at least one event')
        q=0
        for flags in trace:q=int(self.transitions[q,self.valuation(flags)])
        return bool(self.accepting[q])
    def verdict(self,trace):
        q=0
        for flags in trace:q=int(self.transitions[q,self.valuation(flags)])
        return 'SATISFIED' if self.good[q] else ('VIOLATED' if self.bad[q] else 'PENDING')


PAST=frozenset(('Y','Z','O','H','S'))
FUTURE=frozenset(('X','N','F','G','U'))

def _prepare_past(formula):
    """Abstract maximal pure-past subformulas and generate state registers.

    Arbitrary future formulas may contain past operators, but a future
    operator inside a past operand is explicitly rejected rather than
    processed with the wrong online semantics.
    """
    found=[]
    def contains_future(node):
        return node.op in FUTURE or any(contains_future(z) for z in node.args if isinstance(z,F))
    def transform(node):
        if node.op in PAST:
            if contains_future(node):
                raise ValueError('future operators nested inside past-time operators are not supported')
            name=f'__past_{len(found)}'
            found.append((name,node))
            return F('atom',(name,))
        if not node.args:return node
        return mk(node.op,*(transform(v) if isinstance(v,F) else v for v in node.args))
    transformed=transform(formula)
    if not found:return transformed, (), (), {}
    allnodes=set()
    def walk(n):
        if n in allnodes:return
        allnodes.add(n)
        for z in n.args:
            if isinstance(z,F):walk(z)
    for _,n in found:walk(n)
    registers=tuple(sorted(allnodes,key=str))
    if len(registers)>30:raise ValueError('too many past registers (30 max)')
    loc={n:i for i,n in enumerate(registers)}
    return transformed,tuple(found),registers,loc


def _past_step(registers,loc,old,started,valuation,original_props):
    """Deterministic register update, respecting yesterday at trace start."""
    current={}
    def ev(n):
        if n in current:return current[n]
        op=n.op
        if op=='true':v=True
        elif op=='false':v=False
        elif op=='atom':v=bool(valuation&(1<<original_props.index(n.args[0])))
        elif op=='not':v=not ev(n.args[0])
        elif op=='and':v=all(ev(x) for x in n.args)
        elif op=='or':v=any(ev(x) for x in n.args)
        elif op=='Y':v=bool(started and (old&(1<<loc[n.args[0]])))
        elif op=='Z':v=bool(not started or (old&(1<<loc[n.args[0]])))
        elif op=='O':v=ev(n.args[0]) or bool(started and old&(1<<loc[n]))
        elif op=='H':v=ev(n.args[0]) and (not started or bool(old&(1<<loc[n])))
        elif op=='S':v=ev(n.args[1]) or (ev(n.args[0]) and bool(started and old&(1<<loc[n])))
        else:raise ValueError('invalid pure past subexpression: '+op)
        current[n]=v
        return v
    for n in registers:ev(n)
    return sum((1<<loc[n]) for n in registers if current[n])


def compile_ltlf(formula:str,*,max_props=9,max_states=512,max_transitions=200_000):
    """Compile arbitrary nested *future* LTLf (bounded F/G/U included).

    All Boolean symbol valuations are enumerated once during compilation.
    Runtime uses O(1) deterministic DFA transitions per observed event.
    Unsupported constructs, excessive formulas and alphabet explosion fail
    explicitly instead of silently weakening the policy.
    """
    original=parse(formula)
    if any(p.startswith('__past_') for p in atoms(original)):
        raise ValueError('atomic propositions may not start with reserved __past_')
    tree,past_found,registers,loc=_prepare_past(original)
    props=tuple(sorted(atoms(original)))
    effective_props=tuple(sorted(atoms(tree)))
    if len(props)>max_props:raise ValueError(f'{len(props)} propositions exceeds cap {max_props}')
    nmask=1<<len(props)
    if nmask>max_transitions:raise ValueError('alphabet too large')
    start=(tree,0,False)
    states=[start];index={start:0};rows=[];cur=0
    while cur<len(states):
        if (len(states)+1)*nmask>max_transitions:raise ValueError('DFA transition budget exceeded')
        row=[]
        for mask in range(nmask):
            residual,old,started=states[cur]
            if past_found:
                new_mem=_past_step(registers,loc,old,started,mask,props)
                virtual_mask=0
                for j,p in enumerate(effective_props):
                    if p.startswith('__past_'):
                        node=dict(past_found)[p]
                        present=bool(new_mem&(1<<loc[node]))
                    else:
                        present=bool(mask&(1<<props.index(p)))
                    if present:virtual_mask|=1<<j
            else:new_mem=0;virtual_mask=mask
            next_state=(progress(residual,virtual_mask,effective_props),new_mem,True)
            if next_state not in index:
                if len(states)>=max_states:raise ValueError('DFA state limit exceeded')
                index[next_state]=len(states);states.append(next_state)
            row.append(index[next_state])
        rows.append(row);cur+=1
    trans=np.asarray(rows,dtype=np.int32)
    accept=np.asarray([nullable(x[0]) for x in states],dtype=bool)
    parents=[[] for _ in states]
    for q,row in enumerate(trans):
        for v in set(map(int,row)):parents[v].append(q)
    def backward(start):
        can=np.zeros(len(states),dtype=bool);todo=deque(np.flatnonzero(start).tolist())
        for s in todo:can[s]=True
        while todo:
            s=todo.popleft()
            for prev in parents[s]:
                if not can[prev]:can[prev]=True;todo.append(prev)
        return can
    return DFA(formula,props,trans,accept,~backward(~accept),~backward(accept),tuple(states))
