"""Optional HTTP service. Run only behind your own authentication and gateway.

All state lives in process memory. Calls are serialized under a lock; not
cross-worker safe. Do not run with multiple server workers.
"""
from __future__ import annotations
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from .product import SessionRegistry

app=FastAPI(title='Bayesian Temporal Guardrails',version='0.6.0',description='CPU-only experimental temporal policy API; unauthenticated development mode')
registry=SessionRegistry(capacity=200)

class PolicyInput(BaseModel):
    name:str=Field(min_length=1,max_length=64)
    formula:str=Field(min_length=1,max_length=1024)

class StartRequest(BaseModel):
    session_id:str=Field(min_length=1,max_length=128)
    tool_budget:int=Field(default=40,ge=1,le=100000)
    policies:list[PolicyInput]|None=None

class EventRequest(BaseModel):
    kind:str
    doc_id:str|None=None
    docs:list[str]|None=None
    valid:bool=True
    commit:bool=False

@app.get('/health')
def health():return {'ok':True,'version':'0.6.0','cpu':True}

@app.post('/sessions')
def start(data:StartRequest):
    try:return registry.start(data.session_id,tool_budget=data.tool_budget,
            policies={x.name:x.formula for x in data.policies} if data.policies else None)
    except ValueError as ex:raise HTTPException(status_code=409,detail=str(ex)) from ex

@app.post('/sessions/{session_id}/events')
def event(session_id:str,data:EventRequest):
    try:
        return registry.event(session_id,data.kind,commit=data.commit,doc_id=data.doc_id,docs=data.docs,valid=data.valid)
    except KeyError as ex:raise HTTPException(status_code=404,detail=str(ex)) from ex
    except (ValueError,TypeError) as ex:raise HTTPException(status_code=422,detail=str(ex)) from ex

@app.delete('/sessions/{session_id}')
def end(session_id:str):
    try:return {'final_verdict':registry.end(session_id)}
    except KeyError as ex:raise HTTPException(status_code=404,detail=str(ex)) from ex
