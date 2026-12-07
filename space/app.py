"""Hugging Face Space — no model/API/network required for inference."""
import json,traceback
import gradio as gr
from bayesguard import AgenticRAGGuard,ExactLTLfPolicy,ContinuousBayesianLTLfGuard
from bayesguard.fast import Config

EXAMPLE=json.dumps([
  {'kind':'search','docs':['DOC_A','DOC_B']},
  {'kind':'open','doc_id':'DOC_A'},
  {'kind':'answer','docs':['DOC_A','DOC_B']}
],indent=2)

def replay(txt,budget,enforce):
    try:
        data=json.loads(txt)
        if not isinstance(data,list) or len(data)>200:raise ValueError('expected a list of at most 200 events')
        g=AgenticRAGGuard(tool_budget=int(budget))
        output=[]
        for n,row in enumerate(data):
            if not isinstance(row,dict):raise ValueError('events must be objects')
            kind=row['kind']
            kw={k:row[k] for k in ('docs','doc_id','valid') if k in row}
            v=g.check(kind,**kw)
            commit=not (enforce and not v['allow'])
            if commit:g.commit(kind,**kw)
            output.append({'step':n+1,'event':kind,'allow':v['allow'],'committed':commit,'violations':v['violations']})
        return json.dumps({'events':output,'final':g.finalize()},indent=2)
    except Exception as e:return json.dumps({'error':str(e)})

def formula_demo(formula,trace_text):
    try:
        x=json.loads(trace_text)
        if not isinstance(x,list) or len(x)>100:raise ValueError('trace list max 100')
        m=ExactLTLfPolicy(formula,max_states=128)
        result=[]
        for t,flags in enumerate(x):
            v=m.commit(flags)
            result.append({'turn':t+1,'monitor':v.status,'if_end_now_satisfied':v.if_ended_now})
        return json.dumps({'trace':result,'final':m.finalize().if_ended_now},indent=2)
    except Exception as e:return json.dumps({'error':str(e)})

def bayesian_demo(formula,score_text,method):
    try:
        scores=json.loads(score_text)
        if not isinstance(scores,list) or not 1<=len(scores)<=32:raise ValueError('1–32 scores required')
        g=ContinuousBayesianLTLfGuard(formula,config=Config(method=method,quadrature_order=3,samples=256))
        out=[]
        for i,score in enumerate(scores):
            r=g.commit(float(score),{})
            out.append({'step':i+1,'score':score,'mean_risk':round(r.mean_risk,5),'epistemic_var':round(r.epistemic_variance,7),'decision':r.action})
        return json.dumps({'results':out,'note':'Illustrative uncalibrated Beta emissions. NOT a safety guarantee.'},indent=2)
    except Exception as e:return json.dumps({'error':str(e)})

with gr.Blocks(title='Bayesian Temporal Guardrails — CPU Demo') as demo:
    gr.Markdown('# Bayesian Temporal Guardrails\n**Structured agent/workflow policies + uncertainty-aware temporal monitoring. CPU-only.** No hosted LLM or external detector is used. Research prototype, not a certified security boundary.')
    with gr.Tab('Agentic RAG / provenance'):
        gr.Markdown('Strict default policy: cite only documents that were **opened**, not merely retrieved. This is optional and may reject valid snippet-backed citations.')
        tr=gr.Code(value=EXAMPLE,language='json',label='Agent event sequence')
        with gr.Row():
            budget=gr.Number(value=40,label='Tool budget',precision=0)
            enforce=gr.Checkbox(value=False,label='Enforce (reject prohibited events); otherwise audit')
        b=gr.Button('Run audit / enforcement',variant='primary')
        out=gr.Code(label='Policy decisions',language='json')
        b.click(replay,[tr,budget,enforce],[out])
    with gr.Tab('Arbitrary LTLf'):
        form=gr.Textbox(value='G(request -> F completed)',label='LTLf formula')
        trace=gr.Code(value='[{"request":true,"completed":false},{"request":false,"completed":true}]',language='json',label='Boolean event flags')
        bt=gr.Button('Compile & replay')
        oo=gr.Code(label='Results',language='json')
        bt.click(formula_demo,[form,trace],[oo])
    with gr.Tab('Bayesian continuous scores'):
        gr.Markdown('Demonstration only: the prior and emission parameters here are **illustrative, not independently calibrated**. Real deployments must supply detector-specific likelihoods.')
        formb=gr.Textbox(value='G(!unsafe)',label='LTLf formula')
        scores=gr.Code(value='[0.11, 0.34, 0.91]',language='json',label='Continuous sensor scores')
        method=gr.Dropdown(choices=['quadrature','sampling','adf','variational','laplace','unscented','moments'],value='unscented',label='Inference backend')
        bb=gr.Button('Run Bayesian monitor')
        ob=gr.Code(label='Posterior risk and decisions',language='json')
        bb.click(bayesian_demo,[formb,scores,method],[ob])
    gr.Markdown('For observed access control, always enforce hard authorization checks separately. Bayesian posterior thresholds are not security guarantees.')

if __name__=='__main__':demo.launch(server_name='0.0.0.0',server_port=7860)
