"""Offline CLI for JSONL trace auditing. No external services are needed."""
import argparse,json,sys
from .product import AgenticRAGGuard

def main(argv=None):
    p=argparse.ArgumentParser(description='Replay structured agentic RAG events through exact LTLf policies')
    p.add_argument('jsonl',help='JSONL events with kind, docs/doc_id, optional valid')
    p.add_argument('--tool-budget',type=int,default=40)
    p.add_argument('--config',help='optional YAML policy file, as in examples/policies.yaml')
    p.add_argument('--enforce',action='store_true',help='reject and do not commit prohibited events; default is full audit replay')
    a=p.parse_args(argv)
    g=AgenticRAGGuard.from_yaml(a.config) if a.config else AgenticRAGGuard(tool_budget=a.tool_budget)
    try:
        with open(a.jsonl,encoding='utf8') as f:
            for i,line in enumerate(f,1):
                if not line.strip():continue
                e=json.loads(line)
                if not isinstance(e,dict):raise ValueError('event must be JSON object')
                kind=e.pop('kind');flags={k:v for k,v in e.items() if k in ('doc_id','docs','valid','tool_increment')}
                p=g.check(kind,**flags)
                committed=not a.enforce or p['allow']
                if committed:g.commit(kind,**flags)
                print(json.dumps({'line':i,'event':kind,'allow':p['allow'],'committed':committed,'violations':p['violations']}))
        print(json.dumps({'final_verdict':g.finalize(),'tool_actions':g.tool_actions}))
    except (ValueError,TypeError,KeyError) as ex:
        print(f'Error: {ex}',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
