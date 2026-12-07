"""Regenerate the compact agentic retrieval-event replay from public data.

Install optional `datasets` and `huggingface_hub` in an Internet-enabled CPU
Python environment. No model inference, no credentials, no GPU. The first 100
records are selected per source parquet; not randomly selected or balanced.
"""
from __future__ import annotations
import argparse,base64,gzip,itertools,json
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

REPO='AmanPriyanshu/tool-reasoning-sft-RESEARCH-rlvr-env-retrieval-source'
REV='e6f949fd0081e727942acc01da27eb0a697eba75'

def read_tag(s,tag):
    txt=s.strip()
    if txt.startswith(f'<{tag}>'):txt=txt[len(tag)+2:]
    if txt.endswith(f'</{tag}>'):txt=txt[:-(len(tag)+3)]
    try:return json.loads(txt.strip())
    except (ValueError,TypeError):return None

def transform(row):
    messages=json.loads(row['messages'])
    searched=set();opened=set();pending=None;tokens=[]
    for msg in messages:
        role=msg.get('role');txt=msg.get('content','')
        if role=='tool_call':
            pending=read_tag(txt,'tool_call')
        elif role=='tool_output' and pending:
            tool=pending.get('name');args=pending.get('arguments') or {}
            data=read_tag(txt,'tool_response');pending=None
            if tool in ('semantic_search','regex_search'):
                if isinstance(data,list):
                    searched.update(str(d['doc_id']) for d in data if isinstance(d,dict) and 'doc_id' in d)
                tokens.append('s')
            elif tool=='open_document':
                doc=str(args.get('doc_id',''))
                found=doc in searched
                ok=isinstance(data,dict) and data.get('doc_id')==doc and 'full_text' in data
                if ok:opened.add(doc)
                tokens.append('o' if found and ok else 'u' if not found else 'f')
            else:tokens.append('x')
        elif role=='answer':
            cited=json.loads(row['cited_doc_ids']) if isinstance(row['cited_doc_ids'],str) else row['cited_doc_ids']
            bad=any(str(x) not in opened for x in cited) if isinstance(cited,list) else False
            tokens.append('z' if bad and not opened else 'b' if bad else 'n' if not opened else 'a')
    return ''.join(tokens)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(Path(__file__).with_name('replay_300_compact.txt')))
    a=p.parse_args()
    rows=[]
    # Stable dataset revision: source data may change without a pin.
    for code,name in enumerate(('nvdocs','search-py','search-js')):
        d=load_dataset(REPO,revision=REV,data_files={'train':name+'.parquet'},split='train',streaming=True)
        for record in itertools.islice(d,100):
            rows.append([code,int(record['status']=='completed'),transform(record)])
    assert len(rows)==300
    raw=json.dumps(rows,separators=(',',':')).encode()
    compressed=base64.b64encode(gzip.compress(raw,compresslevel=9)).decode()
    Path(a.output).write_text(compressed+'\n')
    print('written',a.output,'episodes',len(rows),'events',sum(len(x[2]) for x in rows))

if __name__=='__main__':main()
