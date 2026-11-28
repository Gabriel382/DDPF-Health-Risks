"""Mock real HTTP protocol and CLI; no live graph/model required."""
import sys,os,subprocess,tempfile,json,threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
root=Path(__file__).resolve().parents[2];env=dict(os.environ,PYTHONPATH=str(root),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
class Handler(BaseHTTPRequestHandler):
    calls=0
    def log_message(self,*args):pass
    def reply(self,v):
        data=json.dumps(v).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        self.reply({'version':'0.40.18'} if self.path=='/api/version' else {'models':[{'name':'qwen3:4b','digest':'fixture'},{'name':'gemma3:4b','digest':'fixture2'},{'name':'embeddinggemma:latest','digest':'embeddingfixture'}]})
    def do_POST(self):
        x=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=='/api/embed':self.reply({'embeddings':[[1.,2.,3.]]});return
        assert 'DON233' not in json.dumps(x);assert x['format']['properties']['r']['enum']==list(range(5));assert x['options']['num_thread']==20
        Handler.calls+=1
        self.reply({'message':{'content':json.dumps({'r':2,'s':2,'c':80,'e':[],'w':'fixture'})},'done_reason':'stop','prompt_eval_count':100,'eval_count':20,'total_duration':1000})
s=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=s.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory() as d:
    r=Path(d);p=r/'outputs/realdata/reconstructed_observations.jsonl';p.parent.mkdir(parents=True)
    rows=[{'observation_id':f'Journal_COVID::wkg:{i}','country_name':f'Country {i}','country_id':f'wkg:{i}','source':'Journal_COVID','disease_label':'0','top_concepts':[{'id':'C0000001','name':'Fever','intensity':3}], 'relation_dates':['2019-11' if i<2 else '2019-12'],'provenance':{'entity_granularity':'country_by_source'}} for i in range(4)]
    p.write_text('\n'.join(map(json.dumps,rows)))
    ont=r/'ontology.owl';ont.write_text('<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>')
    out=r/'run'
    cmd=[sys.executable,'-m','scripts.realdata.reviewer_v83_ddpf.runner','--root',d,'--config',str(root/'configs/reviewer_v83_ddpf/cpu.json'),'--models','qwen3:4b','gemma3:4b','--conditions','C0','C3','--ontology',str(ont),'--sample-pairs','3','--full','--exploratory','--out',str(out),'--ollama-url',f'http://127.0.0.1:{s.server_port}']
    for i in range(2):
        z=subprocess.run(cmd,env=env,capture_output=True,text=True);assert z.returncode==0,z.stderr+z.stdout
        m=json.loads((out/'run_manifest.json').read_text());assert m['status']=='COMPLETE',m
        assert m['n_pairs_run']==3
        assert m['plan']['max_main_calls']==12
        assert m['new_llm_calls']>0 if i==0 else m['new_llm_calls']==0
    z=subprocess.run([sys.executable,'-m','scripts.realdata.reviewer_v83_ddpf.cache_util','--report',str(out)],env=env,capture_output=True,text=True);assert z.returncode==0,z.stderr+z.stdout
    report=json.loads((out/'cpu_timing_report.json').read_text());assert len(report['measurements'])==4,report
    print('CLI compact CPU inference, two model families, deterministic sample, explicit ontology, resume and timing report: PASS')
s.shutdown()
