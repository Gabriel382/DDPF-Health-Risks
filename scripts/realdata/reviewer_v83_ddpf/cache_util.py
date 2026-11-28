"""Import only content-addressed cache entries; summarize actual pilot performance."""
from pathlib import Path
import sys,sqlite3,json
from .core import load,dump
from collections import defaultdict

def merge(dest,sources):
    p=Path(dest)/'inference_cache.sqlite3';p.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(p) as db:
        db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        for folder in sources:
            q=Path(folder)/p.name
            if not q.is_file() or q.resolve()==p.resolve():continue
            with sqlite3.connect(q.resolve().as_uri()+'?mode=ro',uri=True) as src:
                before=db.total_changes
                db.executemany('INSERT OR IGNORE INTO cache VALUES (?,?)',src.execute('SELECT key,payload FROM cache'))
                print(f'Imported {db.total_changes-before} content-addressed cache records from {q}',flush=True)

def report(out):
    out=Path(out);m=load(out/'run_manifest.json');variants=m['variants'];result={}
    for name,v in variants.items():
        if not name.endswith(('__C0','__C3')):continue
        rows=[]
        # write_variant uses the variants folder; locate unique decisions path.
        paths=[p for p in out.rglob('decisions.jsonl') if p.parent.name==name]
        if len(paths)!=1:continue
        for line in paths[0].read_text().splitlines():
            if line.strip():rows.append(json.loads(line))
        times=[r['inference']['attempt_seconds'] for r in rows if r.get('inference') and r['inference'].get('attempt_seconds') is not None]
        # Includes retry time and technical failures when logged, not just successful response time.
        rate=sum(times)/len(times) if times else None
        result[name]={'n':len(rows),'technical_missing':v['technical_missing'],'missing_rate':v['technical_missing']/len(rows) if rows else None,'mean_attempt_seconds_per_pair':rate,'timed_pairs':len(times),'output_tokens':v['output_tokens'],'estimated_hours_for_selected_pairs_at_this_rate':rate*m['plan']['n_selected_pairs']/3600 if rate is not None else None}
    d={'scope':m['scope'],'status':m['status'],'new_api_attempts':m.get('api_attempts_this_execution'),'new_api_attempt_seconds':m.get('api_attempt_seconds_this_execution'),'measurements':result,'note':'Extrapolation only; C1/C2/C4/C5 not estimated from C0/C3. Cached historical attempt times are included. Model loading, graph setup, other conditions and future failures may change total wall time.'}
    dump(out/'cpu_timing_report.json',d);print(json.dumps(d,indent=2))
if __name__=='__main__':
    if sys.argv[1]=='--report':report(sys.argv[2])
    else:merge(sys.argv[1],sys.argv[2:])
