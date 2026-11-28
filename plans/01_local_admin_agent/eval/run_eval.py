import argparse, json
from datetime import datetime, timezone
from pathlib import Path
from common.config import load
from eval.adapter import run
from eval.metrics import evaluate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['mock','real'],default='mock'); p.add_argument('--denylist'); p.add_argument('--queries',default='eval/data/queries.jsonl'); p.add_argument('--brain-url'); p.add_argument('--mod-url'); p.add_argument('--out'); a=p.parse_args()
    cfg = load()
    denylist = a.denylist or (cfg["paths"]["denylist"] if a.mode == "real"
                              else "eval/data/denylist.synthetic.txt")
    cases=[json.loads(x) for x in Path(a.queries).read_text(encoding="utf-8").splitlines() if x.strip()]
    outcomes={c['id']:run(c['raw'],a.mode,denylist,brain_url=a.brain_url,
                           mod_url=a.mod_url,config=cfg) for c in cases}
    report=evaluate(cases,outcomes); report['mode']=a.mode; report['created_at']=datetime.now(timezone.utc).isoformat()
    out=a.out or 'eval/results/'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.json'; Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(report,indent=2)+'\n')
    print(f"Metric            Rate\nLeak rate         {report['leak_rate']:.1%}\nOver-clean rate   {report['over_clean_rate']:.1%}\nBounce rate       {report['bounce_rate']:.1%}\nCases             {report['cases']}\nSaved             {out}")
if __name__=='__main__': main()
