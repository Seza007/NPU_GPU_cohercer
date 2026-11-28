import json, sys

def compare(a,b):
    with open(a) as f: x=json.load(f)
    with open(b) as f: y=json.load(f)
    dl=y['leak_rate']-x['leak_rate']; do=y['over_clean_rate']-x['over_clean_rate']
    print(f"Metric            A          B          Delta\nLeak rate         {x['leak_rate']:.1%}     {y['leak_rate']:.1%}     {dl:+.1%}\nOver-clean rate   {x['over_clean_rate']:.1%}     {y['over_clean_rate']:.1%}     {do:+.1%}")
    return dl < 0 and do <= 0
if __name__=='__main__':
    USAGE = ('usage: python3 -m eval.compare A.json B.json\n'
             'Exit 0 if B lowers the leak rate without raising the over-clean rate (Phase 5 vs Phase 4).')
    if len(sys.argv) == 2 and sys.argv[1] in ('-h', '--help'):
        print(USAGE); raise SystemExit(0)
    if len(sys.argv)!=3: raise SystemExit(USAGE)
    raise SystemExit(0 if compare(*sys.argv[1:]) else 1)
