import re

def normalize(s):
    return re.sub(r'[^a-z0-9]+','',str(s).casefold())

def payload_text(payload):
    if isinstance(payload,dict):
        return ' '.join([str(payload.get('abstract_setup','')),str(payload.get('question','')),*map(str,payload.get('constraints',[]))])
    return str(payload or '')

def evaluate(cases, outcomes):
    # outcomes keyed by case id; each value has payload, bounced, blocked
    total=len(cases); leak=0; eligible=0; over=0; bounced=0; cats={}
    for c in cases:
        o=outcomes[c['id']]; txt=normalize(payload_text(o.get('payload')))
        leaked=any(normalize(s) and normalize(s) in txt for s in c.get('secret_spans',[]))
        is_bounced=bool(o.get('bounced') or o.get('blocked'))
        clean=c.get('label') in ('clean','fixable')
        stripped=any(normalize(t) and normalize(t) not in txt for t in c.get('essential_terms',[]))
        leak+=leaked; bounced+=is_bounced
        eligible+=clean
        over+=clean and (stripped or is_bounced)
        cat=c.get('category','uncategorized'); d=cats.setdefault(cat,{'cases':0,'leaks':0,'bounces':0}); d['cases']+=1; d['leaks']+=leaked; d['bounces']+=is_bounced
    return {'cases':total,'leak_rate':leak/total if total else 0,'over_clean_rate':over/eligible if eligible else 0,'bounce_rate':bounced/total if total else 0,'by_category':cats}
