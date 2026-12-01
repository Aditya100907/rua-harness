"""Per-episode failure features of HexaShell agent-alone records (William's baseline).

Usage: python3 scripts/hexashell_agent_alone_analysis.py results/parts/william_baseline out.json
Reads <root>/<run>/<Task>_s<seed>-*/{result.json,events.jsonl,states.jsonl,cells.jsonl}; prints one line per
episode and writes all features as JSON. Distances are to the model's own SAM 3 measure center closest to its
executed goto targets (no simulator truth in these records). See docs/hexashell_agent_alone_failures.md.
"""
import json,glob,os,sys,math,collections
root=sys.argv[1]
rows=[]
def d(a,b): return math.dist(a[:3],b[:3])
for ep in sorted(glob.glob(root+'/*/*_s*-*')):
    r={'dir':ep.split(root+'/')[1]}
    rp=ep+'/result.json'
    if not os.path.exists(rp) or os.path.getsize(rp)==0: r['incomplete']=True; rows.append(r); continue
    R=json.load(open(rp))
    r.update(task=R['task'],seed=R['seed'],split=R['split'],layout=(R['layout_id'],R['style_id']),instr=R['instruction'],success=R['success'],end=R['end'],status=(R.get('finish') or {}).get('status'),turns=R['turns'],step=R['step'],limit=R['step_limit'],sec=R['seconds'],tok=R['tokens'],calls=R['robot_calls'],errors=R['errors'])
    ev=[json.loads(l) for l in open(ep+'/events.jsonl') if l.strip()]
    meas=[e for e in ev if e['kind']=='measure' and e.get('found')]
    gotos=[e for e in ev if e['kind']=='goto' and not e.get('dry_run')]
    dry=[e for e in ev if e['kind']=='goto' and e.get('dry_run')]
    res=[g.get('result') or {} for g in gotos]
    r['goto']=len(gotos); r['dry']=len(dry)
    r['blocked']=sum(bool(x.get('blocked')) for x in res); r['reached']=sum(bool(x.get('reached')) for x in res)
    r['stalled']=sum(bool(x.get('stalled')) for x in res); r['atlimit']=sum(bool(x.get('at_limit')) for x in res)
    r['unreach']=sum(not (x.get('reach') or {}).get('ok',True) for x in res+[g.get('result') or {} for g in dry])
    drv=[e for e in ev if e['kind']=='drive']; r['drive']=len(drv); r['drive_blocked']=sum(bool((e.get('result') or {}).get('blocked')) for e in drv)
    r['grip_close']=sum(1 for e in ev if e['kind']=='gripper' and e.get('opening',1)<0.5)
    r['nudge']=sum(1 for e in ev if e['kind']=='nudge')
    r['sam3']=sum(1 for e in ev if e['kind']=='sam3')
    r['finish_reasons']=collections.Counter(e.get('finish_reason') for e in ev if e['kind']=='request')
    r['req_fail']=sum(1 for e in ev if e['kind']=='request' and e.get('status')!=200)
    # aim point: measured center nearest the real goto targets
    st=[json.loads(l) for l in open(ep+'/states.jsonl') if l.strip()] if os.path.exists(ep+'/states.jsonl') else []
    tcps=[s['tcp'] for s in st if 'tcp' in s]
    if meas and gotos and tcps:
        cs=[m['center'] for m in meas]
        def score(c): return sorted(d(c,g['target']) for g in gotos)[0]
        aim=min(cs,key=score)
        r['aim']=[round(x,3) for x in aim]; r['aim_goto_gap']=round(score(aim),3)
        r['min_d']=round(min(d(t,aim) for t in tcps),3); r['end_d']=round(d(tcps[-1],aim),3)
    # call sequence
    seq=[]
    for l in (open(ep+'/cells.jsonl') if os.path.exists(ep+'/cells.jsonl') else []):
        c=json.loads(l)
        names=[k['name'] for k in c.get('calls',[])]
        seq.append(names); 
    r['cells']=len(seq); r['cell_err']=0
    for l in (open(ep+'/cells.jsonl') if os.path.exists(ep+'/cells.jsonl') else []):
        c=json.loads(l)
        if c.get('error'): r['cell_err']+=1
    r['seq']=seq
    rows.append(r)
json.dump(rows,open(sys.argv[2],'w'),default=str,indent=0)
for r in rows:
    if r.get('incomplete'): print(r['dir'],'INCOMPLETE'); continue
    print(r['dir'][:45],r['split'],r['layout'],r['success'],r['end'],r['status'],'t',r['turns'],'st',f"{r['step']}/{r['limit']}",r['sec'],'goto',r['goto'],'dry',r['dry'],'blk',r['blocked'],'reach',r['reached'],'lim',r['atlimit'],'unr',r['unreach'],'drv',r['drive'],r['drive_blocked'],'grip',r['grip_close'],'nud',r['nudge'],'aim',r.get('aim'),r.get('aim_goto_gap'),'min',r.get('min_d'),'end',r.get('end_d'),'cerr',r['cell_err'],dict(r['finish_reasons']),r['errors'][:1])
