"""Hand-back rules compared on eval --log-signals output: time cap, hand stall, chunk disagreement, progress plateau.
  python policy/explore_rules.py DIR   (explore ideas 1 and 3, Nov 29). A rule firing before success counts as a lost success."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from policy.explore_signals import load, stall_time, done_time
eps = load(sys.argv[1:])
def dis_time(e, thr, k=5, start=160):
    s=[r for r in e["signals"] if "dis" in r]
    for i in range(k, len(s)):
        if s[i]["t"]>=start and np.mean([r["dis"] for r in s[i-k:i]])>thr: return s[i]["t"]
    return None
def evaluate(name, fn):
    out=[]
    for task in sorted({e["task"] for e in eps})+["pooled"]:
        E=[e for e in eps if task=="pooled" or e["task"]==task]
        base=sum(e["steps"] for e in E); used=0; lost=0; succ=sum(e["success"] for e in E)
        for e in E:
            t=fn(e)
            if t is not None and t<e["steps"]:
                used+=t; lost+=e["success"]
            else: used+=e["steps"]
        out.append(f"{task[:10]} lost {lost}/{succ} steps {used/base:.2f}")
    print(f"{name:28s}", " | ".join(out))
for c in (300,400): evaluate(f"cap {c}", lambda e,c=c: c)
for w in (80,120,160): evaluate(f"stall {w}", lambda e,w=w: stall_time(e,w))
evaluate("stall120 or cap400", lambda e: min([x for x in (stall_time(e,120),400) if x is not None]))
for thr in (0.15,0.25,0.4): evaluate(f"dis>{thr}", lambda e,thr=thr: dis_time(e,thr))
if all("prog" in r for e in eps for r in e["signals"]):
    def plateau(e, W=160, d=0.05, start=200):
        s=e["signals"]; ts=np.array([r["t"] for r in s]); p=np.array([r["prog"] for r in s])
        for i in range(len(s)):
            if ts[i]<start: continue
            j=np.searchsorted(ts, ts[i]-W)
            if p[i]-p[j] < d and p[i] < 0.8: return int(ts[i])
        return None
    for W in (120,160,240): evaluate(f"progress plateau {W}", lambda e,W=W: plateau(e,W))
    evaluate("plateau160 or cap400", lambda e: min([x for x in (plateau(e,160),400) if x is not None]))
