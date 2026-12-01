"""Prespecified finite-grid launcher with clean worker processes for RSS measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict,replace
import json
import subprocess
import sys
from .ring_runs import Case

def grid(group):
    base=Case()
    arms=("A","G")
    if group=="train":
        for n,cap in ((6,4),(6,8),(8,8),(8,16),(10,20)):
            for arm in arms:
                for h in ((.3,.15,.075,.0375) if n==6 and cap==8 else (.3,.15)):
                    yield replace(base,n=n,cap=cap,arm=arm,work=min(48,max(16,cap*2)),h=h,budget=100)
        for arm in arms:
            for metric in (("identity","product","pair") if arm=="A" else ("identity","product","pair","jacobi")):
                yield replace(base,arm=arm,metric=metric,T=2.,h=.15)
            for scheme in ("rk4","midpoint"):
                for warm in (True,False):
                    yield replace(base,arm=arm,scheme=scheme,warm=warm,T=2.,h=.15)
            for h in (.15,.075):
                yield replace(base,arm=arm,h=h,initial_cap=2,T=8.)
        return
    if group=="cross":
        for n,cap,work in ((6,8,16),(8,4,16),(8,16,32),(10,24,48),(12,24,48)):
            for arm in arms:
                for h in ((.15,.075) if n<=10 else (.15,)):
                    yield replace(base,n=n,cap=cap,arm=arm,work=work,h=h,metric="cross",group="cross",budget=125)
        for arm in arms:
            for metric in ("chain1","chain2","lowcross"):
                yield replace(base,arm=arm,cap=4,metric=metric,T=2.,h=.15,group="cross")
        return
    if group=="strict":
        for arm in arms:
            for tol in (.001,.0001):
                for t in (.5,8.):
                    yield replace(base,arm=arm,T=t,h=.25,strict=tol,group="strict",budget=120)
        return
    if group=="selected":
        for n,cap,work in ((6,8,16),(8,16,32),(10,24,32),(12,32,48),(14,32,48)):
            for alpha in ((.15,.46,.8) if n<=10 else (.15,.44,.8)):
                for arm in arms:
                    for h in ((.15,.075) if n<=8 and alpha==.46 else (.15,)):
                        yield replace(base,arm=arm,alpha=alpha,n=n,cap=cap,work=work,h=h,
                                      metric="cross" if arm=="A" else "product",
                                      group=group,budget=55 if n<=10 else 45)
        return
    if group=="certfine":
        for n,h,T,tol in ((6,.12,8.,1e-5),(8,.15,.5,1e-4),(8,.15,8.,1e-4)):
            for arm in arms:
                yield replace(base,n=n,cap=2**(n//2),work=2**(n//2),arm=arm,h=h,T=T,strict=tol,
                              metric="cross" if arm=="A" else "product",budget=90,group=group)
        return
    if group=="frontier":
        for n,cap,work,h in ((10,32,32,.15),(10,32,32,.075),(12,32,48,.15),(12,32,48,.075),(14,40,56,.15)):
            for arm in arms:
                yield replace(base,n=n,cap=cap,arm=arm,work=work,h=h,metric="cross" if arm=="A" else "product",
                              budget=120 if n<14 else 90,group=group)
        return
    if group=="held":
        for n,cap,work in ((6,8,16),(8,16,32),(10,24,48),(12,24,48),(14,32,64)):
            for alpha in ((.15,.44,.46,.8) if n<=10 else (.15,.44,.8)):
                for arm in arms:
                    for h in ((.15,.075) if n<=8 else (.15,)):
                        yield replace(base,arm=arm,alpha=alpha,n=n,cap=cap,work=work,h=h,
                                      group="held",budget=65 if n<=10 else 55)
        return
    if group=="large":
        for n in (16,20,24,32):
            for arm in arms:
                yield replace(base,arm=arm,n=n,cap=4,work=12,h=.2,T=8.,rtol=1e-5,iterations=16,budget=18,group="large")
        return
    if group=="repeats":
        for n,cap in ((6,8),(8,8)):
            for arm in arms:
                for rep in range(1,4):
                    yield replace(base,arm=arm,n=n,cap=cap,h=.15,T=2.,repeat=rep,group=group)
        return
    raise ValueError(group)

def dispatch(c):
    cmd=[sys.executable,"-m","transition_tdvp.optimized_comparison.ring_runs",json.dumps(asdict(c))]
    subprocess.run(cmd,check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("group",nargs="+");p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    cases={c.name:c for group in a.group for c in grid(group)}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(dispatch,cases.values()))
