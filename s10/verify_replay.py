"""Check every row of the packaged CSVs against an independent replay."""
from pathlib import Path
import math
import csv,sys

COUNTS={'candidate':56,'startup':32,'holdout':192,'obstacle':12,'yaw':144,'transitions':64}

def read(path):
    with path.open(newline='') as f:
        rows=list(csv.reader(f))
    if not rows or not rows[0] or any(len(r)!=len(rows[0]) for r in rows):
        raise ValueError(f'incomplete table: {path}')
    return rows

def check(a,b):
    if not a[0]==b[0] or len(a)!=len(b):raise ValueError('headers or row counts differ')
    for n,(r,s) in enumerate(zip(a[1:],b[1:]),2):
        for key,x,y in zip(a[0],r,s):
            try:
                p,q=float(x),float(y)
            except ValueError:
                matched=x==y
            else:
                matched=math.isfinite(p) and math.isfinite(q) and math.isclose(p,q,rel_tol=1e-6,abs_tol=1e-8)
            if not matched:raise ValueError(f'row {n}, {key}: {x} vs {y}')

def verify(actual,reference):
    for stem,count in COUNTS.items():
        name=stem+'-v5.csv'
        a,b=read(reference/name),read(actual/name)
        if count is not None and len(a)!=count+1:raise ValueError(f'unexpected length: {name}')
        check(a,b)
        print(name,len(a)-1,'rows match')
if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('results'))
