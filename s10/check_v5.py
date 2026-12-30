"""Rebuild the offline S10 comparison; run from the simulation folder."""
from pathlib import Path
import csv
import sys
import numpy as np
from gait_v5 import TurningMode
import blocked, transitions, obstacle, evaluate, holdout, startup, yaw_check

CASES=[('flat',0,1),('mass+1kg',1,1),('friction80',0,.8),('friction120',0,1.2)]

def blocks(src):
    with src.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==4800
    for height in (0.,.02,.06,.10):
        subset=[r for r in rows if float(r['height'])==height and r['controller']=='candidate']
        mixes=np.array([float(r['mix']) for r in subset])
        assert len(mixes)==600 and np.max(mixes)>.99
        release=np.flatnonzero(mixes[np.argmax(mixes):]==0.)
        if height:
            assert len(release)>0
            index=release[0]+np.argmax(mixes)
            assert np.all(mixes[index:]==0.)
            print('height',height,'released at',subset[index]['time'])
        else:
            assert not len(release)
        print('height',height,'final dx',subset[-1]['dx'])

def run(path,mode=TurningMode,version='v5'):
    path.mkdir(exist_ok=True,parents=True)
    def record(stem,write):
        dst=path/(stem+'-'+version+'.csv')
        print(dst,flush=True)
        with dst.open('w',newline='') as f:
            write(f)
        return dst
    blocks(record('blocked',lambda f:blocked.paired(mode,f)))
    record('transitions',lambda f:transitions.paired(mode,f))
    record('obstacle',lambda f:obstacle.paired(mode,f))
    record('candidate',lambda f:evaluate.experiment(mode,CASES,f))
    record('startup',lambda f:startup.run(f,mode))
    record('holdout',lambda f:holdout.run(mode,f))
    if mode is TurningMode:
        record('yaw',yaw_check.run)
if __name__=='__main__':
    run(Path(sys.argv[1] if len(sys.argv)>1 else 'replay'))
