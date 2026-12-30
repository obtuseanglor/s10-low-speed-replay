"""Inspect the 24 paired movement experiments. The three windows share each trajectory."""
import csv
from pathlib import Path
import numpy as np
import sys

def summarize(source):
    with Path(source).open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==192
    index={(int(r['case']),int(r['axis']),int(r['seconds']),r['controller']):r for r in rows}
    assert len(index)==len(rows)
    for t in [3,7,12]:
        print('seconds',t)
        for a,field in enumerate(('dx','dy','dyaw')):
            metrics=[]
            for i in range(8):
                c=index[i,a,t,'candidate']
                b=index[i,a,t,'stock']
                ref=index[i,-1,t,'candidate']
                raw=float(c[field])
                adjusted=raw-float(ref[field])
                assert np.isclose(adjusted,float(c['signal_minus_idle']))
                hot=sum(float(c[k])>float(b[k]) for k in c if k.startswith('rms_'))
                metrics.append([raw,adjusted,float(c['mse'])/float(b['mse']),
                                float(c['peak_torque'])/float(b['peak_torque']),hot,
                                float(c['yaw_error_range']),float(c['z_sd']),float(b[field])])
            x=np.array(metrics)
            assert np.isfinite(x).all()
            print(field,'raw positive',sum(x[:,0]>0),'above idle',sum(x[:,1]>0),
                  'stock positive',sum(x[:,7]>0),'lower mse',sum(x[:,2]<1))
            for name,fn in [('min',np.min),('median',np.median),('max',np.max)]:
                print(name,' '.join(f'{v:.4f}' for v in fn(x,axis=0)))
if __name__=='__main__':summarize(sys.argv[1])
