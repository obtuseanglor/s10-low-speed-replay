"""Compare only the changed rotation controller in the same out-of-sample scenarios."""
from holdout import CASES,WINDOWS,replay
from bench import Simulation
from gait_v3 import CycleMode
from gait_v5 import TurningMode
import numpy as np
import mujoco as mj
import sys,csv

def run(stream):
    writer=csv.writer(stream)
    s=Simulation()
    m=s.model
    mass=m.body_mass[1]
    mu=m.geom_friction.copy()
    writer.writerow(['case','cmd','secs','mode','dx','dy','yaw','range','zsd','peak','mse']+
                    ['rms_'+m.actuator(i).name for i in range(m.nu)])
    for i,(payload,friction,angle,warm) in enumerate(CASES):
        m.body_mass[1]=mass+payload
        m.geom_friction[:,0]=mu[:,0]*friction
        mj.mj_setConst(m,s.d)
        for v in [.05,-.05]:
            for label,factory in [('stock',lambda:None),('v3',CycleMode),('v5',TurningMode)]:
                result=replay(s,angle,warm,np.array([0.,0.,v]),factory())
                for t in WINDOWS:
                    arr=result[t]
                    assert np.isfinite(arr).all()
                    writer.writerow([i,v,t,label,*arr])
                stream.flush()
if __name__=='__main__':run(sys.stdout)
