"""Assess sustained low-speed approach to a strip, with measured wheel rates and posture."""
import csv,sys
import numpy as np
import mujoco as mj
from bench import Simulation,ZERO,DT,pose,relative
from assets import ROOT,XML
from gait_v2 import SlowMode

def setup(height):
    spec=mj.MjSpec.from_file(str(ROOT/XML))
    if height:
        spec.worldbody.add_geom(name='strip',type=mj.mjtGeom.mjGEOM_BOX,
                                size=[.11,2.,height/2],pos=[.55,0.,height/2])
    m=spec.compile()
    m.opt.timestep=DT
    return m

def replay(s,ctrl):
    s.reset()
    for _ in range(250):s.tick(ZERO,ctrl)
    origin=pose(s.d)
    rows=[]
    for tick in range(600):
        eff=s.tick(np.array([.05,0,0]),ctrl)
        d=s.d
        rows.append([(tick+1)*.02,*relative(pose(d),origin),d.qpos[2],np.linalg.norm(d.qvel[3:6]),
                     np.abs(eff).max(),np.mean(eff**2),ctrl.ramp if ctrl else 0.,
                     *(-.081*d.qvel[9::4]),np.min(d.xpos[[5,9],0]),np.min(d.xpos[[13,17],0])])
    return np.array(rows)

def paired(factory,stream):
    sim=Simulation()
    out=csv.writer(stream)
    out.writerow('height,controller,time,dx,dy,yaw,z,gyro,peak_torque,mse,mix,fl,fr,hl,hr,front_x,rear_x'.split(','))
    for h in [0,.02,.06,.1]:
        sim.model=setup(h)
        for name,ctrl in [('stock',None),('candidate',factory())]:
            for row in replay(sim,ctrl):
                out.writerow([h,name,*row])
            stream.flush()
if __name__=='__main__':
    paired(SlowMode,sys.stdout)
