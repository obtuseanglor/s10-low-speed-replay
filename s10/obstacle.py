"""Synthetic, level approach to a low rectangular strip. Offline comparison only."""
import csv, sys
import numpy as np
import mujoco as mj
from assets import ROOT,XML
from bench import Simulation, ZERO, pose, DT
from gait_v2 import SlowMode

def model(height):
    path=ROOT/XML
    spec=mj.MjSpec.from_file(str(path))
    spec.worldbody.add_geom(name='strip',type=mj.mjtGeom.mjGEOM_BOX,
                            size=[.11,2.,height/2],pos=[1.2,0.,height/2])
    m=spec.compile()
    m.opt.timestep=DT
    return m

def run(sim,ctrl,approach):
    sim.reset()
    for _ in range(250): sim.tick(ZERO,ctrl)
    points=[]
    for i in range(400):
        eff=sim.tick(np.array([approach if i<100 else .6,0.,0.]),ctrl)
        points.append([*pose(sim.d),sim.d.qpos[2],np.max(np.abs(eff)),
                       np.linalg.norm(sim.d.qvel[3:6]),min(sim.d.xpos[[5,9,13,17],0])])
    return np.array(points)

def paired(factory,stream):
    s=Simulation()
    out=csv.writer(stream)
    out.writerow('height_m,approach,controller,end_x,end_y,end_yaw,minimum_z,peak_torque,peak_gyro,rear_wheel_min_x_end,cleared'.split(','))
    for height in (.02,.06,.10):
        s.model=model(height)
        for approach in (.6,.05):
            stock=run(s,None,approach)
            test=run(s,factory(),approach)
            if approach==.6:
                np.testing.assert_array_equal(test,stock)
            for label,r in [('stock',stock),('candidate',test)]:
                out.writerow([height,approach,label,*r[-1,:3],min(r[:,3]),max(r[:,4]),max(r[:,5]),r[-1,6],
                              int(r[-1,6]>1.31+.081 and abs(r[-1,1])<1.7)])
                stream.flush()

if __name__=='__main__':paired(SlowMode,sys.stdout)
