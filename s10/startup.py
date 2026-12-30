"""Offline stand-up replay using the SDK's two cubic stages and command scales.

Assume an initially stationary crouch. This does not execute DDS, hardware or
the scheduler. The same 1 kHz physics loop tracks both stand-up stages.
"""
import copy
import csv
import sys
import numpy as np
import mujoco as mj
from bench import Simulation, DT, ZERO, pose, relative
from gait_v3 import CycleMode

SCALES = np.array([1.5,.5,.6],dtype='f')

def leg_pose(height):
    a=np.arccos(height/.36)
    return np.repeat([1.,1.,-1.,-1.],4)*np.tile([0.,-a,2*a,0.],4)

def ease(t):
    u=np.clip(t/2,0.,1.)
    return (3.-2.*u)*u*u

def ref(t,initial):
    if t<=2:
        delta=leg_pose(.08)-initial
        return initial+delta*ease(t),delta*1.5*t*(1-t/2)
    def target(x):
        return leg_pose(.08+.2*ease(x-2))
    q=target(t)
    return q,(target(t+.005)-q)/.005

def prepare(sim,height):
    sim.reset()
    d,m=sim.d,sim.model
    init=leg_pose(height)
    d.qpos[7:]=init
    mj.mj_forward(m,d)
    wheels=[i for i in range(m.ngeom) if m.geom_contype[i] and
            m.body(m.geom_bodyid[i]).name.endswith("wheel")]
    assert len(wheels)==4
    d.qpos[2]+=.001-min(d.geom_xpos[i,2]-m.geom_size[i,0] for i in wheels)
    mj.mj_forward(m,d)
    kp=np.tile([120.,120.,120.,0.],4)
    kd=np.tile([2.,2.,2.,0.],4)
    for i in range(round(4/DT)+1):
        t=i*DT
        q,v=ref(t,init)
        if t>2:
            kd[3::4]=1.
        d.ctrl[:]=kp*(q-d.qpos[7:])+kd*(v-d.qvel[6:])
        mj.mj_step(m,d)
    assert d.qpos[2]>.2 and np.isfinite(d.qpos).all()
    return d.qpos[2]

def run(stream, factory=CycleMode):
    out=csv.writer(stream)
    out.writerow("crouch,stand_z,controller,mode,axis,raw_command,policy_command,dx,dy,dyaw,signal_minus_idle,peak_torque,mse,z_sd".split(','))
    sim=Simulation()
    for h in (.10,.15):
        stand=prepare(sim,h)
        for _ in range(250):
            sim.tick(ZERO)
        saved=sim.d
        action=sim.prev.copy()
        k=sim.k
        start=pose(saved)
        for mode in ('physical','raw'):
            for axis in (-1,0,1,2):
                raw=(ZERO if axis<0 else np.eye(3)[axis]*.05).astype('f')
                if mode=='physical':
                    raw/=SCALES
                cmd=(raw*SCALES).astype(float)
                for name,controller in [('stock',None),('candidate',factory())]:
                    sim.d=copy.copy(saved)
                    sim.prev=action.copy()
                    sim.k=k
                    efforts=[]; heights=[]
                    for _ in range(300):
                        efforts.append(sim.tick(cmd,controller))
                        heights.append(sim.d.qpos[2])
                    result=np.array(relative(pose(sim.d),start))
                    if axis<0:
                        if name=='stock':
                            idle=result
                        else:
                            np.testing.assert_array_equal(idle,result)
                    delta=result[axis]-idle[axis] if axis>=0 else 0.
                    out.writerow([h,stand,name,mode,axis,float(raw[axis]),cmd[axis],*result,delta,
                                  np.max(np.abs(efforts)),np.mean(np.square(efforts)),np.std(heights)])
                    stream.flush()
if __name__=='__main__':
    run(sys.stdout)
