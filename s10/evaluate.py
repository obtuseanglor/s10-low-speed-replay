"""Paired offline experiments. Write both aggregate metrics and per-joint RMS torque."""
import numpy as np
import csv,sys
import mujoco as mj
from bench import Simulation, ZERO, pose, relative
from gait import Gait

def evaluate(sim,controller,cmd,seconds=6):
    sim.reset()
    for _ in range(250):
        sim.tick(ZERO,controller)
    start=pose(sim.d)
    forces,heights,omegas,velocities=[],[],[],[]
    for _ in range(round(seconds*50)):
        forces.append(sim.tick(cmd,controller))
        heights.append(sim.d.qpos[2])
        omegas.append(sim.d.qvel[3:6].copy())
        velocities.append(sim.d.qvel[:3].copy())
    end=pose(sim.d)
    for _ in range(100):
        sim.tick(ZERO,controller)
    tau=np.array(forces)
    return [*relative(end,start), *relative(pose(sim.d),end),np.mean(tau**2),np.std(heights),
            np.max(np.abs(tau)),np.max(np.linalg.norm(omegas,axis=1)),
            np.std(np.array(velocities)[:,2]),np.min(heights),
            *np.sqrt(np.mean(tau**2,axis=(0,1)))]

def experiment(candidate,conditions,outstream):
    sim=Simulation()
    m=sim.model
    mass=m.body_mass[1]
    friction=m.geom_friction.copy()
    out=csv.writer(outstream)
    out.writerow(['case','axis','cmd','controller','dx_m','dy_m','dyaw_rad','stop_dx_m','stop_dy_m','stop_dyaw_rad','mse','z_sd_m','peak_torque','peak_omega','vz_sd','z_min_m']+
                 [m.actuator(i).name for i in range(m.nu)])
    for name,payload,mu in conditions:
        m.body_mass[1]=mass+payload
        m.geom_friction[:,0]=friction[:,0]*mu
        mj.mj_setConst(m,sim.d)
        for a,v in [(0,0.)]+[(a,v) for a in range(3) for v in (.05,-.05)]:
            for label,controller in [('stock',None),('candidate',candidate())]:
                try: vals=evaluate(sim,controller,np.eye(3)[a]*v)
                except RuntimeError: vals=[float('nan')]*28
                out.writerow([name,a,v,label,*vals])
                outstream.flush()
def candidate():
    return Gait(.075,.30,.38,1.35,.033,1.65,wheel=1.02,turn=1.7,bias=.29,negative=1.25)

if __name__=='__main__':
    experiment(candidate,[('flat',0,1),('mass+1kg',1,1),('friction80',0,.80),('friction120',0,1.2)],sys.stdout)
