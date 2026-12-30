"""Fixed out-of-sample scenarios. Run on frozen controllers, not for tuning."""
import csv
import sys
import numpy as np
import mujoco as mj
from bench import Simulation, ZERO, pose, relative
from gait_v3 import CycleMode

# Added base mass (kg), sliding friction multiplier, heading, and warmup duration.
# Headings include the +/-pi wrap. Mass is changed at the base COM only.
CASES = [
    (.25,.73,32,4.2),(.45,1.09,-80,5.3),(.65,.92,175,6.1),
    (.85,1.14,-167,5.7),(1.15,.86,53,4.7),(1.35,1.03,-118,6.5),
    (1.55,.96,94,5.9),(1.75,1.26,-18,4.5)]
WINDOWS=(3,7,12)
def replay(s,heading,warm,cmd,ctrl):
    s.reset()
    angle=np.deg2rad(heading)
    s.d.qpos[3:7]=[np.cos(angle/2),0.,0.,np.sin(angle/2)]
    mj.mj_forward(s.model,s.d)
    for _ in range(round(warm*50)):
        s.tick(ZERO,ctrl)
    start=pose(s.d)
    path=[]; efforts=[]; heights=[]; readings={}
    for frame in range(1,50*max(WINDOWS)+1):
        efforts.append(s.tick(cmd,ctrl))
        path.append(relative(pose(s.d),start))
        heights.append(s.d.qpos[2])
        if frame%50==0 and frame//50 in WINDOWS:
            t=frame//50
            trajectory=np.asarray(path)
            torques=np.asarray(efforts)
            yaw=trajectory[:,2]
            residual=yaw-cmd[2]*np.arange(1,frame+1)/50
            readings[t]=np.r_[trajectory[-1], np.ptp(residual),
                             np.std(heights),np.abs(torques).max(),
                             np.mean(torques**2),np.sqrt(np.mean(torques**2,axis=(0,1)))]
    return readings

def run(factory,stream):
    s=Simulation()
    m=s.model
    mass=m.body_mass[1]
    mu=m.geom_friction.copy()
    out=csv.writer(stream)
    out.writerow('case,payload,friction_mult,initial_heading_deg,warmup_s,controller,axis,seconds,dx,dy,dyaw,yaw_error_range,z_sd,peak_torque,mse,signal_minus_idle'.split(',')+
                 ['rms_'+m.actuator(i).name for i in range(m.nu)])
    for i,(payload,friction,angle,warm) in enumerate(CASES):
        m.body_mass[1]=mass+payload
        m.geom_friction[:,0]=mu[:,0]*friction
        mj.mj_setConst(m,s.d)
        idle=None
        for label in ['stock','candidate']:
            for axis in [-1,0,1,2]:
                cmd=ZERO if axis<0 else .05*np.eye(3)[axis]
                runs=replay(s,angle,warm,cmd,None if label=='stock' else factory())
                if axis<0:
                    if idle is not None:
                        for t in WINDOWS: np.testing.assert_array_equal(runs[t],idle[t])
                    idle=runs
                for t,r in runs.items():
                    assert np.isfinite(r).all()
                    assert np.isclose(np.mean(r[7:]**2),r[6])
                    signal=(r[axis]-idle[t][axis]) if axis>=0 else 0.
                    out.writerow([i,payload,friction,angle,warm,label,axis,t,*r[:7],signal,*r[7:]])
                stream.flush()

if __name__=='__main__':run(CycleMode,sys.stdout)
