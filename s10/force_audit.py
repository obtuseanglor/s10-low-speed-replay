"""Offline wheel support and body tilt at each 1 ms simulation step.
Place beside bench.py. Does not edit or configure the SDK or robot."""
import csv
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import mujoco as mj
import bench
from bench import Simulation, ZERO, relative, pose
from gait_v5 import TurningMode

WHEELS=('fl_wheel','fr_wheel','hl_wheel','hr_wheel')


def attitude(q):
    w,x,y,z=np.moveaxis(np.asarray(q),-1,0)
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
    return np.rad2deg(roll),np.rad2deg(pitch)


def longest_run(mask):
    boundaries=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return int(max(boundaries[1::2]-boundaries[::2],default=0))


class ContactLog:
    """Proxy only in bench during the measured segment. No solver or state writes."""
    def __init__(self,m,n=6000):
        self.ground=m.geom('floor').id
        self.wheel={m.body(nm).id:i for i,nm in enumerate(WHEELS)}
        self.loads=np.zeros((n,4))
        self.quat=np.zeros((n,4))
        self.wrench=np.empty(6)
        self.at=0

    def __getattr__(self,key):
        return getattr(mj,key)

    def mj_step(self,m,d):
        # MuJoCo solves contacts before integrating to the following state.
        self.quat[self.at]=d.qpos[3:7]
        mj.mj_step(m,d)
        for i,c in enumerate(d.contact):
            a,b=c.geom
            if c.efc_address<0 or self.ground not in (a,b):
                continue
            idx=self.wheel.get(m.geom_bodyid[b if a==self.ground else a])
            if idx is not None:
                mj.mj_contactForce(m,d,i,self.wrench)
                self.loads[self.at,idx]+=self.wrench[0]
        self.at+=1

    def stats(self):
        assert self.at==len(self.loads)
        assert np.isfinite(self.loads).all() and np.min(self.loads)>=-1e-8
        assert np.allclose(np.linalg.norm(self.quat,axis=1),1.)
        r,p=attitude(self.quat)
        positive=(self.loads>0).sum(axis=1)
        support=(self.loads>1.).sum(axis=1)
        return dict(min_positive=int(positive.min()),min_over_1N=int(support.min()),
                    min_50Hz_over_1N=int(support[19::20].min()),
                    under_two_ms=int((support<2).sum()),longest_under_two_ms=longest_run(support<2),
                    two_wheel_ms=int((support==2).sum()),four_wheel_ms=int((support==4).sum()),
                    peak_wheel_N=self.loads.max(),peak_sampled_wheel_N=self.loads[19::20].max(),
                    peak_total_N=self.loads.sum(axis=1).max(),mean_total_N=self.loads.sum(axis=1).mean(),
                    roll_span_deg=np.ptp(r),pitch_span_deg=np.ptp(p),
                    roll_abs_max_deg=np.abs(r).max(),pitch_abs_max_deg=np.abs(p).max())


def run(reference,output):
    sim=Simulation()
    m=sim.model
    assert m.opt.timestep==.001
    mass=m.body_mass[1]
    friction=m.geom_friction[:,0].copy()
    with Path(reference).open() as f:
        rows=list(csv.DictReader(f))
    writer=None
    for case,payload,mu in [('flat',0,1),('mass+1kg',1,1),('friction80',0,.8),('friction120',0,1.2)]:
        m.body_mass[1]=mass+payload
        m.geom_friction[:,0]=friction*mu
        mj.mj_setConst(m,sim.d)
        for axis in range(3):
            cmd=.05*np.eye(3)[axis]
            for label,ctrl in [('stock',None),('candidate',TurningMode())]:
                sim.reset()
                for _ in range(250):
                    sim.tick(ZERO,ctrl)
                start=pose(sim.d)
                log=ContactLog(m)
                with patch.object(bench,'mj',log):
                    efforts=np.array([sim.tick(cmd,ctrl) for _ in range(300)])
                actual=[*relative(pose(sim.d),start),np.mean(efforts**2),np.max(np.abs(efforts))]
                ref,=[r for r in rows if r['case']==case and int(r['axis'])==axis and
                      float(r['cmd'])==.05 and r['controller']==label]
                np.testing.assert_array_equal(actual,[float(ref[k]) for k in
                          ('dx_m','dy_m','dyaw_rad','mse','peak_torque')])
                result=dict(case=case,axis=axis,controller=label,**log.stats())
                if not writer:
                    writer=csv.DictWriter(output,fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                output.flush()


if __name__=='__main__':
    run(sys.argv[1],sys.stdout)
