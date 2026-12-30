"""Mixed-command offline replays. Wheel contact is sampled at 50 Hz, not at each substep."""
import csv,sys
import numpy as np
from bench import Simulation, ZERO, pose, relative
from gait_v2 import SlowMode

X,Y,W=.05*np.eye(3)
NORMAL=np.array([.6,.0,.0])
SCENARIOS={
    'normal':[(120,NORMAL),(60,ZERO),(100,np.array([.22,.13,.1]))],
    'mixed':[(60,X+Y),(50,Y+W),(70,X+W)],
    'pulse':[(4,X),(30,ZERO),(4,Y),(30,ZERO),(4,W),(30,ZERO)],
    'lateral-cruise':[(155,Y),(150,NORMAL),(100,ZERO)],
    'yaw-cruise':[(170,W),(150,NORMAL),(100,ZERO)],
    'axis-swap':[(130,X),(130,Y),(130,W),(100,ZERO)],
    'reverse':[(145,Y),(145,-Y),(100,ZERO)],
    'normal-to-lateral':[(150,NORMAL),(160,Y),(100,ZERO)],
    'stop-turn':[(170,W),(100,ZERO),(135,-W),(100,ZERO)],
}

def snapshot_contacts(m,d):
    wheels=np.zeros(4)
    for c in d.contact:
        for geom in (c.geom1,c.geom2):
            body=m.geom_bodyid[geom]
            if body in (5,9,13,17) and c.efc_address>=0:
                wheels[(body-5)//4]=1
    return wheels

def replay(sim,segments,ctrl):
    sim.reset()
    for i in range(250):
        sim.tick(ZERO,ctrl)
    phases=[]
    for ticks,cmd in segments:
        start=pose(sim.d)
        tqs=[]; contacts=[]; heights=[]; rotations=[]; ramps=[]
        for i in range(ticks):
            tqs.append(sim.tick(cmd,ctrl))
            contacts.append(snapshot_contacts(sim.model,sim.d))
            heights.append(sim.d.qpos[2])
            rotations.append(np.linalg.norm(sim.d.qvel[3:6]))
            ramps.append(ctrl.ramp if ctrl else 0.)
        tqs=np.asarray(tqs)
        phases.append([*cmd,ticks,*relative(pose(sim.d),start),min(heights),max(rotations),
                       np.abs(tqs).max(),np.mean(tqs**2),*np.mean(contacts,axis=0),
                       min(np.sum(contacts,axis=1)),max(ramps),ramps[-1]])
    return np.array(phases)

def paired(factory,stream):
    sim=Simulation()
    out=csv.writer(stream)
    out.writerow('scenario,controller,segment,vx,vy,w,ticks,dx,dy,dyaw,min_z,peak_gyro,peak_torque,mse,fl,fr,hl,hr,min_contacts,max_mix,end_mix'.split(','))
    for name,segments in SCENARIOS.items():
        stock=replay(sim,segments,None)
        test=replay(sim,segments,factory())
        assert np.all(np.isfinite(test))
        if name in ('pulse','normal','mixed'):
            np.testing.assert_array_equal(stock,test)
        for label,trial in [('stock',stock),('candidate',test)]:
            for i,row in enumerate(trial):
                out.writerow([name,label,i,*row])
        stream.flush()

if __name__=='__main__':
    paired(SlowMode,sys.stdout)
