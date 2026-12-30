"""Offline test harness only. No ROS, networking or hardware interface."""
from assets import ROOT, MODEL, XML
import numpy as np
import onnxruntime as ort
import mujoco as mj
import csv, sys

DEFAULT=np.array([.05,-.35,.65,0,-.05,-.35,.65,0,.05,.35,-.65,0,-.05,.35,-.65,0])
ORDER=np.r_[np.arange(16).reshape(4,4)[:,:3].ravel(),[3,7,11,15]]
INVERSE=np.argsort(ORDER)
SCALE=np.tile([.125,.25,.25,5],4)
KP=np.tile([80.,80.,80.,0.],4)
KD=np.tile([2.,2.,2.,.8],4)
DT=.001
ZERO=np.zeros(3)

def pose(d):
    w,x,y,z=d.qpos[3:7]
    return np.array([*d.qpos[:2],np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))])

def relative(p,q):
    c,s=np.cos(q[2]),np.sin(q[2])
    dx,dy,angle=p-q
    return c*dx+s*dy,-s*dx+c*dy,np.arctan2(np.sin(angle),np.cos(angle))

class Simulation:
    def __init__(self):
        self.model=mj.MjModel.from_xml_path(str(ROOT/XML))
        self.model.opt.timestep=DT
        for i in range(16):
            assert self.model.joint(i+1).name==self.model.actuator(i).name
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1
        self.session=ort.InferenceSession(str(ROOT/MODEL),sess_options=opts,providers=['CPUExecutionProvider'])
        self.reset()

    def reset(self):
        self.d=mj.MjData(self.model)
        self.d.qpos[7:]=DEFAULT
        mj.mj_forward(self.model,self.d)
        # Initialize the nominal pose just above ground, without a drop impact.
        bottom=min(self.d.geom(i).xpos[2]-self.model.geom_size[i,0] for i in range(self.model.ngeom)
                   if self.model.body(self.model.geom_bodyid[i]).name.endswith('wheel') and
                   self.model.geom_contype[i])
        self.d.qpos[2]+=.001-bottom
        mj.mj_forward(self.model,self.d)
        self.prev=np.zeros(16)
        self.k=0

    def tick(self,cmd,adapt=None):
        d=self.d
        rotation=np.empty(9)
        mj.mju_quat2Mat(rotation,d.qpos[3:7])
        obs=np.concatenate((d.qvel[3:6]*.25,-rotation[6:],cmd,(d.qpos[7:]-DEFAULT)[ORDER],
                            d.qvel[6:][ORDER]*.05,self.prev)).astype('f')
        obs[21:25]=0
        if adapt is not None:
            adapt(obs,self.k)
        self.prev=self.session.run(['actions'],{'obs':obs[None]})[0][0]
        ratio=min(1,self.k/150)
        kp=KP*(.2+.8*ratio)
        kd=KD*(1.5 if self.k<150 else 1.)
        self.k+=1
        goal=DEFAULT+ratio*SCALE*self.prev[INVERSE]
        if hasattr(adapt, 'targets'):
            goal=adapt.targets(goal,cmd,d,self.k-1)
        velocity=goal.copy()
        velocity.reshape(4,4)[:,:3]=0
        efforts=[]
        for _ in range(20):
            d.ctrl[:]=kp*(goal-d.qpos[7:])+kd*(velocity-d.qvel[6:])
            mj.mj_step(self.model,d)
            efforts.append(d.actuator_force.copy())
        if d.qpos[2]<.20 or not np.isfinite(d.qpos).all():
            raise RuntimeError('invalid pose or fall')
        return np.array(efforts)

    def run(self,cmd,adapt=None,seconds=6):
        self.reset()
        for _ in range(250):self.tick(ZERO,adapt)
        start=pose(self.d)
        efforts=[]
        heights=[]
        for _ in range(round(50*seconds)):
            efforts.append(self.tick(cmd,adapt))
            heights.append(self.d.qpos[2])
        end=pose(self.d)
        for _ in range(100):self.tick(ZERO,adapt)
        return np.r_[relative(end,start),relative(pose(self.d),end),np.mean(np.square(efforts)),np.std(heights)]

def write_rows(cases,adapt=None):
    sim=Simulation()
    out=csv.writer(sys.stdout)
    out.writerow('axis,input,dx_m,dy_m,dyaw_rad,stop_dx_m,stop_dy_m,stop_dyaw_rad,torque_mse,height_std_m'.split(','))
    for axis,val in cases:
        out.writerow([axis,val,*sim.run(np.eye(3)[axis]*val,adapt)])
        sys.stdout.flush()

if __name__=='__main__':
    values=list(map(float,sys.argv[1:])) or [.05]
    write_rows([(0,0)]+[(a,v) for a in range(3) for v in values])
