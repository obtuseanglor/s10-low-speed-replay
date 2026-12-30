"""Candidate for offline evaluation in bench.py only. Joint space in simulation coordinates."""
import numpy as np
from math import sin,cos,pi
FRONT=np.array([1,1,-1,-1])
LEFT=np.array([1,-1,1,-1])
DIAG=FRONT*LEFT

def ease(x):
    x=max(0.,min(1.,x))
    return x*x*(3-2*x)

class Gait:
    def __init__(self,narrow=.19,bend=.32,lift=.22,frequency=1.5,swing=.033,phase=0.,wheel=1.,turn=1.,bias=0.,negative=1.):
        self.narrow=narrow
        self.bend=bend
        self.lift=lift
        self.frequency=frequency
        self.swing=swing
        self.phase=phase
        self.wheel=wheel
        self.turn=turn
        self.bias=bias
        self.negative=negative
    def __call__(self,obs,k):
        pass
    def targets(self,stock,cmd,d,k):
        if k==0:
            self.blend=0
            self.phase_t=0.
            self.filtered=np.zeros(3)
        allow=k>=155 and np.max(np.abs(cmd))<=.075
        self.blend=max(0,min(50,self.blend+(1 if allow else -1)))
        if self.blend<=0:
            return stock
        self.filtered+=.17*(cmd-self.filtered)
        vx,vy,w=self.filtered
        amplitude=min(1.,np.hypot(vy,w)/.05)
        if amplitude>.0001:
            self.phase_t+=2*pi*self.frequency*.02
        phase=self.phase_t
        # Swing knees and bring each free wheel sideways before it loads again.
        up=DIAG*sin(phase)
        bend=self.bend+self.lift*amplitude*np.maximum(0.,up)**2
        vy=vy*(self.negative if vy<0 else 1.)+self.bias*abs(w)
        h=self.narrow*LEFT+self.swing*DIAG*cos(phase+self.phase)*(vy+self.turn*.2277*FRONT*w)/.05
        knee=bend*FRONT
        speed=-(vx-w*LEFT*(.18-.36*self.narrow))*self.wheel/.081
        desired=np.stack([h,-.5*knee,knee,speed],axis=1).ravel()
        b=ease(self.blend/50)
        return stock*(1-b)+desired*b
