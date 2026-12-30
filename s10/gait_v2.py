"""Simulation-only transition and yaw feedback study; no robot connection."""
from math import sin,cos,pi
import numpy as np
from gait import FRONT, LEFT, DIAG, ease

STEP=.02

class SlowMode:
    def __init__(self, enter=32, leave=20, gain=2.6, bias=.32, turn=1.65, lift=.38, swing=.033, freq=1.35):
        self.enter=enter
        self.leave=leave
        self.gain=gain
        self.bias=bias
        self.turn=turn
        self.lift=lift
        self.swing=swing
        self.freq=freq
        self.reset()

    def reset(self):
        self.ramp=0.
        self.phase=0.
        self.error=0.
        self.streak=0
        self.axis=None
        self.filtered=np.zeros(3)
        self.blocked=0

    def __call__(self, obs, k):
        if k==0:
            self.reset()
        self.gyro_z=float(obs[2])*4
        self.unsteady=(obs[5]>-.987 or np.dot(obs[:3],obs[:3])>.25
                       or not np.isfinite(obs).all())

    def targets(self,stock,cmd,d,k):
        # Use the IMU portion of the policy observation, never simulated ground truth.
        if self.unsteady:
            self.blocked=50
        else:
            self.blocked=max(0,self.blocked-1)
        axis=int(np.argmax(np.abs(cmd)))
        peak=abs(cmd[axis])
        isolated=np.count_nonzero(np.abs(cmd)>.002)==1
        request=(k>=155 and not self.blocked and isolated and .012<=peak<=.075)
        if request and self.axis is None:
            self.axis=axis
        if request and self.axis==axis:
            self.streak+=1
        else:
            self.streak=0
        active=self.streak>=5
        if active:
            self.ramp=min(1.,self.ramp+1/self.enter)
        else:
            release=6 if self.blocked else self.leave
            self.ramp=max(0.,self.ramp-1/release)
        if self.ramp<1e-8:
            self.ramp=0.
            self.phase=0.
            self.error=0.
            self.filtered[:]=0.
            if not self.streak:
                self.axis=None
            return stock
        requested=np.zeros(3)
        if active:
            requested[axis]=np.clip(cmd[axis],-.065,.065)
        self.filtered+=.17*(requested-self.filtered)
        vx,vy,w=self.filtered
        if self.axis==2 and active:
            self.error=np.clip(self.error+STEP*(requested[2]-self.gyro_z),-.075,.075)
        else:
            self.error*=.8
        gain=np.clip(self.turn+self.gain*np.sign(w)*self.error,.8,2.8)
        strength=min(1.,np.hypot(vy,w)/.05)
        if strength>.0001:
            self.phase=(self.phase+2*pi*self.freq*STEP)%(2*pi)
        up=np.maximum(0.,DIAG*sin(self.phase))**2
        knee=FRONT*(.30+self.lift*strength*up)
        slide=vy*(1.25 if vy<0 else 1.)+self.bias*abs(w)
        swing=self.swing*DIAG*cos(self.phase+1.65)
        hip=.075*LEFT+swing*(slide+gain*.2277*FRONT*w)/.05
        speed=-(vx-w*LEFT*(.18-.36*.075))*1.02/.081
        target=np.stack([hip,-.5*knee,knee,speed],axis=1).ravel()
        mix=ease(self.ramp)
        return stock*(1-mix)+target*mix

if __name__=='__main__':
    import sys
    from evaluate import experiment
    experiment(SlowMode,[('flat',0,1),('mass+1kg',1,1),('friction80',0,.80),('friction120',0,1.2)],sys.stdout)
