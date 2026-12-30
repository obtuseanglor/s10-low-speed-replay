"""Offline candidate: release the simulated low-speed gait after a persistent stall."""
import numpy as np
from gait_v2 import SlowMode

class GuardedMode(SlowMode):
    def __init__(self, correction=0., lateral=0., deadband=.025, **params):
        params.setdefault("gain",6.)
        self.deadband=deadband
        self.correction=correction
        super().__init__(**params)
        self.nominal_lift=self.lift
        self.nominal_bias=self.bias
        self.lateral=lateral

    def reset(self):
        super().reset()
        self.stalled=False
        self.stall_frames=0
        self.release_frames=0
        self.direction=0
        self.extra=0.
        self.offset=0.
        self.reversing=False

    def __call__(self,obs,k):
        super().__call__(obs,k)
        # Four wheel angular rates are last in the 16 scaled joint velocities.
        self.wheel_rate=-.081*np.mean(obs[37:41])/.05

    def targets(self,stock,cmd,d,k):
        sign=np.sign(cmd[0])
        self.release_frames=self.release_frames+1 if max(abs(cmd))<.008 else 0
        if self.release_frames>=5:
            self.stalled=False
        slow=(self.axis==0 and self.ramp>=.99 and abs(cmd[0])>=.012
              and abs(cmd[0])<=.075 and self.direction==sign
              and self.wheel_rate*sign<.35*abs(cmd[0]))
        self.stall_frames=self.stall_frames+1 if slow else 0
        if self.stall_frames>=12:
            self.stalled=True
        if self.axis is not None and self.direction*cmd[self.axis]<-.012:
            self.reversing=True
        gated=self.stalled or self.reversing
        if self.axis==2 and self.ramp>.99 and not gated:
            deficit=max(0.,self.error*self.direction-self.deadband)
            target=min(.06,self.correction*deficit)
            lateral_target=min(.22,self.lateral*deficit)
        else:
            target=0.
            lateral_target=0.
        self.offset+=.08*(lateral_target-self.offset)
        self.bias=self.nominal_bias+self.offset
        self.extra+=.08*(target-self.extra)
        self.lift=self.nominal_lift+self.extra
        output=super().targets(stock,np.zeros(3) if gated else cmd,d,k)
        if self.axis is None:
            self.direction=0
            self.reversing=False
            self.extra=0.
            self.offset=0.
        elif not self.direction:
            self.direction=np.sign(cmd[self.axis])
        return output

class CycleMode(GuardedMode):
    """Average gyro error over full diagonal step periods to reject within-step oscillation."""
    def __init__(self, integral=4., **kwargs):
        self.integral=integral
        super().__init__(**kwargs)
        self.period=round(1/(.02*self.freq))

    def reset(self):
        super().reset()
        self.window=[]
        self.adjust=0.

    def targets(self,stock,cmd,d,k):
        if self.axis==2 and self.ramp>.99 and self.direction*cmd[2]>.012 and not self.unsteady:
            self.window.append(self.direction*(cmd[2]-self.gyro_z)*.02)
            if len(self.window)==self.period:
                self.adjust=float(np.clip(self.adjust+self.integral*sum(self.window),-.18,.22))
                self.window.clear()
        else:
            self.window.clear()
            self.adjust*=.8
        self.nominal_bias=.32+self.adjust
        return super().targets(stock,cmd,d,k)

if __name__=='__main__':
    from evaluate import experiment
    import sys
    experiment(CycleMode,[('flat',0,1),('mass+1kg',1,1),('friction80',0,.8),('friction120',0,1.2)],sys.stdout)
