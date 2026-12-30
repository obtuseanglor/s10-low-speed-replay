"""Simulation only. Adjust stance and clearance while turning, preserve other axes."""
from gait_v3 import CycleMode
from gait import ease,LEFT,FRONT
import numpy as np

class TurningMode(CycleMode):
    def targets(self,stock,cmd,d,k):
        turning=self.axis==2 or (self.axis is None and np.argmax(np.abs(cmd))==2)
        self.nominal_lift=.34 if turning else .38
        self.swing=.035 if turning else .033
        self.turn=1.75 if turning else 1.65
        out=super().targets(stock,cmd,d,k)
        if self.axis==2 and self.ramp>0:
            f=ease(self.ramp)
            out[0::4]-=.035*f*LEFT
            out[1::4]-=.025*f*FRONT
            out[2::4]+=.05*f*FRONT
        return out

if __name__=='__main__':
    import sys
    from evaluate import experiment
    experiment(TurningMode,[('flat',0,1),('mass+1kg',1,1),('friction80',0,.8),('friction120',0,1.2)],sys.stdout)
