import unittest
import numpy as np
from gait_v2 import SlowMode

X,Y,W=.05*np.eye(3)
ZERO=np.zeros(3)

class Transitions(unittest.TestCase):
    def setUp(self):
        self.mode=SlowMode()
        self.stock=np.linspace(-.3,.3,16)
        self.k=200
        self.obs=np.zeros(57)
        self.obs[5]=-1.

    def apply(self,cmd,n=1):
        for _ in range(n):
            self.mode(self.obs,self.k)
            out=self.mode.targets(self.stock,cmd,None,self.k)
            self.k+=1
            self.assertTrue(np.all(np.isfinite(out)))
        return out

    def test_short_pulse(self):
        self.assertIs(self.apply(X,4),self.stock)
        self.assertIs(self.apply(ZERO),self.stock)
        self.assertEqual(self.mode.ramp,0.)

    def test_warmup(self):
        self.k=0
        self.assertIs(self.apply(X,155),self.stock)
        self.assertEqual(self.mode.streak,0)

    def test_ignores_steady_mixed_fast_idle(self):
        for cmd in [X+Y,20*Y,ZERO,W*.05]:
            self.assertIs(self.apply(cmd,80),self.stock)

    def test_fade_with_large_input(self):
        self.apply(X,80)
        self.assertEqual(self.mode.ramp,1.)
        self.apply(30*X)
        self.assertLess(self.mode.filtered[0],.05)
        self.assertIs(self.apply(30*X,19),self.stock)
        self.assertEqual(self.mode.error,0.)
        self.assertIsNone(self.mode.axis)

    def test_imbalance_blocks_reentry(self):
        self.apply(W,60)
        self.obs[5]=-.95
        self.assertIs(self.apply(W,6),self.stock)
        self.obs[5]=-1.
        self.assertIs(self.apply(W,49),self.stock)
        self.assertGreater(self.mode.blocked,0)

    def test_reset(self):
        self.apply(W,140)
        self.assertLessEqual(abs(self.mode.error),.075)
        self.k=0
        self.assertIs(self.apply(ZERO),self.stock)
        self.assertEqual(self.mode.error,0.)
        self.assertEqual(self.mode.phase,0.)
        np.testing.assert_array_equal(self.mode.filtered,ZERO)

    def test_axis_switch(self):
        self.apply(Y,60)
        self.assertIs(self.apply(W,20),self.stock)
        self.apply(W,50)
        self.assertEqual(self.mode.axis,2)
        self.assertEqual(self.mode.ramp,1.)

if __name__=='__main__':
    unittest.main()
