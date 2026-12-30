import numpy as np
import test_guard
from test_mode import X,Y,W,ZERO
from gait_v3 import CycleMode
from gait_v5 import TurningMode

class TurningChecks(test_guard.CycleChecks):
    def setUp(self):
        super().setUp()
        self.mode=TurningMode()

    def test_other_axes_preserved(self):
        base=CycleMode()
        for cmd in (X,Y,-X,ZERO,Y,-Y,10*W,X+Y,ZERO):
            for _ in range(130):
                base(self.obs,self.k)
                expected=base.targets(self.stock,cmd,None,self.k)
                np.testing.assert_array_equal(self.apply(cmd),expected)

    def test_turn_releases(self):
        self.apply(W,100)
        self.assertEqual(self.mode.ramp,1.)
        self.assertIs(self.apply(ZERO,20),self.stock)
        self.assertIsNone(self.mode.axis)
        self.apply(Y,45)
        self.assertEqual(self.mode.nominal_lift,.38)
        self.assertEqual(self.mode.swing,.033)

    def test_stock_buffer_preserved(self):
        initial=self.stock.copy()
        self.apply(W,130)
        self.apply(-W,90)
        np.testing.assert_array_equal(initial,self.stock)
