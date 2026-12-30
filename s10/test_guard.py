import numpy as np
import test_mode
from gait_v3 import GuardedMode

class GuardChecks(test_mode.Transitions):
    def setUp(self):
        super().setUp()
        self.mode=GuardedMode()
        self.obs[37:41]=-.05*.05/.081

    def test_nonmoving_wheels_latch(self):
        self.apply(test_mode.X,80)
        self.obs[37:41]=0.
        self.apply(test_mode.X,11)
        self.assertFalse(self.mode.stalled)
        self.apply(test_mode.X)
        self.assertTrue(self.mode.stalled)
        self.assertIs(self.apply(test_mode.X,50),self.stock)
        self.assertTrue(self.mode.stalled)
        self.apply(test_mode.ZERO,5)
        self.assertFalse(self.mode.stalled)
        self.obs[37:41]=-.05*.05/.081
        self.apply(test_mode.X,80)
        self.assertEqual(self.mode.ramp,1.)

    def test_brief_slowdown(self):
        self.apply(test_mode.X,80)
        self.obs[37:41]=0.
        self.apply(test_mode.X,9)
        self.obs[37:41]=-.05*.05/.081
        self.apply(test_mode.X,10)
        self.assertFalse(self.mode.stalled)
        self.assertEqual(self.mode.stall_frames,0)

    def test_reverse_y(self):
        self.apply(test_mode.Y,60)
        self.apply(-test_mode.Y,1)
        self.assertTrue(self.mode.reversing)
        self.assertIs(self.apply(-test_mode.Y,19),self.stock)
        self.apply(-test_mode.Y,45)
        self.assertEqual(self.mode.direction,-1)
        self.assertEqual(self.mode.ramp,1.)

    def test_reverse_x_does_not_trigger_stall(self):
        self.apply(test_mode.X,60)
        self.obs[37:41]*=-1
        self.apply(-test_mode.X,80)
        self.assertFalse(self.mode.stalled)
        self.assertEqual(self.mode.direction,-1)
        self.assertEqual(self.mode.ramp,1.)

    def test_extra_is_bounded(self):
        self.mode=GuardedMode(correction=.7,lateral=3.)
        self.apply(test_mode.W,250)
        self.assertGreater(self.mode.extra,0.)
        self.assertGreater(self.mode.offset,0.)
        self.assertLessEqual(self.mode.offset,.22)
        self.assertLessEqual(self.mode.extra,.06)
        self.apply(test_mode.ZERO,25)
        self.assertEqual(self.mode.extra,0.)

class CycleChecks(GuardChecks):
    def setUp(self):
        super().setUp()
        from gait_v3 import CycleMode
        self.mode=CycleMode()

    def test_cycle_correction_resets(self):
        self.apply(test_mode.W,135)
        self.assertGreater(self.mode.adjust,0.)
        self.assertLessEqual(self.mode.adjust,.22)
        self.k=0
        self.apply(test_mode.ZERO)
        self.assertEqual(self.mode.window,[])
        self.assertEqual(self.mode.adjust,0.)

    def test_no_correction_at_exact_rate(self):
        self.obs[2]=.05*.25
        self.apply(test_mode.W,200)
        self.assertAlmostEqual(self.mode.adjust,0.)
