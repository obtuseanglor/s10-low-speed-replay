import unittest
import numpy as np
from bench import Simulation,ZERO
from force_audit import attitude,longest_run,ContactLog

class SupportChecks(unittest.TestCase):
    def test_consecutive_samples(self):
        for mask,n in [([],0),([0,0],0),([1],1),([1,1,0,1,1,1],3),([1,0,0,1],1)]:
            self.assertEqual(longest_run(mask),n)

    def test_axis_conventions(self):
        a=np.sqrt(.5)
        b=np.cos(np.pi/12)
        c=np.sin(np.pi/12)
        q=np.array([[a,a,0,0],[b,0,-c,0],[a,0,0,a]])
        for sign in (-1,1):
            r,p=attitude(sign*q)
            np.testing.assert_allclose(r,[90,0,0],atol=1.e-10)
            np.testing.assert_allclose(p,[0,-30,0],atol=1.e-10)

    def test_substep_and_threshold(self):
        s=Simulation()
        log=ContactLog(s.model,40)
        log.at=40
        log.quat[:,0]=1.
        log.loads[:]=20.
        log.loads[10:15,:3]=1.
        log.loads[13,3]=350.
        r=log.stats()
        self.assertEqual(r['min_over_1N'],1)
        self.assertEqual(r['min_50Hz_over_1N'],4)
        self.assertEqual(r['min_positive'],4)
        self.assertEqual(r['longest_under_two_ms'],5)
        self.assertEqual(r['peak_wheel_N'],350)
        self.assertEqual(r['peak_sampled_wheel_N'],20)

    def test_force_in_steady_pose(self):
        s=Simulation()
        for _ in range(250):
            s.tick(ZERO)
        measured=ContactLog(s.model,20)
        for _ in range(20):
            measured.mj_step(s.model,s.d)
        r=measured.stats()
        self.assertEqual(r['min_over_1N'],4)
        self.assertAlmostEqual(r['mean_total_N'],-s.model.opt.gravity[2]*s.model.body_mass.sum(),delta=1.)
