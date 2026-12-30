import unittest
import numpy as np
from startup import leg_pose,ref,SCALES

class TestReference(unittest.TestCase):
    def test_phases(self):
        initial=leg_pose(.1)
        for t,h in [(0,.1),(2,.08),(3,.18),(4,.28),(4.1,.28)]:
            q,v=ref(t,initial)
            np.testing.assert_allclose(q,leg_pose(h),atol=1e-12)
            if t!=3:
                np.testing.assert_allclose(v,0,atol=1e-12)
            self.assertTrue(np.isfinite(v).all())

    def test_height(self):
        for h in [.08,.10,.15,.28]:
            q=leg_pose(h).reshape(4,4)
            np.testing.assert_allclose(q[2:],-q[:2])
            np.testing.assert_allclose(.18*(np.cos(q[:,1])+np.cos(q[:,1]+q[:,2])),h)
            np.testing.assert_array_equal(q[:,[0,3]],0)

    def test_rate(self):
        for t in [.1,1.4,2.5,3.3]:
            initial=leg_pose(.15)
            q,v=ref(t,initial)
            np.testing.assert_allclose((ref(t+.00001,initial)[0]-q)/.00001,v,atol=.006)

    def test_scales(self):
        raw=np.full(3,.05,dtype='f')
        np.testing.assert_allclose(raw*SCALES,[.075,.025,.03])
        np.testing.assert_allclose(raw/SCALES*SCALES,[.05]*3)
        self.assertGreater(float((raw*SCALES)[0]),.075)
