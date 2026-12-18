import json
from pathlib import Path
import unittest
import numpy as np
import read_arm as tool

MODEL = Path(__file__).parent / 'so101_jetson' / 'so101_model.json'

class Bus:
    def __init__(self, calibrated=True, fail=False):
        self.is_calibrated = calibrated
        self.fail = fail
        self.calls = []
    def connect(self): self.calls.append('connect')
    def sync_read(self, register, num_retry):
        self.calls.append(('read', register))
        if self.fail: raise OSError('read failed')
        return {**dict(zip(tool.JOINT_NAMES, [0, 90, -90, 180, 45])), 'gripper': 23}
    def disconnect(self, disable_torque): self.calls.append(('disconnect', disable_torque))

class Checks(unittest.TestCase):
    def test_recorded_fk(self):
        model = tool.load_model(MODEL)
        for sample in model['samples']:
            np.testing.assert_allclose(tool.tip_pose(model, sample['measured_q_rad']), sample['physx_tool_to_base'], atol=2e-6)
    def test_no_writes_and_conversion(self):
        bus = Bus()
        deg, rad, grip = tool.read_state(bus)
        np.testing.assert_allclose(rad, np.deg2rad([0, 90, -90, 180, 45]))
        self.assertEqual(grip, 23)
        self.assertEqual(bus.calls, ['connect', ('read', 'Present_Position'), ('disconnect', False)])
    def test_disconnect_on_read_error(self):
        bus = Bus(fail=True)
        with self.assertRaises(OSError): tool.read_state(bus)
        self.assertEqual(bus.calls[-1], ('disconnect', False))
    def test_mismatch_never_reads(self):
        bus = Bus(calibrated=False)
        with self.assertRaises(ValueError): tool.read_state(bus)
        self.assertEqual(bus.calls, ['connect', ('disconnect', False)])
    def test_reject_wrong_joint_order(self):
        model = json.loads(MODEL.read_text())
        model['joints'].reverse()
        with self.assertRaises(ValueError): tool.validate_model(model)
    def test_nonfinite_angles(self):
        with self.assertRaises(ValueError): tool.tip_pose(tool.load_model(MODEL), [0, 0, np.nan, 0, 0])

class AlignmentChecks(unittest.TestCase):
    def test_zero_and_round_trip(self):
        zero = np.array([30.0, 10.0, 12.0, -5.0, 100.0])
        np.testing.assert_allclose(tool.model_angles(zero, zero, np.ones(5)), np.zeros(5))
        q = np.array([-.001795, .188289, -.450236, 1.328377, 1.712914])
        deg = tool.motor_angles(q, zero, np.ones(5))
        np.testing.assert_allclose(tool.model_angles(deg, zero, np.ones(5)), q)
        self.assertGreater(deg[-1], 180)
    def test_no_automatic_wrapping(self):
        bounds = np.array([[-180, 180]]*5)
        valid = tool.within_limits([0, 0, 0, 0, 197.25], bounds)
        self.assertFalse(valid[-1])
    def test_calibration_ranges(self):
        from types import SimpleNamespace
        cal = {name: SimpleNamespace(range_min=1000, range_max=3000) for name in tool.JOINT_NAMES}
        bounds = tool.motor_limits(cal, [4096]*5)
        np.testing.assert_allclose(bounds, np.tile([-1000*360/4095, 1000*360/4095], (5,1)))
    def test_invalid_mapping(self):
        with self.assertRaises(ValueError): tool.model_angles([0]*5, [0]*5, [0]*5)
        with self.assertRaises(ValueError): tool.model_angles([float('nan')]*5, [0]*5, [1]*5)

class WrapChecks(unittest.TestCase):
    def test_only_wrist_roll_wraps(self):
        target = np.array([197.25]*5)
        wrapped = tool.wrap_wrist_roll(target, np.array([[-180,180]]*5))
        np.testing.assert_array_equal(wrapped[:4], target[:4])
        self.assertAlmostEqual(wrapped[4], -162.75)
    def test_multiple_turns_and_boundary(self):
        bounds = np.array([[-180,180]]*5)
        for value, expected in [(180,180),(-180,-180),(900,-180),(-557.25,162.75)]:
            self.assertAlmostEqual(tool.wrap_wrist_roll([0,0,0,0,value], bounds)[4], expected)
    def test_reduced_range_rejects_unrepresentable(self):
        bounds = np.array([[-90,90]]*5)
        with self.assertRaises(ValueError): tool.wrap_wrist_roll([0,0,0,0,120], bounds)
    def test_seam_is_not_short_motor_move(self):
        self.assertTrue(tool.wrist_seam_jump([0,0,0,0,179], [0,0,0,0,-179]))
        self.assertFalse(tool.wrist_seam_jump([0,0,0,0,20], [0,0,0,0,25]))
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError): tool.wrap_wrist_roll([0,0,0,0,np.nan], np.array([[-180,180]]*5))

if __name__ == '__main__': unittest.main()
