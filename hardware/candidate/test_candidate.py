import sys, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'overlay'/'eval'))
from hardware_limits import CommandGuard, assert_feasible, candidate_settings

class Tests(unittest.TestCase):
    def test_velocity_rejected_not_clipped(self):
        g=CommandGuard(.25,.5);g.reset(np.zeros(5))
        with self.assertRaises(ValueError):g.check(np.ones(5)*.44,.02)
        np.testing.assert_array_equal(g.position,np.zeros(5))
    def test_acceleration_and_nonfinite_rejected(self):
        g=CommandGuard(.25,.5);g.reset(np.zeros(5))
        with self.assertRaises(ValueError):g.check(np.ones(5)*.004,.02)
        with self.assertRaises(ValueError):g.check(np.ones(5)*np.nan,.02)
    def test_ramp_within_limits(self):
        g=CommandGuard(.25,.5);g.reset(np.zeros(5))
        for i in range(1,11):g.check(np.ones(5)*.0001*i*i,.02)
        np.testing.assert_allclose(g.position,.01)
    def test_infeasible_iteration_result_rejected(self):
        from scipy.optimize import Bounds,LinearConstraint
        b=Bounds([-1],[1]);c=[LinearConstraint([[1]],[-.1],[.1])]
        with self.assertRaises(RuntimeError):assert_feasible([.2],b,c)
        with self.assertRaises(RuntimeError):assert_feasible([np.nan],b,c)
        assert_feasible([.05],b,c)
    def test_defaults_unchanged_and_candidate_slower(self):
        a=SimpleNamespace(hardware_candidate=False,qdot_max=1.5)
        self.assertEqual(candidate_settings(a),(1.,None))
        a=SimpleNamespace(hardware_candidate=True,controller='mpcc',scenario='S1',physics_hz=100.,hardware_speed_scale=.25,hardware_qdot=.25,hardware_qdd=.5,qdot_max=1.5)
        scale,g=candidate_settings(a)
        self.assertEqual(scale,.25);self.assertEqual(a.qdot_max,.25)
        self.assertIsInstance(g,CommandGuard)
    def test_invalid_settings_rejected(self):
        with self.assertRaises(ValueError):CommandGuard(0,.5)
        a=SimpleNamespace(hardware_candidate=True,controller='ppo',scenario='S1',physics_hz=100.,hardware_speed_scale=.25,hardware_qdot=.25,hardware_qdd=.5)
        with self.assertRaises(ValueError):candidate_settings(a)

class WiringTests(unittest.TestCase):
    def test_tracker_reference_scales(self):
        import common
        # Test reference progression independently of geometry / blade-frame evaluation.
        from unittest.mock import patch
        path=SimpleNamespace(surface=np.column_stack((np.arange(100)*.00018,np.zeros(100),np.zeros(100))),
                             normal=np.tile([0.,0.,1.],(100,1)),heading=np.tile([1.,0.,0.],(100,1)),last=99,mount=0.)
        tracker=common.StrokeTracker(path,SimpleNamespace(lift=0.),speed_scale=.25)
        tracker.ticks=120
        with patch('common.blade_angles',return_value=(0.,0.,0.)):
            tracker.update(np.zeros(3),np.eye(3),np.eye(4))
        self.assertEqual(tracker.ref,10)

    def test_runner_options(self):
        import sim_runner
        args=sim_runner.parse(['--controller','mpcc','--scenario','S1','--depth','A','--out','unused.csv','--hardware-candidate'])
        self.assertEqual(candidate_settings(args)[0],.25)
    def test_strict_optimizer_rejects_infeasible_maxiter_and_builds_acceleration_rows(self):
        from unittest.mock import patch
        sys.path.insert(0,str(Path(__file__).parent/'overlay'/'util'))
        from so101_mpcc_stroke import StrokeMPCC
        model=SimpleNamespace(tip_to_gripper=np.eye(4),joint_limits_rad=np.array([[-3.,3.]]*5))
        stroke=SimpleNamespace(seed=lambda s:np.zeros(np.shape(s)+(5,)))
        opt=StrokeMPCC(model,stroke,horizon=2)
        opt.strict_feasibility=True;opt.acceleration_max=.5;opt.previous_velocity=np.zeros(5)
        def fake_minimize(objective,initial,**kwargs):
            self.assertEqual(len(kwargs['constraints']),2)
            return SimpleNamespace(x=np.ones(12)*2,success=False,status=9,nit=35,message='iteration limit')
        with patch('so101_mpcc_stroke.minimize',fake_minimize):
            with self.assertRaises(RuntimeError):opt.solve(np.zeros(5),0,np.eye(4),.1)
        self.assertIsNone(opt.plan)
    def test_strict_controller_does_not_relax_constraints(self):
        from controllers import MPCCController
        class Optimizer:
            strict_feasibility=True
            stroke=SimpleNamespace(seed=lambda x,*args:np.zeros(5))
            def solve(self,*args,**kwargs):raise RuntimeError('constraint violation')
        controller=MPCCController(Optimizer(),.01)
        controller.reset(np.zeros(5),np.zeros(5),np.eye(4))
        command=controller.command(SimpleNamespace(hand_to_world=np.eye(4),q=np.zeros(5)))
        self.assertIn('hardware_optimizer_rejected',command.abort)

if __name__=='__main__':unittest.main()
