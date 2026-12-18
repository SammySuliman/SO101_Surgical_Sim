"""Simulation-candidate checks. No hardware access; limits are unverified proposals."""
import numpy as np


class CommandGuard:
    """Reject final-command rate violations; do not distort the contour by clipping."""
    def __init__(self, velocity, acceleration):
        if not np.isfinite([velocity,acceleration]).all() or min(velocity,acceleration)<=0:
            raise ValueError('Velocity and acceleration must be finite and positive.')
        self.velocity_max,self.acceleration_max=velocity,acceleration
    def reset(self, position):
        self.position=np.array(position,float,copy=True)
        self.velocity=np.zeros(5)
        if self.position.shape!=(5,) or not np.isfinite(self.position).all():
            raise ValueError('Expected five finite start angles.')
    def check(self, position, dt):
        q=np.asarray(position,float)
        if q.shape!=(5,) or not np.isfinite(q).all() or not np.isfinite(dt) or dt<=0:
            raise ValueError('Invalid command or timestep.')
        velocity=(q-self.position)/dt
        acceleration=(velocity-self.velocity)/dt
        if np.any(np.abs(velocity)>self.velocity_max+1e-8):
            raise ValueError(f'final command velocity exceeds {self.velocity_max} rad/s: {velocity}')
        if np.any(np.abs(acceleration)>self.acceleration_max+1e-8):
            raise ValueError(f'final command acceleration exceeds {self.acceleration_max} rad/s^2: {acceleration}')
        self.position=q.copy();self.velocity=velocity


def assert_feasible(x,bounds,constraints,tolerance=1e-7):
    x=np.asarray(x,float)
    if (not np.isfinite(x).all() or np.any(x<bounds.lb-tolerance)
            or np.any(x>bounds.ub+tolerance)):
        raise RuntimeError('Optimizer returned invalid or out-of-bounds candidate.')
    for constraint in constraints:
        value=constraint.A@x
        if (not np.isfinite(value).all() or np.any(value<constraint.lb-tolerance)
                or np.any(value>constraint.ub+tolerance)):
            raise RuntimeError('Optimizer candidate violates a linear constraint.')


def candidate_settings(args):
    if not args.hardware_candidate:
        return 1.,None
    if args.controller!='mpcc' or args.scenario!='S1' or args.physics_hz!=100:
        raise ValueError('Hardware candidate currently requires MPCC, stationary S1, and 100 Hz physics.')
    scale=args.hardware_speed_scale
    if not np.isfinite(scale) or not 0<scale<=1:
        raise ValueError('Hardware speed scale must be in (0,1].')
    guard=CommandGuard(args.hardware_qdot,args.hardware_qdd)
    args.qdot_max=args.hardware_qdot
    return scale,guard
