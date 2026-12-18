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
    def preview(self, target, dt, lower, upper):
        """Generate the next bounded target from the last issued position and velocity."""
        error = target - self.position
        acceleration_step = self.acceleration_max * dt

        # Reduce the requested velocity as the target approaches so the command
        # can settle without reversing its velocity in a single physics step.
        stopping_speed = np.sqrt(2 * self.acceleration_max * np.abs(error))
        requested = np.sign(error) * np.minimum(np.abs(error) / dt, stopping_speed)

        # Reserve braking distance to the position limits after taking this step.
        def approach_speed(distance):
            return np.sqrt(acceleration_step**2 + 2 * self.acceleration_max
                           * np.maximum(distance, 0)) - acceleration_step

        minimum = np.maximum.reduce((
            np.full(5, -self.velocity_max), self.velocity - acceleration_step,
            -approach_speed(self.position - lower),
        ))
        maximum = np.minimum.reduce((
            np.full(5, self.velocity_max), self.velocity + acceleration_step,
            approach_speed(upper - self.position),
        ))
        if np.any(minimum > maximum):
            raise ValueError("No bounded final command can brake before a joint limit.")
        return self.position + dt * np.clip(requested, minimum, maximum)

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


def assert_feasible(x,bounds,constraints,tolerance=1e-7, *, labels=None):
    x=np.asarray(x,float)
    if (not np.isfinite(x).all() or np.any(x<bounds.lb-tolerance)
            or np.any(x>bounds.ub+tolerance)):
        raise RuntimeError('Optimizer returned invalid or out-of-bounds candidate.')
    for index, constraint in enumerate(constraints):
        value=constraint.A@x
        violation = np.maximum(np.asarray(constraint.lb) - value,
                               value - np.asarray(constraint.ub))
        if not np.isfinite(value).all() or np.any(violation > tolerance):
            label = labels[index] if labels is not None else f"linear constraint {index + 1}"
            raise RuntimeError(f"Optimizer candidate violates {label} (residual {np.max(violation):.6g}).")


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


def approach_samples(start, finish, dt, velocity_max, acceleration_max):
    """Sample a rest-to-rest quintic motion using conservative analytical bounds."""
    start = np.asarray(start, dtype=float)
    delta = np.asarray(finish, dtype=float) - start
    distance = np.max(np.abs(delta))
    duration = max(1.875 * distance / velocity_max,
                   np.sqrt((10 / np.sqrt(3)) * distance / acceleration_max))
    # Two extra ticks leave margin for roundoff at the command guard.
    steps = max(2, int(np.ceil(duration / dt)) + 2)
    u = np.arange(1, steps + 1) / steps
    scale = u**3 * (10 + u * (-15 + 6 * u))
    return start + scale[:, None] * delta
