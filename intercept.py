"""
intercept.py - Newton shooting method for finding intercept angles.
"""

import math
from typing import Tuple, Optional, Callable, List
from utils import distance, angle_between, normalize_angle, point_at_distance
from collision import CollisionDetector

class InterceptSolver:
    """
    Finds launch angle for a fleet to intercept a moving target.
    Uses multi-start Newton iteration on miss distance function.
    """

    @staticmethod
    def compute_miss_distance(
        start: Tuple[float, float],
        angle: float,
        speed: float,
        target_predictor: Callable[[float], Tuple[float, float]],
        t_arrival: float
    ) -> float:
        """Compute distance between fleet and target at given arrival time."""
        fleet_pos = point_at_distance(start, angle, speed * t_arrival)
        target_pos = target_predictor(t_arrival)
        return distance(fleet_pos, target_pos)

    @staticmethod
    def newton_shooting(
        start: Tuple[float, float],
        speed: float,
        target_predictor: Callable[[float], Tuple[float, float]],
        target_radius: float,
        initial_angle: float,
        initial_t: float,
        max_iter: int = 20,
        tol: float = 1e-3,
        dt_eps: float = 0.1,
        dtheta_eps: float = 1e-4
    ) -> Optional[Tuple[float, float]]:
        """
        Newton's method to solve for (angle, t) such that miss distance = 0.

        Returns (angle, t) if converged within tolerance, else None.
        """
        angle = initial_angle
        t = max(0.1, initial_t)  # ensure positive t

        for _ in range(max_iter):
            # Current miss distance and position
            fleet_pos = point_at_distance(start, angle, speed * t)
            target_pos = target_predictor(t)
            Fx = fleet_pos[0] - target_pos[0]
            Fy = fleet_pos[1] - target_pos[1]
            d = math.hypot(Fx, Fy)

            if d <= target_radius + tol:
                return (angle, t)

            # Compute partial derivatives via finite differences
            # dF/dangle
            fleet_pos_da = point_at_distance(start, angle + dtheta_eps, speed * t)
            dFx_da = (fleet_pos_da[0] - fleet_pos[0]) / dtheta_eps
            dFy_da = (fleet_pos_da[1] - fleet_pos[1]) / dtheta_eps

            # dF/dt
            fleet_pos_dt = point_at_distance(start, angle, speed * (t + dt_eps))
            target_pos_dt = target_predictor(t + dt_eps)
            dFx_dt = (fleet_pos_dt[0] - fleet_pos[0] - (target_pos_dt[0] - target_pos[0])) / dt_eps
            dFy_dt = (fleet_pos_dt[1] - fleet_pos[1] - (target_pos_dt[1] - target_pos[1])) / dt_eps

            # Newton step: solve J * delta = -F
            # J = [dFx/da, dFx/dt; dFy/da, dFy/dt]
            det = dFx_da * dFy_dt - dFx_dt * dFy_da
            if abs(det) < 1e-12:
                break  # singular, abort

            delta_angle = (-Fy * dFx_dt + Fx * dFy_dt) / det
            delta_t = (Fy * dFx_da - Fx * dFy_da) / det

            # Update with line search to ensure reduction
            alpha = 1.0
            for _ in range(5):
                new_angle = angle + alpha * delta_angle
                new_t = t + alpha * delta_t
                if new_t <= 0:
                    new_t = 0.1
                new_fleet = point_at_distance(start, new_angle, speed * new_t)
                new_target = target_predictor(new_t)
                new_d = distance(new_fleet, new_target)
                if new_d < d:
                    angle, t = new_angle, new_t
                    break
                alpha *= 0.5
            else:
                # No improvement, stop
                break

        return None

    @staticmethod
    def find_intercept_angle(
        source_planet: 'Planet',
        target_planet_id: int,
        speed: float,
        state: 'GameState',
        max_offset: int = 50,
        step: int = 2
    ) -> Optional[float]:
        """
        Find optimal launch angle to intercept target planet from source.
        Uses multi-start Newton shooting with seeds from future target positions.

        Returns angle in radians, or None if no valid intercept found.
        """
        from state import Planet  # avoid circular

        target = state.get_planet(target_planet_id)
        if not target:
            return None

        # Build target predictor function
        def target_predictor(dt: float) -> Tuple[float, float]:
            abs_turn = state.turn + dt
            pos = state.get_planet_position(target_planet_id, abs_turn)
            if pos is None:
                return (target.x, target.y)
            return pos

        # Determine target max speed for CA later, not needed here
        start_pos = (source_planet.x, source_planet.y)
        best_angle = None
        best_miss = float('inf')

        # Generate seeds by sampling future target positions
        for offset in range(0, max_offset + 1, step):
            t_guess = offset
            target_pos = target_predictor(t_guess)
            seed_angle = angle_between(start_pos, target_pos)

            # Run Newton from this seed
            result = InterceptSolver.newton_shooting(
                start_pos, speed, target_predictor, target.radius,
                seed_angle, t_guess, max_iter=15, tol=0.5
            )
            if result:
                angle, t_arrival = result
                # Verify with collision detection (CA) to ensure no obstacles
                # Check sun collision
                if CollisionDetector.will_hit_sun(start_pos, angle):
                    continue
                # Could also check static planet collisions here, but that's expensive.
                # For now, trust Newton's convergence.
                miss = InterceptSolver.compute_miss_distance(
                    start_pos, angle, speed, target_predictor, t_arrival
                )
                if miss < best_miss:
                    best_miss = miss
                    best_angle = angle
                    if miss <= target.radius + 1.0:
                        return angle  # good enough

        # Fallback: if Newton fails, try binary search around direct angle to current target
        if best_angle is None:
            direct_angle = angle_between(start_pos, (target.x, target.y))
            lo, hi = direct_angle - 0.5, direct_angle + 0.5
            for _ in range(15):
                mid = (lo + hi) / 2
                # evaluate miss at a typical travel time (estimate distance/speed)
                dist = distance(start_pos, (target.x, target.y))
                t_est = dist / speed
                miss_mid = InterceptSolver.compute_miss_distance(
                    start_pos, mid, speed, target_predictor, t_est
                )
                miss_lo = InterceptSolver.compute_miss_distance(
                    start_pos, lo, speed, target_predictor, t_est
                )
                if miss_lo < miss_mid:
                    hi = mid
                else:
                    lo = mid
            best_angle = (lo + hi) / 2

        return best_angle