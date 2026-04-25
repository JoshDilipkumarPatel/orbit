"""
collision.py - Continuous collision detection for fleets vs planets/sun.
Implements Conservative Advancement (CA) for moving targets.
"""

import math
from typing import Tuple, Optional, Callable
from utils import distance, ray_circle_intersection, SUN_RADIUS, CENTER

class CollisionDetector:
    """
    Provides methods to detect if a fleet's straight-line path collides with
    static obstacles (sun, static planets) or moving planets/comets.
    """

    @staticmethod
    def will_hit_sun(start: Tuple[float, float], angle: float) -> bool:
        """Check if ray from start at angle hits the sun."""
        return ray_circle_intersection(start, angle, CENTER, SUN_RADIUS)

    @staticmethod
    def will_hit_static_planet(start: Tuple[float, float], angle: float,
                               planet_center: Tuple[float, float], planet_radius: float) -> bool:
        """Check if ray hits a static planet."""
        return ray_circle_intersection(start, angle, planet_center, planet_radius)

    @staticmethod
    def find_collision_time_moving(
        fleet_start: Tuple[float, float],
        angle: float,
        speed: float,
        target_predictor: Callable[[float], Tuple[float, float]],
        target_radius: float,
        target_max_speed: float,
        max_time: float = 500.0,
        tolerance: float = 1e-3
    ) -> Optional[float]:
        """
        Conservative Advancement to find exact collision time between a fleet
        (moving at constant speed along a straight line) and a moving circular target.

        Args:
            fleet_start: Initial fleet position (x, y)
            angle: Fleet direction in radians
            speed: Fleet speed (units/turn)
            target_predictor: Function that returns target position at time t
            target_radius: Radius of target
            target_max_speed: Maximum speed of target (used for safe step bound)
            max_time: Maximum time to simulate
            tolerance: Distance tolerance for collision detection

        Returns:
            Collision time if collision occurs within max_time, else None.
        """
        t = 0.0
        pos = fleet_start
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)

        # Maximum relative speed bound (conservative)
        v_rel_max = speed + target_max_speed

        # Iterative advancement
        for _ in range(100):  # safety iteration limit
            target_pos = target_predictor(t)
            d = distance(pos, target_pos)

            if d <= target_radius + tolerance:
                return t  # collision detected

            if v_rel_max <= 0:
                break

            # Compute safe time step (distance to collision is at least d - target_radius)
            safe_dt = max(0.0, (d - target_radius) / v_rel_max)
            if safe_dt < 1e-6:
                # If step becomes too small, advance by a tiny amount to avoid infinite loop
                safe_dt = 1e-3

            t += safe_dt
            if t > max_time:
                break

            # Update fleet position
            pos = (pos[0] + speed * safe_dt * cos_a,
                   pos[1] + speed * safe_dt * sin_a)

        return None

    @staticmethod
    def will_fleet_hit_planet(
        fleet_start: Tuple[float, float],
        angle: float,
        speed: float,
        planet_id: int,
        state: 'GameState',
        max_time: float = 500.0
    ) -> bool:
        """
        Check if a fleet will hit a specific planet (static or orbiting/comet).
        Uses CA for moving planets, ray-circle for static.
        """
        from state import GameState  # avoid circular import
        planet = state.get_planet(planet_id)
        if not planet:
            return False

        if not planet.is_orbiting and not planet.is_comet:
            # Static planet: use ray-circle
            return CollisionDetector.will_hit_static_planet(
                fleet_start, angle, (planet.x, planet.y), planet.radius
            )

        # Moving planet: use CA
        def predictor(t_abs: float) -> Tuple[float, float]:
            # Convert absolute time t to turn offset from current turn
            turn_offset = t_abs
            # state.turn is current turn; position at current_turn + t
            abs_turn = state.turn + t_abs
            pos = state.get_planet_position(planet_id, abs_turn)
            if pos is None:
                # fallback to current
                return (planet.x, planet.y)
            return pos

        # Determine target max speed
        if planet.is_comet:
            path = state.get_comet_path(planet_id)
            target_max_speed = path.get_max_speed() if path else 0.0
        else:
            # Orbiting planet: tangential speed = orbital_radius * angular_velocity
            target_max_speed = planet.orbital_radius * abs(planet.angular_velocity)

        collision_time = CollisionDetector.find_collision_time_moving(
            fleet_start, angle, speed,
            predictor, planet.radius, target_max_speed, max_time
        )
        return collision_time is not None