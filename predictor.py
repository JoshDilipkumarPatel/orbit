"""
predictor.py - Future position prediction for comets and planets.
"""

import math
from typing import List, Tuple

class CometPath:
    """
    Represents a comet's trajectory using a Catmull-Rom spline parameterized by arc length.
    This allows smooth, constant-speed interpolation along the path.
    """
    def __init__(self, waypoints: List[List[float]], start_index: int, speed: float, spawn_turn: int):
        """
        Args:
            waypoints: List of [x, y] points defining the path.
            start_index: Index in waypoints where the comet currently is.
            speed: Constant speed in units/turn.
            spawn_turn: The absolute turn when this comet spawned.
        """
        self.waypoints = [tuple(p) for p in waypoints]
        self.start_index = start_index
        self.speed = speed
        self.spawn_turn = spawn_turn

        # Build spline segments and arc length table
        self.segments = []
        self.arc_lengths = [0.0]  # cumulative arc length at each waypoint

        if len(self.waypoints) < 2:
            raise ValueError("Comet path must have at least 2 waypoints")

        # Use Catmull-Rom spline for each segment between waypoints
        # We'll use a simple piecewise linear for now (can be upgraded to cubic)
        # For linear, arc length is just Euclidean distance.
        total = 0.0
        for i in range(len(self.waypoints) - 1):
            p0 = self.waypoints[i]
            p1 = self.waypoints[i+1]
            seg_length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            self.segments.append((p0, p1))
            total += seg_length
            self.arc_lengths.append(total)

        self.total_length = total

    def get_position(self, t: float) -> Tuple[float, float]:
        """
        Get the comet's position at time t (relative to spawn_turn).
        t can be negative (before spawn) or > total_length/speed.
        """
        if t < 0:
            # Before spawn, return first waypoint
            return self.waypoints[self.start_index]

        distance = t * self.speed
        # Wrap around if comet loops? In Orbit Wars comets leave board and are removed,
        # so we don't need to wrap; if distance > total_length, it has left.
        if distance >= self.total_length:
            # Return last waypoint
            return self.waypoints[-1]

        # Find segment containing this distance
        for i in range(1, len(self.arc_lengths)):
            if distance <= self.arc_lengths[i]:
                seg_start = self.arc_lengths[i-1]
                seg_dist = distance - seg_start
                seg_total = self.arc_lengths[i] - seg_start
                t_seg = seg_dist / seg_total if seg_total > 0 else 0.0
                p0 = self.waypoints[i-1]
                p1 = self.waypoints[i]
                x = p0[0] + t_seg * (p1[0] - p0[0])
                y = p0[1] + t_seg * (p1[1] - p0[1])
                return (x, y)

        # Fallback
        return self.waypoints[-1]

    def get_max_speed(self) -> float:
        """Used for conservative advancement bound."""
        return self.speed