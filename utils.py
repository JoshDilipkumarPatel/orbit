"""
utils.py - Utility functions for geometry and math.
"""

import math
from typing import Tuple

# Constants
CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
BOARD_SIZE = 100.0
EPS = 1e-6

def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance between two points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def ray_circle_intersection(start: Tuple[float, float], angle: float,
                            circle_center: Tuple[float, float], radius: float) -> bool:
    """
    Check if a ray starting at 'start' with direction 'angle' intersects a circle.
    """
    dx = circle_center[0] - start[0]
    dy = circle_center[1] - start[1]
    ux = math.cos(angle)
    uy = math.sin(angle)
    # Projection of vector to circle onto ray direction
    proj = dx * ux + dy * uy
    if proj < 0:
        return False  # circle is behind the ray
    # Closest point on ray to circle center
    closest_x = start[0] + proj * ux
    closest_y = start[1] + proj * uy
    dist_sq = (closest_x - circle_center[0])**2 + (closest_y - circle_center[1])**2
    return dist_sq <= radius**2

def angle_between(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Return angle from p1 to p2 in radians."""
    return math.atan2(p2[1] - p1[1], p2[0] - p1[0])

def normalize_angle(angle: float) -> float:
    """Wrap angle to [0, 2π)."""
    return angle % (2 * math.pi)

def point_at_distance(start: Tuple[float, float], angle: float, dist: float) -> Tuple[float, float]:
    """Return point at given distance and angle from start."""
    return (start[0] + dist * math.cos(angle), start[1] + dist * math.sin(angle))