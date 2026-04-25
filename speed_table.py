"""
speed_table.py - Precomputed fleet speed based on ship count.
"""

import math

MAX_SHIPS = 1000
MAX_SPEED = 6.0
MIN_SPEED = 1.0

def compute_speed(ships: int) -> float:
    """Compute fleet speed given number of ships."""
    if ships <= 1:
        return MIN_SPEED
    if ships >= MAX_SHIPS:
        return MAX_SPEED
    # Formula: speed = 1.0 + (maxSpeed - 1.0) * (log(ships) / log(1000)) ^ 1.5
    log_ships = math.log(ships)
    log_1000 = math.log(1000)
    factor = (log_ships / log_1000) ** 1.5
    return MIN_SPEED + (MAX_SPEED - MIN_SPEED) * factor

# Precompute table
SPEED_TABLE = [0.0] * (MAX_SHIPS + 1)
for s in range(1, MAX_SHIPS + 1):
    SPEED_TABLE[s] = compute_speed(s)

def get_speed(ships: int) -> float:
    """Return fleet speed for given ship count (clamped)."""
    if ships < 1:
        return MIN_SPEED
    if ships > MAX_SHIPS:
        return MAX_SPEED
    return SPEED_TABLE[ships]