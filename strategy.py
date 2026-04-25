"""
strategy.py - Strategy selection and candidate move generation.
"""

from typing import List, Tuple
from state import GameState

class StrategySelector:
    """Selects high-level strategy and generates candidate moves."""

    def __init__(self):
        pass

    def generate_candidates(self, state: GameState, max_per_planet: int = 2) -> List[Tuple[int, float, int]]:
        """Generate list of promising (planet_id, angle, ships) moves."""
        # Placeholder: implement based on current strategy
        moves = []
        my_planets = [p for p in state.planets if p.owner == state.player]
        for planet in my_planets:
            # For now, simple nearest neutral
            neutrals = [p for p in state.planets if p.owner == -1]
            if neutrals:
                nearest = min(neutrals, key=lambda t: math.hypot(planet.x - t.x, planet.y - t.y))
                ships = min(planet.ships, nearest.ships + 1)
                angle = math.atan2(nearest.y - planet.y, nearest.x - planet.x)
                moves.append((planet.id, angle, ships))
        return moves