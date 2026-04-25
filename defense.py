"""
defense.py - Defensive planning: JIT garrison, evacuation, and threat interception.
"""

import math
from typing import List, Dict, Tuple, Optional
from state import GameState, Planet, Fleet
from collision import CollisionDetector

class DefensePlanner:
    def __init__(self):
        self.feint_threshold_ratio = 0.1

    def get_intercept_moves(self, state: GameState) -> List[Tuple[int, float, int]]:
        """
        Generate moves to intercept incoming enemy fleets threatening our planets.
        Critical improvement from replay: actively defend, don't just garrison.
        """
        moves = []
        my_planets = {p.id: p for p in state.planets if p.owner == state.player}
        if not my_planets:
            return moves

        for fleet in state.fleets:
            if fleet.owner == state.player or fleet.owner == -1:
                continue

            target_planet = self._predict_target(fleet, list(my_planets.values()))
            if not target_planet:
                continue

            dist_to_target = math.hypot(fleet.x - target_planet.x, fleet.y - target_planet.y)
            arrival_turn = state.turn + (dist_to_target / fleet.speed if fleet.speed > 0 else 1000)

            for pid, planet in my_planets.items():
                if planet.id == target_planet.id:
                    continue
                dist_to_intercept = math.hypot(planet.x - fleet.x, planet.y - fleet.y)
                intercept_speed = 3.0  # average fleet speed
                travel_time = dist_to_intercept / intercept_speed
                if state.turn + travel_time < arrival_turn - 2:
                    ships_needed = int(fleet.ships * 1.2)
                    if planet.ships >= ships_needed + 5:
                        angle = math.atan2(fleet.y - planet.y, fleet.x - planet.x)
                        moves.append((planet.id, angle, ships_needed))
                        break

        return moves

    def _predict_target(self, fleet: Fleet, my_planets: List[Planet]) -> Optional[Planet]:
        """Predict which planet an enemy fleet is heading towards."""
        if not my_planets:
            return None
        fleet_dir = (math.cos(fleet.angle), math.sin(fleet.angle))
        best_planet = None
        best_score = -1.0
        for planet in my_planets:
            to_planet = (planet.x - fleet.x, planet.y - fleet.y)
            dist = math.hypot(*to_planet)
            if dist < 1e-6:
                continue
            to_planet_norm = (to_planet[0]/dist, to_planet[1]/dist)
            dot = fleet_dir[0]*to_planet_norm[0] + fleet_dir[1]*to_planet_norm[1]
            score = dot / (dist + 1)
            if score > best_score:
                best_score = score
                best_planet = planet
        return best_planet if best_score > 0.8 else None

    def required_garrison(self, planet: Planet, state: GameState) -> int:
        """Compute minimum ships needed to survive incoming threats."""
        threats: List[Tuple[float, int]] = []  # (arrival_turn, ships)
        for fleet in state.fleets:
            if fleet.owner == state.player or fleet.owner == -1:
                continue
            if CollisionDetector.will_fleet_hit_planet(
                fleet.pos, fleet.angle, fleet.speed, planet.id, state, max_time=100.0
            ):
                dist = math.hypot(planet.x - fleet.x, planet.y - fleet.y)
                travel_time = dist / fleet.speed if fleet.speed > 0 else 1000
                arrival = state.turn + travel_time
                threats.append((arrival, fleet.ships))

        if not threats:
            return 0

        threats.sort(key=lambda x: x[0])
        filtered = []
        for arr, ships in threats:
            if ships >= self.feint_threshold_ratio * planet.ships:
                filtered.append((arr, ships))
        if not filtered:
            return 0

        garrison = planet.ships
        last_turn = state.turn
        max_required = 0
        for arr, ships in filtered:
            garrison += planet.production * (arr - last_turn)
            last_turn = arr
            if ships > garrison:
                deficit = ships - garrison
                if deficit > max_required:
                    max_required = deficit
            garrison = max(0, garrison - ships)
        return max_required

    def should_evacuate(self, planet: Planet, state: GameState) -> bool:
        """Return True if we should abandon the planet."""
        req = self.required_garrison(planet, state)
        if req <= planet.ships:
            return False
        if self._can_reinforce(planet, state):
            return False
        ships_value = planet.ships
        production_value = planet.production * 20  # rough remaining game value
        return ships_value > production_value * 2.0

    def _can_reinforce(self, planet: Planet, state: GameState) -> bool:
        """Check if any friendly planet can send help in time."""
        my_planets = [p for p in state.planets if p.owner == state.player and p.id != planet.id]
        for other in my_planets:
            if other.ships < 10:
                continue
            dist = math.hypot(planet.x - other.x, planet.y - other.y)
            speed = 2.0  # rough estimate
            travel_time = dist / speed
            # Simplified: assume we can reinforce if we have spare ships
            return True
        return False

    def get_evacuation_move(self, planet: Planet, state: GameState) -> Optional[Tuple[int, float, int]]:
        """Generate a move to evacuate ships to safest friendly planet."""
        my_planets = [p for p in state.planets if p.owner == state.player and p.id != planet.id]
        if not my_planets:
            return None
        safest = min(my_planets, key=lambda p: self.required_garrison(p, state))
        angle = math.atan2(safest.y - planet.y, safest.x - planet.x)
        return (planet.id, angle, planet.ships)