"""
features.py - Feature extraction for state evaluation.
Computes a 53-dimensional feature vector for the neural value network.
"""

import math
from typing import List, Tuple, Dict
from state import GameState, Planet, Fleet
from utils import distance, CENTER, SUN_RADIUS

class FeatureExtractor:
    """Extracts features from a GameState for value estimation."""

    def __init__(self):
        # Cache for influence map grid (10x10)
        self.grid_size = 10
        self.cell_size = 100.0 / self.grid_size
        self.influence_sigma = 15.0  # Gaussian falloff

    def extract(self, state: GameState) -> List[float]:
        """Return feature vector as list of floats."""
        features = []

        # 1-4: Global ships and production
        my_ships = self._total_ships(state, state.player)
        enemy_ships = self._total_enemy_ships(state)
        total_ships = my_ships + enemy_ships + 1e-6
        features.append(my_ships / total_ships)  # 1
        features.append(my_ships - enemy_ships)  # 2 (raw diff)

        my_prod = self._total_production(state, state.player)
        enemy_prod = self._total_enemy_production(state)
        total_prod = my_prod + enemy_prod + 1e-6
        features.append(my_prod / total_prod)     # 3
        features.append(my_prod - enemy_prod)     # 4

        # 5-9: Influence map integrals over radial bands
        influence_grid = self._compute_influence_grid(state)
        bands = self._radial_band_sums(influence_grid)
        features.extend(bands)  # 5-9

        # 10: Sum of incoming enemy fleet ships discounted
        threat_sum = self._discounted_threat(state)
        features.append(threat_sum)  # 10

        # 11: Max single threat to any of my planets
        max_threat = self._max_threat(state)
        features.append(max_threat)  # 11

        # 12-14: Orbital alignment scores to top 3 neutral planets
        alignment_scores = self._orbital_alignment_scores(state, top_k=3)
        features.extend(alignment_scores)  # 12-14

        # 15-18: Comet control values (up to 4 active groups)
        comet_values = self._comet_control_values(state)
        # Pad to 4 dimensions
        while len(comet_values) < 4:
            comet_values.append(0.0)
        features.extend(comet_values[:4])  # 15-18

        # 19-22: Symmetry moments (mean x,y, var x,y in fundamental quadrant)
        sym_features = self._symmetry_moments(state)
        features.extend(sym_features)  # 19-22

        # 23: Game phase (normalized turn)
        features.append(state.turn / 500.0)  # 23

        # 24: Ship advantage ratio (mine / max enemy)
        max_enemy_ships = self._max_enemy_ships(state)
        adv_ratio = my_ships / (max_enemy_ships + 1e-6)
        features.append(adv_ratio)  # 24

        # 25-28: Opponent belief posteriors (to be filled by opponent model)
        # For now, placeholder zeros; will be set elsewhere.
        features.extend([0.0, 0.0, 0.0, 0.0])  # 25-28

        # Additional features to reach 53 (optional, can expand later)
        # For now, pad with zeros to keep dimensionality consistent.
        # In full implementation, add more detailed features.
        while len(features) < 53:
            features.append(0.0)

        return features

    # --- Helper methods ---

    def _total_ships(self, state: GameState, player: int) -> int:
        total = sum(p.ships for p in state.planets if p.owner == player)
        total += sum(f.ships for f in state.fleets if f.owner == player)
        return total

    def _total_enemy_ships(self, state: GameState) -> int:
        total = 0
        for p in state.planets:
            if p.owner not in (-1, state.player):
                total += p.ships
        for f in state.fleets:
            if f.owner not in (-1, state.player):
                total += f.ships
        return total

    def _total_production(self, state: GameState, player: int) -> int:
        return sum(p.production for p in state.planets if p.owner == player)

    def _total_enemy_production(self, state: GameState) -> int:
        return sum(p.production for p in state.planets if p.owner not in (-1, state.player))

    def _max_enemy_ships(self, state: GameState) -> int:
        max_ships = 0
        for player_id in set(p.owner for p in state.planets if p.owner not in (-1, state.player)):
            ships = self._total_ships(state, player_id)
            if ships > max_ships:
                max_ships = ships
        return max_ships

    def _compute_influence_grid(self, state: GameState) -> List[List[float]]:
        """Compute influence map on 10x10 grid. Positive for my influence, negative for enemy."""
        grid = [[0.0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for planet in state.planets:
            if planet.owner == -1:
                continue
            sign = 1.0 if planet.owner == state.player else -1.0
            weight = planet.production * (1.0 + planet.ships / 100.0)
            cx, cy = planet.x, planet.y
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    cell_x = (j + 0.5) * self.cell_size
                    cell_y = (i + 0.5) * self.cell_size
                    dist = math.hypot(cell_x - cx, cell_y - cy)
                    influence = sign * weight * math.exp(-dist**2 / (2 * self.influence_sigma**2))
                    grid[i][j] += influence
        return grid

    def _radial_band_sums(self, grid: List[List[float]]) -> List[float]:
        """Sum influence in 5 radial bands from sun center."""
        bands = [0.0] * 5
        center = (self.grid_size // 2, self.grid_size // 2)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                dx = j - center[1]
                dy = i - center[0]
                dist_cells = math.hypot(dx, dy)
                # Map to band index (0-4)
                band_idx = min(4, int(dist_cells / (self.grid_size//2) * 5))
                bands[band_idx] += grid[i][j]
        return bands

    def _discounted_threat(self, state: GameState) -> float:
        """Sum of incoming enemy fleet ships discounted by 0.9^turns_to_arrival."""
        threat_sum = 0.0
        gamma = 0.9
        my_planets = [p for p in state.planets if p.owner == state.player]
        for fleet in state.fleets:
            if fleet.owner == state.player or fleet.owner == -1:
                continue
            # Estimate which planet it's heading toward (simplified: closest planet)
            for planet in my_planets:
                # Check if fleet will hit this planet
                # For performance, approximate: if angle roughly points to planet
                fleet_dir = (math.cos(fleet.angle), math.sin(fleet.angle))
                to_planet = (planet.x - fleet.x, planet.y - fleet.y)
                dist = math.hypot(*to_planet)
                if dist < 1e-6:
                    continue
                to_planet_norm = (to_planet[0]/dist, to_planet[1]/dist)
                dot = fleet_dir[0]*to_planet_norm[0] + fleet_dir[1]*to_planet_norm[1]
                if dot > 0.8:  # roughly heading there
                    travel_time = dist / fleet.speed
                    threat_sum += fleet.ships * (gamma ** travel_time)
                    break
        return threat_sum

    def _max_threat(self, state: GameState) -> float:
        """Max single threat (fleet ships) to any of my planets."""
        max_threat = 0.0
        my_planets = [p for p in state.planets if p.owner == state.player]
        for planet in my_planets:
            for fleet in state.fleets:
                if fleet.owner == state.player or fleet.owner == -1:
                    continue
                # Simple check if fleet is heading toward planet
                to_planet = (planet.x - fleet.x, planet.y - fleet.y)
                dist = math.hypot(*to_planet)
                if dist > 30:  # only consider close threats
                    continue
                fleet_dir = (math.cos(fleet.angle), math.sin(fleet.angle))
                dot = (to_planet[0]*fleet_dir[0] + to_planet[1]*fleet_dir[1]) / dist
                if dot > 0.9:
                    if fleet.ships > max_threat:
                        max_threat = fleet.ships
        return max_threat

    def _orbital_alignment_scores(self, state: GameState, top_k: int = 3) -> List[float]:
        """Compute cosine of angular difference to top neutral planets."""
        scores = []
        neutrals = [p for p in state.planets if p.owner == -1 and p.production > 0]
        my_planets = [p for p in state.planets if p.owner == state.player]
        if not my_planets or not neutrals:
            return [0.0] * top_k

        # Sort neutrals by production
        neutrals.sort(key=lambda p: p.production, reverse=True)
        neutrals = neutrals[:top_k]

        for neutral in neutrals:
            best_score = -1.0
            for mine in my_planets:
                # Angular difference between my planet's position vector and neutral's
                my_angle = math.atan2(mine.y - CENTER[1], mine.x - CENTER[0])
                neutral_angle = math.atan2(neutral.y - CENTER[1], neutral.x - CENTER[0])
                diff = abs((my_angle - neutral_angle + math.pi) % (2*math.pi) - math.pi)
                score = math.cos(diff)  # 1 if aligned, -1 if opposite
                if score > best_score:
                    best_score = score
            scores.append(best_score)
        while len(scores) < top_k:
            scores.append(0.0)
        return scores

    def _comet_control_values(self, state: GameState) -> List[float]:
        """Return value of each comet group: production * remaining_turns + ships."""
        values = []
        for comet_id in state.comet_planet_ids:
            planet = state.get_planet(comet_id)
            if not planet:
                continue
            path = state.get_comet_path(comet_id)
            if path:
                total_turns = path.total_length / path.speed
                elapsed = state.turn - path.spawn_turn
                remaining = max(0, total_turns - elapsed)
            else:
                remaining = 10  # guess
            value = planet.production * remaining + planet.ships
            if planet.owner == state.player:
                values.append(value)
            else:
                values.append(-value)  # negative value if enemy controlled
        return values

    def _symmetry_moments(self, state: GameState) -> List[float]:
        """Map owned planets to fundamental quadrant [0,50]x[0,50] and compute moments."""
        my_planets = [p for p in state.planets if p.owner == state.player]
        if not my_planets:
            return [0.0, 0.0, 0.0, 0.0]

        xs = []
        ys = []
        for p in my_planets:
            # Map to first quadrant
            x = p.x if p.x <= 50 else 100 - p.x
            y = p.y if p.y <= 50 else 100 - p.y
            xs.append(x)
            ys.append(y)
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        var_x = sum((x - mean_x)**2 for x in xs) / len(xs)
        var_y = sum((y - mean_y)**2 for y in ys) / len(ys)
        return [mean_x / 50.0, mean_y / 50.0, var_x / 2500.0, var_y / 2500.0]