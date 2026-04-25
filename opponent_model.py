"""
opponent_model.py - Bayesian opponent modeling with change-point detection.
"""

import math
from typing import List, Dict, Tuple
from state import GameState

class OpponentModel:
    """
    Maintains a Bayesian belief over opponent playstyles.
    Types: Aggressive, Economic, Balanced, CometRusher.
    """

    def __init__(self, num_players: int = 4):
        self.types = ['Aggressive', 'Economic', 'Balanced', 'CometRusher']
        self.num_types = len(self.types)
        # Prior: uniform
        self.beliefs: Dict[int, List[float]] = {}  # player_id -> [probabilities]
        # Likelihood parameters: (mean, std) for (aggression_score, expansion_rate)
        self.likelihood_params = {
            'Aggressive': (0.7, 0.2, 0.3, 0.1),
            'Economic':   (0.2, 0.1, 0.7, 0.2),
            'Balanced':   (0.4, 0.15, 0.5, 0.15),
            'CometRusher':(0.5, 0.2, 0.4, 0.2)
        }
        # Change-point detection
        self.surprise_history: Dict[int, List[float]] = {}
        self.change_threshold = 2.5
        self.window_size = 5

    def initialize_player(self, player_id: int):
        if player_id not in self.beliefs:
            self.beliefs[player_id] = [1.0 / self.num_types] * self.num_types
            self.surprise_history[player_id] = []

    def update(self, state: GameState):
        """Update beliefs for all opponents based on current turn observations."""
        for planet in state.planets:
            owner = planet.owner
            if owner == -1 or owner == state.player:
                continue
            self.initialize_player(owner)

        for fleet in state.fleets:
            owner = fleet.owner
            if owner == -1 or owner == state.player:
                continue
            self.initialize_player(owner)

        # For each opponent, compute features and update
        for opp in self.beliefs.keys():
            features = self._extract_opponent_features(state, opp)
            if features:
                self._bayesian_update(opp, features)
                self._check_change_point(opp, state)

    def _extract_opponent_features(self, state: GameState, player_id: int) -> Tuple[float, float]:
        """Compute (aggression_score, expansion_rate) for opponent."""
        total_ships = sum(p.ships for p in state.planets if p.owner == player_id)
        total_ships += sum(f.ships for f in state.fleets if f.owner == player_id)
        if total_ships == 0:
            return None
        # Aggression: proportion of ships launched this turn (approximate)
        # We don't have direct launch info, so use fleets created this turn? Not possible.
        # Instead, use ratio of fleet ships to total ships as proxy for aggression.
        fleet_ships = sum(f.ships for f in state.fleets if f.owner == player_id)
        aggression = fleet_ships / (total_ships + 1e-6)
        # Expansion: number of planets captured recently (simplified: total planets owned)
        planets_owned = sum(1 for p in state.planets if p.owner == player_id)
        total_planets = sum(1 for p in state.planets if p.owner != -1)
        expansion = planets_owned / (total_planets + 1e-6)
        return (aggression, expansion)

    def _bayesian_update(self, player_id: int, features: Tuple[float, float]):
        """Update belief using Bayes rule."""
        aggression, expansion = features
        likelihoods = []
        for t in self.types:
            mu_a, std_a, mu_e, std_e = self.likelihood_params[t]
            # Gaussian likelihood
            like_a = self._gaussian_pdf(aggression, mu_a, std_a)
            like_e = self._gaussian_pdf(expansion, mu_e, std_e)
            likelihoods.append(like_a * like_e)
        # Multiply prior by likelihood
        new_belief = [self.beliefs[player_id][i] * likelihoods[i] for i in range(self.num_types)]
        # Normalize
        total = sum(new_belief)
        if total > 0:
            self.beliefs[player_id] = [b / total for b in new_belief]

    def _gaussian_pdf(self, x: float, mean: float, std: float) -> float:
        """Probability density of normal distribution."""
        if std == 0:
            return 1.0 if abs(x - mean) < 1e-6 else 0.0
        exponent = -0.5 * ((x - mean) / std) ** 2
        return math.exp(exponent) / (std * math.sqrt(2 * math.pi))

    def _check_change_point(self, player_id: int, state: GameState):
        """Detect if opponent's strategy has changed significantly."""
        # Compute predictive surprise
        features = self._extract_opponent_features(state, player_id)
        if features:
            aggression, expansion = features
        # Placeholder: for now, skip
        pass

    def get_belief(self, player_id: int) -> List[float]:
        self.initialize_player(player_id)
        return self.beliefs[player_id]

    def get_most_likely_type(self, player_id: int) -> str:
        probs = self.get_belief(player_id)
        idx = max(range(self.num_types), key=lambda i: probs[i])
        return self.types[idx]