"""
options.py - Hierarchical options framework for high-level strategy.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional
from state import GameState, Planet
from utils import distance, CENTER
import math

class Option(ABC):
    """Abstract base class for a high-level option."""
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def initiation_condition(self, state: GameState) -> bool:
        """Return True if this option can be started."""
        pass

    @abstractmethod
    def policy(self, state: GameState) -> List[Tuple[int, float, int]]:
        """Generate candidate moves aligned with this option."""
        pass

    @abstractmethod
    def termination_condition(self, state: GameState, elapsed_turns: int) -> bool:
        """Return True if option should terminate."""
        pass


class ExpandOption(Option):
    """Focus on capturing nearby neutral planets with high production."""
    def __init__(self):
        super().__init__("Expand")

    def initiation_condition(self, state: GameState) -> bool:
        return any(p.owner == -1 for p in state.planets)

    def policy(self, state: GameState) -> List[Tuple[int, float, int]]:
        moves = []
        my_planets = [p for p in state.planets if p.owner == state.player]
        neutrals = [p for p in state.planets if p.owner == -1]
        if not neutrals or not my_planets:
            return moves

        # Check if comet spawn is imminent (within 20 turns)
        next_comet_spawn = ((state.turn // 100) + 1) * 100 if state.turn % 100 != 0 else state.turn
        comet_prep_mode = (next_comet_spawn - state.turn) <= 20

        for mine in my_planets:
            best = None
            best_score = -float('inf')
            for neutral in neutrals:
                dist = math.hypot(mine.x - neutral.x, mine.y - neutral.y)
                # Base score: production / distance
                score = (neutral.production * 10) / (dist + 1)
                # Bonus for central planets during comet prep
                if comet_prep_mode:
                    dist_to_center = math.hypot(neutral.x - 50, neutral.y - 50)
                    if dist_to_center < 30:
                        score *= 2.0
                # Penalize high defender counts
                score /= (neutral.ships + 1)
                if score > best_score:
                    best_score = score
                    best = neutral
            if best:
                # Dynamic fleet sizing
                fleet_size = self._calculate_fleet_size(mine, best)
                if fleet_size > 0:
                    angle = math.atan2(best.y - mine.y, best.x - mine.x)
                    moves.append((mine.id, angle, fleet_size))
        return moves

    def _calculate_fleet_size(self, source: 'Planet', target: 'Planet') -> int:
        """Dynamic fleet sizing based on target defense and source economy."""
        base = max(15, min(int(source.ships * 0.6), int(target.ships * 1.5)))
        # Ensure minimum garrison remains
        min_garrison = 5 + 2 * source.production
        if source.ships - base < min_garrison:
            base = max(0, source.ships - min_garrison)
        return base if base >= 5 else 0

    def termination_condition(self, state: GameState, elapsed_turns: int) -> bool:
        if not any(p.owner == -1 for p in state.planets):
            return True
        return elapsed_turns > 30

class CometRushOption(Option):
    """Prepare to capture incoming comets."""
    def __init__(self):
        super().__init__("CometRush")
        self.target_comet_group = None

    def initiation_condition(self, state: GameState) -> bool:
        # Check if a comet spawn is imminent (within 20 turns)
        next_spawn = ((state.turn // 100) + 1) * 100 if state.turn % 100 != 0 else state.turn
        if state.turn % 100 == 0:
            next_spawn = state.turn
        return (next_spawn - state.turn) <= 20 and any(state.comet_planet_ids)

    def policy(self, state: GameState) -> List[Tuple[int, float, int]]:
        moves = []
        my_planets = [p for p in state.planets if p.owner == state.player]
        # Find comets (either existing or predicted spawn)
        comets = [state.get_planet(cid) for cid in state.comet_planet_ids if state.get_planet(cid)]
        for mine in my_planets:
            if comets:
                nearest_comet = min(comets, key=lambda c: distance(mine.pos, c.pos))
                ships_needed = nearest_comet.ships + 5
                if mine.ships >= ships_needed:
                    angle = math.atan2(nearest_comet.y - mine.y, nearest_comet.x - mine.x)
                    moves.append((mine.id, angle, ships_needed))
        return moves

    def termination_condition(self, state: GameState, elapsed_turns: int) -> bool:
        # Terminate once comet captured or left
        return elapsed_turns > 50 or not any(state.comet_planet_ids)


class DefendOption(Option):
    """Reinforce threatened planets."""
    def __init__(self):
        super().__init__("Defend")

    def initiation_condition(self, state: GameState) -> bool:
        # Check if any planet is under threat
        from defense import DefensePlanner
        planner = DefensePlanner()
        for planet in state.planets:
            if planet.owner == state.player:
                req = planner.required_garrison(planet, state)
                if req > planet.ships * 0.5:
                    return True
        return False

    def policy(self, state: GameState) -> List[Tuple[int, float, int]]:
        from defense import DefensePlanner
        planner = DefensePlanner()
        moves = []
        my_planets = [p for p in state.planets if p.owner == state.player]
        for planet in my_planets:
            req = planner.required_garrison(planet, state)
            if req > planet.ships:
                # Need reinforcements from other planets
                for other in my_planets:
                    if other.id != planet.id and other.ships > 10:
                        ships_to_send = min(other.ships - 5, req - planet.ships)
                        if ships_to_send > 0:
                            angle = math.atan2(planet.y - other.y, planet.x - other.x)
                            moves.append((other.id, angle, ships_to_send))
                            break
        return moves

    def termination_condition(self, state: GameState, elapsed_turns: int) -> bool:
        # Terminate when no threats
        from defense import DefensePlanner
        planner = DefensePlanner()
        for planet in state.planets:
            if planet.owner == state.player:
                req = planner.required_garrison(planet, state)
                if req > planet.ships * 0.2:
                    return False
        return True


class MetaController:
    """Selects and manages active option using UCB1 bandit."""
    def __init__(self):
        self.options = [ExpandOption(), CometRushOption(), DefendOption()]
        self.q_values = {opt.name: 0.0 for opt in self.options}
        self.counts = {opt.name: 0 for opt in self.options}
        self.active_option: Optional[Option] = None
        self.option_start_turn = 0
        self.total_selections = 0

    def select_option(self, state: GameState) -> Option:
        """Select an option using UCB1, respecting initiation conditions."""
        available = [opt for opt in self.options if opt.initiation_condition(state)]
        if not available:
            return self.options[0]  # fallback Expand

        # If active option not terminated, keep it
        if self.active_option and not self.active_option.termination_condition(state, state.turn - self.option_start_turn):
            return self.active_option

        # Otherwise, select new option
        self.total_selections += 1
        best_opt = None
        best_score = -float('inf')
        for opt in available:
            if self.counts[opt.name] == 0:
                score = float('inf')
            else:
                ucb = self.q_values[opt.name] + math.sqrt(2 * math.log(self.total_selections) / self.counts[opt.name])
                score = ucb
            if score > best_score:
                best_score = score
                best_opt = opt
        self.active_option = best_opt
        self.option_start_turn = state.turn
        return best_opt

    def update(self, option_name: str, reward: float):
        """Update Q-value for the option."""
        self.counts[option_name] += 1
        self.q_values[option_name] += (reward - self.q_values[option_name]) / self.counts[option_name]