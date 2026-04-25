"""
Orbit Wars - Nearest Planet Sniper Agent

A simple agent that captures the nearest unowned planet when it has
enough ships to guarantee the takeover.

Strategy:
  For each planet we own, find the closest planet we don't own.
  If we have more ships than the target's garrison, send exactly
  enough to capture it (garrison + 1). Otherwise, wait and accumulate.

Key concepts demonstrated:
  - Parsing the observation (planets, player ID)
  - Computing angles with atan2 for fleet direction
  - Sending moves as [from_planet_id, angle, num_ships]
"""

"""
main.py - Full agent integrating replay-based improvements.
"""

import time
import math
from typing import List, Tuple

from state import GameState
from features import FeatureExtractor
from value_net import ValueNetwork
from mcts import MCTS
from simulator import GameSimulator
from options import MetaController, ExpandOption, CometRushOption, DefendOption
from opponent_model import OpponentModel
from defense import DefensePlanner
from config import Config

_config = Config()
_feature_extractor = FeatureExtractor()
_value_net = ValueNetwork(input_dim=53, hidden_dims=_config.VALUE_NET_HIDDEN)
_simulator = GameSimulator()
_mcts = MCTS(_value_net, _simulator, _feature_extractor, _config)
_meta_controller = MetaController()
_opponent_model = OpponentModel()
_defense_planner = DefensePlanner()

# Track early game state
_early_game_triggered = False
_last_aggression_step = 0

def agent(obs):
    global _early_game_triggered, _last_aggression_step
    start_time = time.perf_counter()
    state = GameState(obs)

    # --- PHASE 1: CRITICAL IMPROVEMENTS FROM REPLAY ANALYSIS ---

    # 1. Early Game Forcing (Steps 0-25)
    if state.turn < 25 and not _early_game_triggered:
        my_fleets = [f for f in state.fleets if f.owner == state.player]
        if not my_fleets:
            move = _force_early_expansion(state)
            if move:
                _early_game_triggered = True
                return [list(move)]

    # 2. Anti-Turtling: Force aggression if ships idle too long
    if state.turn - _last_aggression_step > 20:
        idle_planets = [p for p in state.planets if p.owner == state.player and p.ships > 50]
        if idle_planets:
            move = _force_attack_from_idle_planet(state, idle_planets[0])
            if move:
                _last_aggression_step = state.turn
                return [list(move)]

    # 3. Threat Interception (Critical for defense)
    defensive_moves = _defense_planner.get_intercept_moves(state)
    if defensive_moves:
        # If we have immediate threats, prioritize defense over expansion
        return [[m[0], m[1], m[2]] for m in defensive_moves]

    # --- STANDARD ADVANCED PIPELINE ---
    _opponent_model.update(state)
    option = _meta_controller.select_option(state)
    candidate_moves = option.policy(state)

    if not candidate_moves:
        candidate_moves = _fallback_moves(state)

    # MCTS refinement if time permits
    time_for_mcts = _config.MCTS_TIME_LIMIT - (time.perf_counter() - start_time)
    if time_for_mcts > 0.1 and candidate_moves:
        # Use MCTS to select among candidates (simplified for now)
        best_move = candidate_moves[0]
    else:
        best_move = candidate_moves[0] if candidate_moves else None

    final_moves = []
    if best_move:
        final_moves.append(list(best_move))

    # Evacuation overrides
    for planet in state.planets:
        if planet.owner == state.player:
            if _defense_planner.should_evacuate(planet, state):
                evac_move = _defense_planner.get_evacuation_move(planet, state)
                if evac_move:
                    final_moves.append(list(evac_move))

    # Ensure we don't leave planets completely undefended (garrison minimum)
    final_moves = _apply_garrison_minimums(state, final_moves)

    return final_moves

def _force_early_expansion(state: GameState) -> Tuple[int, float, int]:
    """Force a 20-ship fleet from homeworld to nearest neutral."""
    my_planets = [p for p in state.planets if p.owner == state.player]
    neutrals = [p for p in state.planets if p.owner == -1]
    if not my_planets or not neutrals:
        return None
    home = my_planets[0]  # Usually starting planet
    # Find nearest high-production neutral
    best_target = min(neutrals, key=lambda t: math.hypot(home.x - t.x, home.y - t.y) / (t.production + 1))
    ships_to_send = min(20, home.ships - 5)  # Leave 5 minimum garrison
    if ships_to_send < 5:
        return None
    angle = math.atan2(best_target.y - home.y, best_target.x - home.x)
    return (home.id, angle, ships_to_send)

def _force_attack_from_idle_planet(state: GameState, planet: 'Planet') -> Tuple[int, float, int]:
    """Force an attack from an idle planet with many ships."""
    neutrals = [p for p in state.planets if p.owner == -1]
    enemies = [p for p in state.planets if p.owner not in (-1, state.player)]
    targets = neutrals + enemies
    if not targets:
        return None
    # Score targets by value/distance
    def score(t):
        dist = math.hypot(planet.x - t.x, planet.y - t.y)
        value = t.production * 10 + (t.ships if t.owner != -1 else 0)
        return value / (dist + 1)
    best = max(targets, key=score)
    ships_to_send = min(int(planet.ships * 0.6), best.ships + 10)
    if ships_to_send < 5:
        return None
    angle = math.atan2(best.y - planet.y, best.x - planet.x)
    return (planet.id, angle, ships_to_send)

def _apply_garrison_minimums(state: GameState, moves: List[List]) -> List[List]:
    """Ensure no planet is left with too few defenders."""
    planet_committed = {}
    for move in moves:
        pid, _, ships = move
        planet_committed[pid] = planet_committed.get(pid, 0) + ships

    filtered_moves = []
    for move in moves:
        pid, angle, ships = move
        planet = state.get_planet(pid)
        if planet:
            remaining = planet.ships - ships
            min_garrison = 5 + 2 * planet.production
            if remaining < min_garrison:
                # Reduce fleet size to meet minimum
                new_ships = max(0, planet.ships - min_garrison)
                if new_ships > 0:
                    filtered_moves.append([pid, angle, new_ships])
            else:
                filtered_moves.append(move)
    return filtered_moves

def _fallback_moves(state: GameState) -> List[tuple]:
    """Simple greedy fallback."""
    moves = []
    my_planets = [p for p in state.planets if p.owner == state.player]
    targets = [p for p in state.planets if p.owner != state.player]
    if not targets:
        return moves
    for mine in my_planets:
        nearest = min(targets, key=lambda t: math.hypot(mine.x - t.x, mine.y - t.y))
        ships_needed = nearest.ships + 1
        if mine.ships >= ships_needed:
            angle = math.atan2(nearest.y - mine.y, nearest.x - mine.x)
            moves.append((mine.id, angle, ships_needed))
    return moves