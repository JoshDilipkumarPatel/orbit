"""
simulator.py - Accurate forward simulation of game state for rollouts and lookahead.
"""

import copy
import math
from typing import List, Tuple, Dict, Optional
from state import GameState, Planet, Fleet
from speed_table import get_speed
from collision import CollisionDetector
from utils import distance, angle_between, point_at_distance, CENTER, SUN_RADIUS

class GameSimulator:
    """
    Simulates game state forward turn by turn with full combat resolution.
    Used for MCTS rollouts and lookahead planning.
    """

    @staticmethod
    def apply_action(state: GameState, action: Tuple[int, float, int], player: int) -> GameState:
        """
        Apply a single move (planet_id, angle, ships) to the state.
        Returns a new state with the fleet launched.
        """
        new_state = copy.deepcopy(state)
        planet_id, angle, ships = action
        planet = new_state.get_planet(planet_id)
        if planet and planet.owner == player and planet.ships >= ships:
            planet.ships -= ships
            # Spawn fleet just outside planet radius
            spawn_x = planet.x + (planet.radius + 1.0) * math.cos(angle)
            spawn_y = planet.y + (planet.radius + 1.0) * math.sin(angle)
            fleet_id = max([f.id for f in new_state.fleets], default=0) + 1
            fleet = Fleet(fleet_id, player, spawn_x, spawn_y, angle, planet_id, ships)
            fleet.speed = get_speed(ships)
            new_state.fleets.append(fleet)
        return new_state

    @staticmethod
    def advance_turn(state: GameState, player_moves: List[Tuple[int, float, int]],
                     opponent_moves: Dict[int, List[Tuple[int, float, int]]]) -> GameState:
        """
        Advance the state by one full turn according to Orbit Wars rules:
        1. Comet expiration (handled by state)
        2. Comet spawning (handled by state)
        3. Fleet launch (all players)
        4. Production
        5. Fleet movement & collision
        6. Planet rotation & comet movement
        7. Combat resolution
        """
        new_state = copy.deepcopy(state)
        new_state.turn += 1

        # 1 & 2: Comet handling is done in state's predictor; we assume positions update correctly.

        # 3. Fleet launches
        all_moves = [(pid, angle, ships, state.player) for pid, angle, ships in player_moves]
        for opp_player, moves in opponent_moves.items():
            for pid, angle, ships in moves:
                all_moves.append((pid, angle, ships, opp_player))

        for planet_id, angle, ships, owner in all_moves:
            planet = new_state.get_planet(planet_id)
            if planet and planet.owner == owner and planet.ships >= ships:
                planet.ships -= ships
                spawn_x = planet.x + (planet.radius + 1.0) * math.cos(angle)
                spawn_y = planet.y + (planet.radius + 1.0) * math.sin(angle)
                fleet_id = max([f.id for f in new_state.fleets], default=0) + 1
                fleet = Fleet(fleet_id, owner, spawn_x, spawn_y, angle, planet_id, ships)
                fleet.speed = get_speed(ships)
                new_state.fleets.append(fleet)

        # 4. Production
        for planet in new_state.planets:
            if planet.owner >= 0:
                planet.ships += planet.production

        # 5. Fleet movement & collision detection
        collisions: Dict[int, List[Tuple[Fleet, float]]] = {}  # planet_id -> list of (fleet, arrival_turn_offset)
        surviving_fleets = []
        for fleet in new_state.fleets:
            # Move fleet along its path
            # We'll check collision with all planets and sun
            hit_sun = CollisionDetector.will_hit_sun(fleet.pos, fleet.angle)
            if hit_sun:
                continue  # fleet destroyed

            # Check collision with each planet
            collided = False
            for planet in new_state.planets:
                if CollisionDetector.will_fleet_hit_planet(
                    fleet.pos, fleet.angle, fleet.speed, planet.id, new_state, max_time=1.0
                ):
                    # Queue for combat
                    collisions.setdefault(planet.id, []).append((fleet, 0.5))  # approximate arrival time
                    collided = True
                    break
            if not collided:
                # Move fleet full distance
                fleet.x += fleet.speed * math.cos(fleet.angle)
                fleet.y += fleet.speed * math.sin(fleet.angle)
                # Check bounds
                if 0 <= fleet.x <= 100 and 0 <= fleet.y <= 100:
                    surviving_fleets.append(fleet)
                # else fleet out of bounds, destroyed

        new_state.fleets = surviving_fleets

        # 6. Planet rotation & comet movement
        # Update planet positions for the new turn
        for planet in new_state.planets:
            new_pos = new_state.get_planet_position(planet.id, new_state.turn)
            if new_pos:
                planet.x, planet.y = new_pos

        # Also sweep any fleet caught by moving planet (handle in collision above? We already did.)

        # 7. Combat resolution
        for planet_id, fleet_list in collisions.items():
            planet = new_state.get_planet(planet_id)
            if not planet:
                continue
            # Group fleets by owner
            attackers: Dict[int, int] = {}
            for fleet, _ in fleet_list:
                attackers[fleet.owner] = attackers.get(fleet.owner, 0) + fleet.ships
            # Resolve combat
            new_owner, new_garrison = GameSimulator._resolve_combat(attackers, planet.owner, planet.ships)
            planet.owner = new_owner
            planet.ships = new_garrison

        return new_state

    @staticmethod
    def _resolve_combat(attackers: Dict[int, int], defender_owner: int, defender_ships: int) -> Tuple[int, int]:
        """
        Resolve combat according to Orbit Wars rules.
        Returns (new_owner, new_garrison).
        """
        if not attackers:
            return defender_owner, defender_ships

        # Sort attackers by ships descending
        sorted_attackers = sorted(attackers.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_attackers) == 1:
            # Only one attacker
            att_owner, att_ships = sorted_attackers[0]
            if att_owner == defender_owner:
                return defender_owner, defender_ships + att_ships
            else:
                if att_ships > defender_ships:
                    return att_owner, att_ships - defender_ships
                else:
                    return defender_owner, defender_ships - att_ships
        else:
            # Two largest fight
            first_owner, first_ships = sorted_attackers[0]
            second_owner, second_ships = sorted_attackers[1]
            if first_ships == second_ships:
                # Both destroyed
                remaining_attackers = {k: v for k, v in sorted_attackers[2:]}
                # No survivors from top two, so remaining fight defender
                if not remaining_attackers:
                    return defender_owner, defender_ships
                # Recursively resolve with remaining attackers
                return GameSimulator._resolve_combat(remaining_attackers, defender_owner, defender_ships)
            else:
                survivor_ships = first_ships - second_ships
                survivor_owner = first_owner
                # Remove the two largest, add survivor to attackers list
                new_attackers = {k: v for k, v in sorted_attackers[2:]}
                new_attackers[survivor_owner] = new_attackers.get(survivor_owner, 0) + survivor_ships
                return GameSimulator._resolve_combat(new_attackers, defender_owner, defender_ships)

    @staticmethod
    def simulate_n_turns(state: GameState, n: int, player_policy, opponent_policy) -> GameState:
        """
        Simulate forward n turns using provided policies.
        Policies are functions: policy(state) -> List[Tuple[planet_id, angle, ships]]
        """
        current = state.clone()
        for _ in range(n):
            my_moves = player_policy(current)
            opp_moves = {}
            for opp_player in current._get_opponent_players():
                opp_moves[opp_player] = opponent_policy(current, opp_player)
            current = GameSimulator.advance_turn(current, my_moves, opp_moves)
        return current