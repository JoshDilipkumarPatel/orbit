"""
state.py - Data structures for Orbit Wars game state.
"""

import math
from typing import List, Optional, Tuple, Dict, Any

# Constants
CENTER = (50.0, 50.0)
SUN_RADIUS = 10.0
BOARD_SIZE = 100.0
ROTATION_RADIUS_LIMIT = 50.0  # Planets with orbital_radius + planet_radius < 50 rotate


class Planet:
    """Represents a planet (or comet) with all relevant attributes."""
    __slots__ = (
        'id', 'owner', 'x', 'y', 'radius', 'ships', 'production',
        'is_comet', 'is_orbiting', 'orbital_radius', 'initial_angle',
        'angular_velocity'
    )

    def __init__(self, pid: int, owner: int, x: float, y: float,
                 radius: float, ships: int, production: int,
                 is_comet: bool = False, is_orbiting: bool = False,
                 orbital_radius: float = 0.0, initial_angle: float = 0.0,
                 angular_velocity: float = 0.0):
        self.id = pid
        self.owner = owner
        self.x = x
        self.y = y
        self.radius = radius
        self.ships = ships
        self.production = production
        self.is_comet = is_comet
        self.is_orbiting = is_orbiting
        self.orbital_radius = orbital_radius
        self.initial_angle = initial_angle
        self.angular_velocity = angular_velocity

    @property
    def pos(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def __repr__(self):
        return (f"Planet(id={self.id}, owner={self.owner}, pos=({self.x:.2f},{self.y:.2f}), "
                f"ships={self.ships}, prod={self.production})")


class Fleet:
    """Represents a fleet in transit."""
    __slots__ = (
        'id', 'owner', 'x', 'y', 'angle', 'from_planet_id', 'ships',
        'speed'
    )

    def __init__(self, fid: int, owner: int, x: float, y: float,
                 angle: float, from_planet_id: int, ships: int):
        self.id = fid
        self.owner = owner
        self.x = x
        self.y = y
        self.angle = angle
        self.from_planet_id = from_planet_id
        self.ships = ships
        self.speed = 0.0  # Will be set using speed table

    @property
    def pos(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def __repr__(self):
        return (f"Fleet(id={self.id}, owner={self.owner}, pos=({self.x:.2f},{self.y:.2f}), "
                f"ships={self.ships}, angle={self.angle:.3f})")


class GameState:
    """
    Encapsulates the entire game state for a turn.
    Provides methods to query and cache computed values.
    """
    __slots__ = (
        'turn', 'player', 'planets', 'fleets', 'angular_velocity',
        'initial_planets', 'comet_data', 'comet_planet_ids',
        '_planet_by_id', '_comet_paths', '_planet_pos_cache',
        '_orbital_params_initialized'
    )

    def __init__(self, obs: Dict[str, Any]):
        self.turn = obs.get('step', 0)
        self.player = obs.get('player', 0)
        self.angular_velocity = obs.get('angular_velocity', 0.0)

        # Parse planets
        raw_planets = obs.get('planets', [])
        self.planets: List[Planet] = []
        self._planet_by_id: Dict[int, Planet] = {}
        self.comet_planet_ids = set(obs.get('comet_planet_ids', []))

        for p_data in raw_planets:
            pid, owner, x, y, radius, ships, prod = p_data
            is_comet = pid in self.comet_planet_ids
            planet = Planet(
                pid=pid, owner=owner, x=x, y=y, radius=radius,
                ships=ships, production=prod, is_comet=is_comet
            )
            self.planets.append(planet)
            self._planet_by_id[pid] = planet

        # Parse fleets
        raw_fleets = obs.get('fleets', [])
        self.fleets: List[Fleet] = []
        for f_data in raw_fleets:
            fid, owner, x, y, angle, from_pid, ships = f_data
            fleet = Fleet(fid, owner, x, y, angle, from_pid, ships)
            # Speed will be set later using speed table
            self.fleets.append(fleet)

        # Store initial planets for orbital calculations
        self.initial_planets = obs.get('initial_planets', [])
        self.comet_data = obs.get('comets', [])

        # Caches
        self._comet_paths: Dict[int, 'CometPath'] = {}
        self._planet_pos_cache: Dict[Tuple[int, int], Tuple[float, float]] = {}
        self._orbital_params_initialized = False

        # Initialize orbital parameters and comet paths on first turn
        if self.turn == 0:
            self._init_orbital_params()
            self._init_comet_paths()

    def _init_orbital_params(self):
        """Compute orbital radius and initial angle for rotating planets."""
        if self._orbital_params_initialized:
            return
        # Map initial planet positions by ID
        init_map = {p[0]: (p[2], p[3]) for p in self.initial_planets}
        for planet in self.planets:
            if planet.is_comet:
                continue
            init_x, init_y = init_map.get(planet.id, (planet.x, planet.y))
            dx = init_x - CENTER[0]
            dy = init_y - CENTER[1]
            orbital_radius = math.hypot(dx, dy)
            # Check if planet rotates (orbital_radius + planet.radius < 50)
            if orbital_radius + planet.radius < ROTATION_RADIUS_LIMIT:
                planet.is_orbiting = True
                planet.orbital_radius = orbital_radius
                planet.initial_angle = math.atan2(dy, dx)
                planet.angular_velocity = self.angular_velocity
            else:
                planet.is_orbiting = False
        self._orbital_params_initialized = True

    def _init_comet_paths(self):
        """Build CometPath objects for each comet group."""
        # We'll implement CometPath in predictor.py and import it here
        from predictor import CometPath
        for group in self.comet_data:
            planet_ids = group.get('planet_ids', [])
            paths = group.get('paths', [])
            path_index = group.get('path_index', 0)
            # Determine spawn turn (comets spawn at 50, 150, ...)
            # We can infer from turn or store. For now, assume current turn is spawn turn.
            spawn_turn = self.turn
            for pid in planet_ids:
                if pid in self._planet_by_id:
                    self._comet_paths[pid] = CometPath(
                        waypoints=paths,
                        start_index=path_index,
                        speed=4.0,  # default comet speed, could be from config
                        spawn_turn=spawn_turn
                    )

    def get_planet(self, planet_id: int) -> Optional[Planet]:
        return self._planet_by_id.get(planet_id)

    def get_planet_position(self, planet_id: int, turn: int) -> Optional[Tuple[float, float]]:
        """Return predicted position of planet at given turn."""
        cache_key = (planet_id, turn)
        if cache_key in self._planet_pos_cache:
            return self._planet_pos_cache[cache_key]

        planet = self._planet_by_id.get(planet_id)
        if not planet:
            return None

        if planet.is_comet:
            path = self._comet_paths.get(planet_id)
            if path:
                pos = path.get_position(turn - path.spawn_turn)
                self._planet_pos_cache[cache_key] = pos
                return pos
            else:
                # Fallback to current position
                return (planet.x, planet.y)
        elif planet.is_orbiting:
            # Compute position using orbital parameters
            dt = turn - self.turn  # relative to current turn? No, we want absolute turn.
            # Use initial angle and angular velocity
            angle = (planet.initial_angle + planet.angular_velocity * turn) % (2 * math.pi)
            x = CENTER[0] + planet.orbital_radius * math.cos(angle)
            y = CENTER[1] + planet.orbital_radius * math.sin(angle)
            pos = (x, y)
            self._planet_pos_cache[cache_key] = pos
            return pos
        else:
            # Static planet
            return (planet.x, planet.y)

    def get_comet_path(self, comet_id: int):
        return self._comet_paths.get(comet_id)

    def clone(self) -> 'GameState':
        """Create a deep copy for simulations (used in lookahead/MCTS)."""
        import copy
        # For performance, we might implement a custom fast clone later.
        return copy.deepcopy(self)

    def __repr__(self):
        return f"GameState(turn={self.turn}, player={self.player}, planets={len(self.planets)}, fleets={len(self.fleets)})"