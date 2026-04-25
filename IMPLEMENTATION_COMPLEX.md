# Orbit Wars - Advanced Agent Implementation Plan (Complex Architecture)

## Table of Contents
1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Core Components Deep Dive](#3-core-components-deep-dive)
   - 3.1 State Representation & Parsing
   - 3.2 Prediction Engine (Future Positions)
   - 3.3 Continuous Collision Detection
   - 3.4 Intercept Solver (Shooting Method with Newton Iteration)
   - 3.5 Fleet Size Optimizer
   - 3.6 State Evaluation (Neural Value Network)
   - 3.7 Monte Carlo Tree Search with Progressive Widening
   - 3.8 Hierarchical Options Framework
   - 3.9 Opponent Modeling with Change-Point Detection
   - 3.10 Defensive Planner
4. [Data Structures & Caching](#4-data-structures--caching)
5. [Performance Optimizations](#5-performance-optimizations)
6. [Offline Training Pipeline](#6-offline-training-pipeline)
7. [Implementation Roadmap](#7-implementation-roadmap)
8. [File Structure & Code Organization](#8-file-structure--code-organization)
9. [Testing & Validation](#9-testing--validation)
10. [Submission Preparation](#10-submission-preparation)

---

## 1. Overview

This document provides a complete blueprint for building a **state-of-the-art Orbit Wars agent** using advanced AI techniques. The architecture is designed for maximum theoretical performance, employing:

- **Monte Carlo Tree Search (MCTS)** with progressive widening for long-horizon planning.
- **Neural network value function** trained via self-play reinforcement learning.
- **Gradient-based intercept solving** for exact fleet trajectories.
- **Hierarchical options** for strategic abstraction.
- **Bayesian opponent modeling** with change-point detection.

**Target Environment:** Research / offline simulation with relaxed time constraints. For Kaggle submission, aggressive optimizations or a longer timeout would be required.

---

## 2. System Architecture
┌─────────────────────────────────────────────────────────────────┐
│ Agent.act(obs) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ State Parser & Caching │
│ - Convert raw lists to Planet/Fleet objects │
│ - Update global caches (planet future positions, comet paths) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Opponent Model Update │
│ - Compute opponent features (aggression, expansion) │
│ - Update Bayesian belief over types │
│ - Check for change-point (reset if needed) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Hierarchical Meta-Controller │
│ - Select active option based on game phase & opponent belief │
│ - Options: Expand, CometRush, Defend, Harass, AllIn │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ MCTS Planner (Anytime) │
│ - Build search tree with progressive widening │
│ - Virtual loss for parallel rollouts │
│ - Leaf evaluation via neural value network │
│ - Return best action found within time budget │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Defensive Overrides & Post-Processing │
│ - JIT garrison adjustments │
│ - Pre-emptive evacuation if planet doomed │
└─────────────────────────────────────────────────────────────────┘
│
▼
Return list of moves


---

## 3. Core Components Deep Dive

### 3.1 State Representation & Parsing

**Objective:** Convert the raw observation dictionary into structured, easy-to-use objects with precomputed derived values.

```python
class Planet:
    __slots__ = ('id', 'owner', 'x', 'y', 'radius', 'ships', 'production',
                 'is_comet', 'is_orbiting', 'orbital_radius', 'initial_angle')
    # ... constructor

class Fleet:
    __slots__ = ('id', 'owner', 'x', 'y', 'angle', 'from_planet_id', 'ships',
                 'speed')
    # speed computed via precomputed table lookup

class GameState:
    def __init__(self, obs):
        self.turn = obs.get('step', 0)
        self.player = obs['player']
        self.planets = [Planet(*p) for p in obs['planets']]
        self.fleets = [Fleet(*f) for f in obs['fleets']]
        self.angular_velocity = obs.get('angular_velocity', 0.0)
        self.comet_data = obs.get('comets', [])
        self.comet_planet_ids = set(obs.get('comet_planet_ids', []))
        # Mark comets in planets
        for p in self.planets:
            if p.id in self.comet_planet_ids:
                p.is_comet = True
        # Compute orbital parameters for rotating planets
        self._compute_orbital_params()
```

### Caching Strategy

* Future planet positions computed lazily and stored in a dictionary keyed by `(planet_id, turn)`
* Comet spline parameterization cached per comet group

---

## 3.2 Prediction Engine (Future Positions)
### 3.2.1 Rotating Planets

Given initial position `(x0, y0)` from `initial_planets`, center `(50,50)`, and angular velocity `ω`:

```python
def get_planet_position(planet_id, turn):
    # Retrieve initial data from cache
    cx, cy = 50.0, 50.0
    r = orbital_radius
    θ0 = initial_angle
    θ = (θ0 + ω * turn) % (2 * math.pi)
    x = cx + r * math.cos(θ)
    y = cy + r * math.sin(θ)
    return (x, y)
```

---

### 3.2.2 Comets

Comet paths are given as list of `[x, y]` points. We fit a centripetal Catmull-Rom spline for smooth interpolation and then parameterize by arc length to get position at any time `t` given constant speed `cometSpeed`.

#### Algorithm

1. For a comet group, collect its paths (list of points)
2. Fit a cubic spline that passes through all points with continuous first derivative
3. Compute cumulative arc length along the spline
4. At query time `t`, distance traveled = `cometSpeed * t`
5. Find the spline segment containing that distance and interpolate position

```python
class CometPath:
    def __init__(self, waypoints, speed):
        self.spline = CatmullRomSpline(waypoints)
        self.arc_lengths = self.spline.compute_arc_length_table()
        self.total_length = self.arc_lengths[-1]
        self.speed = speed

    def get_position(self, t):
        d = (self.speed * t) % self.total_length
        # Binary search on arc_lengths to find segment
        # Interpolate position
        return (x, y)
```

---

## 3.3 Continuous Collision Detection

### 3.3.1 Sun & Static Planets (Ray-Circle Pre-filter)

Given fleet start `S`, angle `θ`, speed `v`, and circle center `C` with radius `R`:

```python
def ray_circle_intersection(S, θ, C, R):
    dx = C[0] - S[0]
    dy = C[1] - S[1]

    ux = math.cos(θ)
    uy = math.sin(θ)

    proj = dx * ux + dy * uy
    if proj < 0:
        return False

    closest_x = S[0] + proj * ux
    closest_y = S[1] + proj * uy

    dist_sq = (closest_x - C[0])**2 + (closest_y - C[1])**2
    return dist_sq <= R**2
```

---

### 3.3.2 Moving Planets/Comets (Conservative Advancement)

```python
def find_collision_time(fleet_start, angle, speed, target_predictor, target_radius, max_time=500):
    t = 0.0
    fleet_pos = fleet_start

    while t < max_time:
        target_pos = target_predictor.get_position(t)
        d = distance(fleet_pos, target_pos)

        if d <= target_radius:
            return t

        v_target_max = target_predictor.max_speed
        v_rel_max = speed + v_target_max

        if v_rel_max == 0:
            break

        dt = max(0.001, (d - target_radius) / v_rel_max)
        t += dt

        fleet_pos = (
            fleet_pos[0] + speed * dt * cos(angle),
            fleet_pos[1] + speed * dt * sin(angle)
        )

    return None
```

---

## 3.4 Intercept Solver (Shooting Method with Newton Iteration)

We solve for angle `θ` such that a fleet intercepts a moving target.

### Formulation

```
F(θ, t) = position_fleet(t) - position_target(t)
```

We want:

```
||F(θ,t)|| = 0
```

### Algorithm

1. Initialize `(θ0, t0)` via seeding
2. Compute miss distance `d = ||F(θ,t)||`
3. Iterate until convergence:

```
dθ = 1e-4
dt = 0.1

∂F/∂θ ≈ (F(θ+dθ,t) - F(θ,t)) / dθ
∂F/∂t ≈ (F(θ,t+dt) - F(θ,t)) / dt
```

4. Solve:

```
J * Δ = -F
```

5. Update:

```
θ -= Δθ
t -= Δt
```

---

### Multi-Start Seeding

* Sample target future positions
* Compute direct angles
* Run Newton from multiple seeds
* Choose best result

---

## 3.5 Fleet Size Optimizer

Fleet speed:

```
speed(S) = 1.0 + 5.0 * (log(S)/log(1000))^1.5
```

Precompute:

```
speed_table[1..1000]
```

```python
def min_ships_to_capture(source, target, state):
    lo, hi = 1, min(source.ships, 1000)
    best = None

    while lo <= hi:
        mid = (lo + hi) // 2
        speed = speed_table[mid]
        angle = solve_intercept(source, target, speed)

        if angle is None:
            lo = mid + 1
            continue

        arrival_turn = current_turn + travel_time
        target_garrison = predict_garrison(target, arrival_turn)

        if mid > target_garrison:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1

    return best
```

---

## 3.6 State Evaluation (Neural Value Network)

### Feature Vector (53 dimensions)

| Group            | Features           | Dims   |
| ---------------- | ------------------ | ------ |
| Global Ships     | totals, ratios     | 4      |
| Planet Control   | counts, production | 3      |
| Influence Map    | grid influence     | 1      |
| Threat Metrics   | incoming threats   | 2      |
| Orbital Phase    | angular relations  | 5      |
| Comet Status     | ownership, ships   | 12     |
| Symmetry Moments | spatial stats      | 4      |
| Game Phase       | turn, advantage    | 2      |
| Opponent Belief  | probabilities      | 4      |
| Production Lead  | diff               | 1      |
| **Total**        |                    | **53** |

### Architecture

* Input: 53
* Hidden: 32 (ReLU)
* Hidden: 16 (ReLU)
* Output: 1 (tanh)

---

## 3.7 Monte Carlo Tree Search with Progressive Widening

### Node Structure

```python
class MCTSNode:
    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        self.visits = 0
        self.total_value = 0.0
        self.untried_actions = generate_legal_actions(state)
        self.virtual_loss = 0
```

### Key Components

* Progressive widening
* UCT with virtual loss
* Rollouts with heuristic policy
* Neural network evaluation

---

## 3.8 Hierarchical Options Framework

### Option Structure

```python
class Option:
    def __init__(self, name, initiation_condition, policy, termination_condition):
        self.name = name
        self.initiation = initiation_condition
        self.policy = policy
        self.termination = termination_condition
```

### Options

* ExpandNeutrals
* PrepareCometRush
* DefendCore
* HarassEnemy
* AllInAttack

---

## 3.9 Opponent Modeling with Change-Point Detection

### Bayesian Update

* Types: Aggressive, Economic, Balanced, CometRusher
* Update via likelihood and prior

### Change Detection

* Surprise metric
* Reset belief if threshold exceeded

---

## 3.10 Defensive Planner

```python
def compute_required_garrison(planet, state):
    timeline = {}

    for fleet in state.fleets:
        if fleet.owner != state.player:
            arrival_turn = estimate_arrival(fleet, planet)
            timeline[arrival_turn] = timeline.get(arrival_turn, 0) + fleet.ships

    max_threat = 0
    current_garrison = planet.ships
    production = planet.production

    for turn in sorted(timeline.keys()):
        current_garrison += production * (turn - current_turn)
        threat = timeline[turn]

        if threat > current_garrison:
            max_threat = max(max_threat, threat - current_garrison)

        current_garrison = max(0, current_garrison - threat)

    return max_threat
```

---

## 4. Data Structures & Caching

* `planet_pos_cache`
* `comet_path_cache`
* `speed_table`
* `distance_cache`

---

## 5. Performance Optimizations

| Technique         | Implementation    |
| ----------------- | ----------------- |
| `__slots__`       | reduce memory     |
| Precompute speed  | O(1) lookup       |
| Lazy evaluation   | compute on demand |
| Early termination | collision checks  |
| Inline functions  | faster loops      |

---

## 6. Offline Training Pipeline

### 6.1 Self-Play

* 10,000+ games
* Store trajectories

### 6.2 Training

* TD(λ)
* learning rate: 0.001

### 6.3 CMA-ES

* Optimize ~30 parameters

### 6.4 Population Training

* Replace worst agents with mutated best

---

## 7. Implementation Roadmap

| Phase   | Duration | Deliverables  |
| ------- | -------- | ------------- |
| Phase 1 | 2 weeks  | Core engine   |
| Phase 2 | 3 weeks  | Search + eval |
| Phase 3 | 2 weeks  | Strategy      |
| Phase 4 | 2 weeks  | Tuning        |

---

## 8. File Structure

```
orbit_wars_advanced/
├── main.py
├── state.py
├── predictor.py
├── collision.py
├── intercept.py
├── speed_table.py
├── features.py
├── value_net.py
├── mcts.py
├── options.py
├── opponent_model.py
├── defense.py
├── simulator.py
├── utils.py
├── config.py
└── train/
```

---

## 9. Testing & Validation

* Unit tests
* Integration tests
* Performance benchmarks
* A/B testing

---

## 10. Submission Preparation

* Bundle as `.tar.gz`
* Entry: `main.py`
* Add timeout safeguards
* Validate locally before submission
