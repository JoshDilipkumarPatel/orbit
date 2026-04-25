
---

## 📄 IMPLEMENTATION_SIMPLE.md (Full Detail)

```markdown
# Orbit Wars - Optimized Agent Implementation Plan (Simple/Pragmatic Architecture)

## Table of Contents
1. [Overview](#1-overview)
2. [Design Philosophy](#2-design-philosophy)
3. [System Architecture](#3-system-architecture)
4. [Core Components](#4-core-components)
   - 4.1 State Parsing & Caching
   - 4.2 Prediction Engine
   - 4.3 Collision Detection (Simplified CA)
   - 4.4 Intercept Solver (Multi-Start Binary Search)
   - 4.5 Fleet Size Optimizer
   - 4.6 State Evaluation (Linear Features)
   - 4.7 Action Selection (3-Turn Greedy Lookahead)
   - 4.8 Meta-Strategy State Machine
   - 4.9 Opponent Modeling (Lightweight Bayesian)
   - 4.10 Defensive Logic
5. [Performance Budget & Optimizations](#5-performance-budget--optimizations)
6. [Offline Hyperparameter Tuning (CMA-ES)](#6-offline-hyperparameter-tuning-cma-es)
7. [Implementation Roadmap](#7-implementation-roadmap)
8. [File Structure](#8-file-structure)
9. [Testing & Validation](#9-testing--validation)
10. [Submission Checklist](#10-submission-checklist)

---

## 1. Overview

This document describes a **lean, high-performance agent** specifically engineered for the **1-second-per-turn** Kaggle competition environment. It prioritizes:

- **Speed:** Sub-50ms average turn time, leaving >95% safety margin.
- **Robustness:** Fallbacks at every level; guaranteed to never timeout or crash.
- **Tunability:** 25-30 continuous parameters optimized offline via CMA-ES.

The agent achieves competitive performance through exact collision prediction, efficient lookahead, and a well-tuned linear evaluation function.

---

## 2. Design Philosophy

| Principle | Implementation |
|-----------|----------------|
| **Deterministic over Stochastic** | Greedy lookahead instead of MCTS |
| **Analytical over Iterative** | Closed-form solutions where possible |
| **Cache Aggressively** | Precompute and memoize expensive computations |
| **Prune Early** | Discard hopeless actions with cheap filters |
| **Always Have a Fallback** | Ensure a valid move is always returned |

---

## 3. System Architecture
┌─────────────────────────────────────────────────────────────────┐
│ Agent.act(obs) │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Parse & Cache (Turn 0 heavy init) │
│ - Build Planet/Fleet objects │
│ - Precompute speed table │
│ - Fit comet splines │
│ - Identify static vs orbiting planets │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Opponent Model Update (1 ms) │
│ - Compute aggression score │
│ - Update Bayesian belief over 4 types │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Meta-Strategy Selection (Rule-Based) │
│ - Determine game phase (opening/mid/end) │
│ - Choose strategy: Expand, CometRush, Defend, Harass │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Candidate Move Generation (max 10 moves) │
│ - For each owned planet, pick top 1-3 targets per strategy │
│ - Compute minimal ships needed via binary search │
│ - Compute intercept angle via multi-start binary search │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ 3-Turn Greedy Lookahead Simulation │
│ - For each candidate, simulate next 3 turns │
│ - Opponent plays greedily (heuristic) │
│ - Evaluate resulting state with linear value function │
│ - Select move with highest 3-turn value │
└─────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────┐
│ Defensive Overrides (Post-Processing) │
│ - Adjust garrison on threatened planets │
│ - Evacuate doomed planets if beneficial │
└─────────────────────────────────────────────────────────────────┘
│
▼
Return list of moves


---

## 4. Core Components

### 4.1 State Parsing & Caching

Same as complex version, but with extra emphasis on caching for speed.

```python
class Planet:
    __slots__ = ('id', 'owner', 'x', 'y', 'radius', 'ships', 'production',
                 'is_comet', 'is_orbiting', 'orbital_radius', 'initial_angle')
    # ...

class GameState:
    def __init__(self, obs):
        # ... parse
        self._cache = {}  # general purpose cache
```
## 4.2 Prediction Engine

**Planets:** Analytical formula, O(1). Cache results in `planet_pos_cache` dictionary.

**Comets:** Precompute `CometPath` objects once per group. Store in `comet_paths` dictionary.

```python
def get_comet_position(comet_id, turn):
    path = comet_path_cache[comet_id]
    t = turn - spawn_turn  # relative time
    if t < 0: return None
    return path.get_position(t)
```

## 3.2 Prediction Engine (Future Positions)

### Caching Strategy

* Future planet positions computed lazily and stored in a dictionary keyed by `(planet_id, turn)`
* Comet spline parameterization cached per comet group

---

### 3.2.1 Rotating Planets

```python
def get_planet_position(planet_id, turn):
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

**Algorithm**

1. Collect waypoints
2. Fit Catmull-Rom spline
3. Compute arc length table
4. Use `distance = speed * t`
5. Interpolate position

```python
class CometPath:
    def __init__(self, waypoints, speed):
        self.spline = CatmullRomSpline(waypoints)
        self.arc_lengths = self.spline.compute_arc_length_table()
        self.total_length = self.arc_lengths[-1]
        self.speed = speed

    def get_position(self, t):
        d = (self.speed * t) % self.total_length
        return (x, y)
```

---

## 3.3 Continuous Collision Detection

### Ray-Circle

```python
def ray_circle_intersection(S, θ, C, R):
    dx = C[0] - S[0]
    dy = C[1] - S[1]
    ux, uy = math.cos(θ), math.sin(θ)
    proj = dx * ux + dy * uy
    if proj < 0:
        return False
    closest_x = S[0] + proj * ux
    closest_y = S[1] + proj * uy
    dist_sq = (closest_x - C[0])**2 + (closest_y - C[1])**2
    return dist_sq <= R**2
```

### Conservative Advancement

```python
def find_collision_time(fleet_start, angle, speed, target_predictor, target_radius, max_time=500):
    t = 0.0
    fleet_pos = fleet_start
    while t < max_time:
        target_pos = target_predictor.get_position(t)
        d = distance(fleet_pos, target_pos)
        if d <= target_radius:
            return t
        v_rel_max = speed + target_predictor.max_speed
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

## 3.4 Intercept Solver (Newton Method)

We solve:

```
F(θ, t) = position_fleet(t) - position_target(t)
||F(θ,t)|| = 0
```

**Steps**

* Seed guesses
* Finite difference Jacobian
* Solve linear system
* Iterate until convergence

---

## 3.5 Fleet Size Optimizer

```
speed(S) = 1.0 + 5.0 * (log(S)/log(1000))^1.5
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
        garrison = predict_garrison(target, arrival_turn)
        if mid > garrison:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return best
```

---

## 3.6 State Evaluation (Neural Net)

* Input: 53 features
* Layers: 32 → 16 → 1
* Output: tanh

---

## 3.7 MCTS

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

---

## 3.8 Options Framework

```python
class Option:
    def __init__(self, name, initiation_condition, policy, termination_condition):
        self.name = name
        self.initiation = initiation_condition
        self.policy = policy
        self.termination = termination_condition
```

---

## 3.9 Opponent Modeling

* Bayesian update
* Types: Aggressive, Economic, Balanced, CometRusher

---

## 3.10 Defensive Planner

```python
def compute_required_garrison(planet, state):
    timeline = {}
    for fleet in state.fleets:
        if fleet.owner != state.player:
            arrival_turn = estimate_arrival(fleet, planet)
            timeline[arrival_turn] = timeline.get(arrival_turn, 0) + fleet.ships
    return max_threat
```

---

## 4. Additional Systems (Simplified Engine)



### 4.3 Collision Detection (Simplified CA)

```python
def will_fleet_hit_planet(fleet_start, angle, speed, planet_id, max_time=100):
    t = 0.0
    pos = fleet_start
    for _ in range(20):
        target_pos = get_planet_position(planet_id, current_turn + t)
        d = math.hypot(pos[0]-target_pos[0], pos[1]-target_pos[1])
        if d <= planet_radius_cache[planet_id]:
            return True
        dt = (d - planet_radius_cache[planet_id]) / (speed + orbital_speed)
        if dt <= 1e-6:
            break
        t += dt
        pos = (pos[0] + speed * dt * cos(angle),
               pos[1] + speed * dt * sin(angle))
    return False
```

---

### 4.4 Intercept Solver (Binary Search)

```python
def find_intercept_angle(source, target, speed, current_turn):
    best_angle, best_miss = None, float('inf')
    for offset in range(0, 51, 2):
        target_pos = get_target_position(target, current_turn + offset)
        seed = math.atan2(target_pos[1]-source.y, target_pos[0]-source.x)
        lo, hi = seed - 0.5, seed + 0.5
        for _ in range(12):
            mid = (lo + hi)/2
            miss = compute_miss_distance(source, mid, speed, target, offset)
            if miss < best_miss:
                best_miss, best_angle = miss, mid
            if compute_miss_distance(source, lo, speed, target, offset) < \
               compute_miss_distance(source, hi, speed, target, offset):
                hi = mid
            else:
                lo = mid
        if best_miss <= target.radius + 1:
            return best_angle
    return math.atan2(target.y-source.y, target.x-source.x)
```

---

### 4.5 Fleet Size Optimizer (Simplified)

```python
def min_ships_to_capture(source, target, state):
    lo, hi = 1, min(source.ships, 1000)
    best = None
    while lo <= hi:
        mid = (lo + hi)//2
        speed = speed_table[mid]
        angle = find_intercept_angle(source, target, speed, state.turn)
        if angle is None:
            lo = mid + 1
            continue
        arrival = estimate_arrival_turn(source, angle, speed, target)
        garrison = predict_garrison(target, arrival, state)
        if mid > garrison:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return best
```

---

### 4.6 Linear Evaluation

* 25 features
* Weighted sum: `value = Σ w[i]*feature[i]`

---

### 4.7 3-Turn Lookahead

* Simulate moves for 3 turns
* Evaluate resulting state
* Pick best move

---

### 4.8 Meta Strategy

* Expand
* CometRush
* Defend
* Harass

---

### 4.9 Opponent Model

```python
class OpponentModel:
    def update(self, aggression_score, expansion_rate):
        ...
```

---

### 4.10 Defense

```python
def required_garrison(planet, state):
    ...
```

---

## 5. Performance & Optimization

* ~30ms per turn
* Precompute + caching
* Avoid allocations

---

## 6. Training (CMA-ES)

```python
import cma
es = cma.CMAEvolutionStrategy(initial_params, sigma=0.5)
```

---

## 7. Roadmap

* Phase 1–4: ~4 weeks

---

## 8. File Structure

```
orbit_wars_simple/
├── main.py
├── state.py
├── predictor.py
├── collision.py
├── intercept.py
├── speed_table.py
├── features.py
├── lookahead.py
├── defense.py
├── strategy.py
├── opponent.py
├── utils.py
└── config.py
```

---

## 9. Testing

* Unit tests
* Integration tests
* Benchmarks

---

## 10. Submission Checklist

* `agent(obs)` implemented
* Timeout protection
* Exception handling
* Pack as `.tar.gz`
