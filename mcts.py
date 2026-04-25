"""
mcts.py - Anytime Monte Carlo Tree Search with progressive widening.
"""

import math
import time
import random
from typing import List, Tuple, Optional, Dict, Any
from state import GameState
from features import FeatureExtractor
from value_net import ValueNetwork
from simulator import GameSimulator
from config import Config

class MCTSNode:
    __slots__ = ('state', 'parent', 'action', 'children', 'visits',
                 'total_value', 'virtual_loss', 'untried_actions')

    def __init__(self, state: GameState, parent: Optional['MCTSNode'] = None,
                 action: Optional[Tuple] = None):
        self.state = state
        self.parent = parent
        self.action = action  # (planet_id, angle, ships) that led to this state
        self.children: List[MCTSNode] = []
        self.visits = 0
        self.total_value = 0.0
        self.virtual_loss = 0
        self.untried_actions: List[Tuple] = []  # legal moves from this state

    def q_value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.total_value / self.visits

    def ucb_score(self, parent_visits: int, c_puct: float) -> float:
        """Upper Confidence Bound for Trees."""
        if self.visits == 0:
            return float('inf')
        exploration = c_puct * math.sqrt(math.log(parent_visits) / self.visits)
        return self.q_value() + exploration - self.virtual_loss


class MCTS:
    """Anytime MCTS with progressive widening."""

    def __init__(self, value_net: ValueNetwork, simulator: GameSimulator,
                 feature_extractor: FeatureExtractor, config: Config):
        self.value_net = value_net
        self.simulator = simulator
        self.feature_extractor = feature_extractor
        self.config = config
        self.root: Optional[MCTSNode] = None

    def search(self, initial_state: GameState, time_limit: float) -> Tuple[int, float, int]:
        """
        Perform MCTS from initial_state for at most time_limit seconds.
        Returns best action: (planet_id, angle, ships).
        """
        self.root = MCTSNode(initial_state)
        self._populate_untried_actions(self.root)

        start_time = time.perf_counter()
        iteration = 0
        while time.perf_counter() - start_time < time_limit:
            node = self._select(self.root)
            if node.visits > 0 or node is self.root:
                node = self._expand(node)
            value = self._simulate(node.state)
            self._backpropagate(node, value)
            iteration += 1

            # Progressive widening: add more actions to root if visited enough
            if self.root.visits > self.config.MCTS_PROGRESSIVE_WIDENING_K * len(self.root.children) ** self.config.MCTS_PROGRESSIVE_WIDENING_ALPHA:
                self._widen_actions(self.root)

        # Choose best child of root (most visits)
        best_child = max(self.root.children, key=lambda c: c.visits, default=None)
        if best_child is None:
            # Fallback: return a default move
            return (0, 0.0, 0)
        return best_child.action

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Select a leaf node using UCB."""
        while node.children:
            # Apply virtual loss before selection
            node.virtual_loss += self.config.MCTS_VIRTUAL_LOSS
            best_child = max(node.children, key=lambda c: c.ucb_score(node.visits, self.config.MCTS_C_PUCT))
            node = best_child
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Add one new child from untried actions."""
        if not node.untried_actions:
            return node
        action = node.untried_actions.pop()
        # Apply action to state to get new state (fast simulation)
        new_state = self.simulator.apply_action(node.state, action, node.state.player)
        child = MCTSNode(new_state, parent=node, action=action)
        self._populate_untried_actions(child)
        node.children.append(child)
        return child

    def _simulate(self, state: GameState) -> float:
        """
        Rollout policy: use fast heuristic to simulate until terminal or max depth,
        then evaluate with value network.
        """
        depth = 0
        current = state.clone()
        max_depth = 20  # rollout depth limit
        while depth < max_depth and not self._is_terminal(current):
            # Heuristic move selection (greedy for now)
            moves = self._get_heuristic_moves(current)
            if not moves:
                break
            # Apply a random move? Or best according to simple eval?
            # For rollout, random among top moves is common.
            move = random.choice(moves)
            current = self.simulator.apply_action(current, move, current.player)
            # Opponent move (simplified)
            opp_moves = self._get_heuristic_moves(current, opponent=True)
            if opp_moves:
                opp_move = random.choice(opp_moves)
                current = self.simulator.apply_action(current, opp_move, current.player)
            depth += 1
        # Evaluate final state
        features = self.feature_extractor.extract(current)
        value = self.value_net.forward(features)
        return value

    def _backpropagate(self, node: MCTSNode, value: float):
        """Backpropagate value and remove virtual loss."""
        while node is not None:
            node.visits += 1
            node.total_value += value
            node.virtual_loss = max(0, node.virtual_loss - self.config.MCTS_VIRTUAL_LOSS)
            node = node.parent

    def _populate_untried_actions(self, node: MCTSNode):
        """Generate initial set of legal actions (coarse discretization)."""
        # For now, stub: generate some candidate moves
        # In full implementation, use strategy module to generate promising moves.
        from strategy import StrategySelector
        selector = StrategySelector()
        candidates = selector.generate_candidates(node.state, max_per_planet=2)
        node.untried_actions = candidates

    def _widen_actions(self, node: MCTSNode):
        """Add new actions to node's untried list (progressive widening)."""
        # Generate more refined actions around promising ones
        # For simplicity, just add a few more random candidates.
        # In full version, sample from continuous space around best actions.
        pass

    def _is_terminal(self, state: GameState) -> bool:
        """Check if game is over (win/loss/draw)."""
        my_ships = sum(p.ships for p in state.planets if p.owner == state.player)
        my_ships += sum(f.ships for f in state.fleets if f.owner == state.player)
        if my_ships == 0:
            return True
        # Count other players
        other_players = set(p.owner for p in state.planets if p.owner not in (-1, state.player))
        other_players.update(f.owner for f in state.fleets if f.owner not in (-1, state.player))
        if not other_players:
            return True
        if state.turn >= 500:
            return True
        return False

    def _get_heuristic_moves(self, state: GameState, opponent: bool = False) -> List[Tuple[int, float, int]]:
        """Generate heuristic moves for rollouts."""
        # Simple: each planet sends ships to nearest neutral or enemy.
        player = state.player if not opponent else next(iter(set(p.owner for p in state.planets if p.owner not in (-1, state.player))), -1)
        if player == -1:
            return []
        moves = []
        my_planets = [p for p in state.planets if p.owner == player]
        targets = [p for p in state.planets if p.owner != player]
        for mine in my_planets:
            if mine.ships < 5:
                continue
            if targets:
                nearest = min(targets, key=lambda t: math.hypot(mine.x - t.x, mine.y - t.y))
                ships = min(mine.ships, nearest.ships + 5)
                angle = math.atan2(nearest.y - mine.y, nearest.x - mine.x)
                moves.append((mine.id, angle, ships))
        return moves