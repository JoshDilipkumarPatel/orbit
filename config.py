"""
config.py - Tunable hyperparameters for the agent.
"""

class Config:
    # Search
    MCTS_TIME_LIMIT = 0.9  # seconds
    MCTS_C_PUCT = 1.4
    MCTS_VIRTUAL_LOSS = 3.0
    MCTS_PROGRESSIVE_WIDENING_K = 5.0
    MCTS_PROGRESSIVE_WIDENING_ALPHA = 0.5

    # Lookahead
    LOOKAHEAD_DEPTH = 3

    # Opponent modeling
    OPPONENT_TYPES = ['Aggressive', 'Economic', 'Balanced', 'CometRusher']

    # Defense
    FEINT_THRESHOLD_RATIO = 0.1
    EVACUATION_COST_MULTIPLIER = 2.0

    # Comet
    COMET_SPEED = 4.0

    # Value network (placeholder)
    VALUE_NET_HIDDEN = [32, 16]