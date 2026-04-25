"""
value_net.py - Neural network value function for state evaluation.
Supports both NumPy (if available) and pure Python fallback.
"""

import math
import random
from typing import List, Optional

# Try to import numpy
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

class ValueNetwork:
    """
    A small feedforward neural network for evaluating game states.
    Architecture: input_dim -> hidden1 -> hidden2 -> 1 (tanh)
    """

    def __init__(self, input_dim: int = 53, hidden_dims: List[int] = [32, 16],
                 load_weights: Optional[str] = None):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.use_numpy = HAS_NUMPY

        if self.use_numpy:
            self._init_numpy()
        else:
            self._init_python()

        if load_weights:
            self.load(load_weights)

    def _init_numpy(self):
        """Initialize weights using NumPy."""
        dims = [self.input_dim] + self.hidden_dims + [1]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            # Xavier initialization
            limit = np.sqrt(6.0 / (dims[i] + dims[i+1]))
            W = np.random.uniform(-limit, limit, (dims[i], dims[i+1]))
            b = np.zeros((1, dims[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    def _init_python(self):
        """Initialize weights using pure Python lists."""
        dims = [self.input_dim] + self.hidden_dims + [1]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            limit = math.sqrt(6.0 / (dims[i] + dims[i+1]))
            W = [[random.uniform(-limit, limit) for _ in range(dims[i+1])] for _ in range(dims[i])]
            b = [0.0] * dims[i+1]
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, features: List[float]) -> float:
        """Forward pass returning a scalar value in [-1, 1]."""
        if self.use_numpy:
            x = np.array(features).reshape(1, -1)
            for W, b in zip(self.weights, self.biases):
                x = np.dot(x, W) + b
                if W is not self.weights[-1]:  # ReLU for hidden layers
                    x = np.maximum(0, x)
            return float(np.tanh(x[0, 0]))
        else:
            # Pure Python forward pass
            x = features
            for layer_idx, (W, b) in enumerate(zip(self.weights, self.biases)):
                # Compute output = activation( x * W + b )
                output = [0.0] * len(b)
                for j in range(len(b)):
                    total = b[j]
                    for i in range(len(x)):
                        total += x[i] * W[i][j]
                    # Activation
                    if layer_idx < len(self.weights) - 1:
                        output[j] = max(0.0, total)  # ReLU
                    else:
                        output[j] = total  # linear before tanh
                x = output
            return math.tanh(x[0])

    def get_weights_vector(self) -> List[float]:
        """Flatten all weights and biases into a single vector (for training)."""
        vec = []
        if self.use_numpy:
            for W in self.weights:
                vec.extend(W.flatten().tolist())
            for b in self.biases:
                vec.extend(b.flatten().tolist())
        else:
            for W in self.weights:
                for row in W:
                    vec.extend(row)
            for b in self.biases:
                vec.extend(b)
        return vec

    def set_weights_vector(self, vec: List[float]):
        """Set weights and biases from a flattened vector."""
        idx = 0
        if self.use_numpy:
            for i, W in enumerate(self.weights):
                size = W.size
                W_new = np.array(vec[idx:idx+size]).reshape(W.shape)
                self.weights[i] = W_new
                idx += size
            for i, b in enumerate(self.biases):
                size = b.size
                b_new = np.array(vec[idx:idx+size]).reshape(b.shape)
                self.biases[i] = b_new
                idx += size
        else:
            dims = [self.input_dim] + self.hidden_dims + [1]
            for l in range(len(dims)-1):
                W = []
                for i in range(dims[l]):
                    row = vec[idx:idx+dims[l+1]]
                    W.append(row)
                    idx += dims[l+1]
                self.weights[l] = W
            for l in range(len(dims)-1):
                b = vec[idx:idx+dims[l+1]]
                self.biases[l] = b
                idx += dims[l+1]

    def save(self, filepath: str):
        """Save weights to file."""
        import json
        data = {'weights': self.weights if not self.use_numpy else [W.tolist() for W in self.weights],
                'biases': self.biases if not self.use_numpy else [b.tolist() for b in self.biases]}
        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load(self, filepath: str):
        """Load weights from file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
        if self.use_numpy:
            self.weights = [np.array(W) for W in data['weights']]
            self.biases = [np.array(b) for b in data['biases']]
        else:
            self.weights = data['weights']
            self.biases = data['biases']