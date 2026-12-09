"""Learning agents (Module 6: tabular Q-Learning; Module 7: DQN).
"""

from .dqn_config import DQNConfig
from .q_learning import GREEDY_PREFERENCE, QLearningAgent, QLearningConfig, linear_epsilon

_LAZY = {"DQNAgent", "QNetwork", "ReplayBuffer"}

__all__ = ["DQNAgent", "DQNConfig", "GREEDY_PREFERENCE", "QLearningAgent", "QLearningConfig", "QNetwork",
           "ReplayBuffer", "linear_epsilon"]


def __getattr__(name):
    if name in _LAZY:
        from . import dqn
        return getattr(dqn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
