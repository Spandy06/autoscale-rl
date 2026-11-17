"""Learning agents (Module 6: tabular Q-Learning; Module 7: DQN).

Nothing here imports torch at package import time, so ``config.load_config`` stays light.
"""

from .q_learning import GREEDY_PREFERENCE, QLearningAgent, QLearningConfig, linear_epsilon

__all__ = ["GREEDY_PREFERENCE", "QLearningAgent", "QLearningConfig", "linear_epsilon"]
