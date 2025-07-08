"""
QLearner: A Q-learning reinforcement learning agent with optional Dyna-Q simulation.

Author: Guy Kogan
Date: 2025-07-01

This module defines a tabular Q-learning agent that can be used for discrete state-action problems.
It supports epsilon-greedy exploration with decay, as well as optional model-based planning (Dyna-Q).
"""

import numpy as np


class QLearner(object):
    """
    Q-Learning-based reinforcement learning agent.

    This agent uses a tabular Q-table and can optionally apply Dyna-Q-style updates using
    simulated experience. Supports epsilon-greedy exploration that decays over time.
    """

    def __init__(self, num_states=100, num_actions=4, alpha=0.2, gamma=0.9,
                 rar=0.5, radr=0.99, dyna=0, verbose=False):
        """
        Initialize the QLearner.

        Parameters:
        - num_states: Total number of possible states
        - num_actions: Total number of possible actions
        - alpha: Learning rate (0 < alpha <= 1)
        - gamma: Discount factor (0 <= gamma <= 1)
        - rar: Initial random action rate (exploration rate, 0 <= rar <= 1)
        - radr: Decay rate for rar (e.g., 0.99 means slow decay)
        - dyna: Number of Dyna-Q hallucinated updates per real update
        - verbose: Whether to print debug information during learning
        """
        self.verbose = verbose
        self.num_actions = num_actions
        self.num_states = num_states
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.random_action_rate = rar  # Initial exploration rate
        self.random_action_decay_rate = radr  # Decay for exploration rate
        self.dyna = dyna  # Number of Dyna simulated updates
        self.s = 0  # Last state
        self.a = 0  # Last action

        # Initialize Q-table with zeros (state × action)
        self.q_table = np.zeros((num_states, num_actions), dtype=np.float32)

        # For Dyna-Q: track transition counts and estimated rewards
        self.T_C = np.full((num_states, num_actions, num_states), 0.00001)
        self.reward = np.zeros((num_states, num_actions))
        self.transition = self.T_C / self.T_C.sum(axis=2, keepdims=True)

    def querysetstate(self, s):
        """
        Set the current state, choose an action using epsilon-greedy strategy.

        Parameters:
        - s: The current state

        Returns:
        - a: The selected action
        """
        self.s = s
        # Epsilon-greedy action selection
        if np.random.rand() < self.random_action_rate:
            action = np.random.randint(0, self.num_actions)
        else:
            action = np.argmax(self.q_table[s])
        self.a = action

        if self.verbose:
            print(f"s = {s}, a = {action}")
        return action

    def query(self, s_prime, r):
        """
        Update Q-table based on observed transition and reward. Optionally use Dyna-Q.

        Parameters:
        - s_prime: The new state after taking action `a` from state `s`
        - r: The observed reward for the action
        """
        # Traditional Q-learning update rule
        old_q = self.q_table[self.s, self.a]
        max_q_next = np.max(self.q_table[s_prime])
        self.q_table[self.s, self.a] = (1 - self.alpha) * old_q + self.alpha * (r + self.gamma * max_q_next)

        # --- Dyna-Q simulated updates ---
        if self.dyna > 0:
            # Update model: increment observed transition count
            self.T_C[self.s, self.a, s_prime] += 1
            self.transition[self.s, self.a] = self.T_C[self.s, self.a] / self.T_C[self.s, self.a].sum()

            # Update reward model for this state-action pair
            self.reward[self.s, self.a] = (1 - self.alpha) * self.reward[self.s, self.a] + self.alpha * r

            # Simulate experience and apply Q-learning updates
            for _ in range(self.dyna):
                s_sim = np.random.randint(0, self.num_states)
                a_sim = np.random.randint(0, self.num_actions)
                s_prime_sim = np.argmax(self.transition[s_sim, a_sim])
                r_sim = self.reward[s_sim, a_sim]

                self.q_table[s_sim, a_sim] += self.alpha * (
                        r_sim + self.gamma * np.max(self.q_table[s_prime_sim]) - self.q_table[s_sim, a_sim]
                )

        # Decay the exploration rate
        self.random_action_rate *= self.random_action_decay_rate

        # Update current state and choose next action (epsilon-greedy again)
        self.s = s_prime
        if np.random.rand() < self.random_action_rate:
            self.a = np.random.randint(0, self.num_actions)
        else:
            self.a = np.argmax(self.q_table[s_prime])
        return self.a
