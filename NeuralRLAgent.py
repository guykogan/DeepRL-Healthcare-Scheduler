"""
Neural Reinforcement Learning Agent
===================================

This module defines a small, self‑contained Deep Q‑Network (DQN) style
agent suitable for discrete state and action spaces.

The implementation uses a neural network built with PyTorch to approximate
Q-values for reinforcement learning. The public interface is kept
intentionally simple so that other modules can use it as a black-box
reinforcement learning agent:

    - ``querysetstate(state)``:  sets the current state and returns an
      action chosen with an epsilon-greedy policy.
    - ``query(next_state, reward)``: updates the underlying neural
      network using the transition from the *previous* state/action
      and returns the next action for ``next_state``.

Internally, the agent maintains:

    - A policy network and a separate target network (classic DQN).
    - A replay buffer for off‑policy updates.
    - An epsilon schedule for balancing exploration and exploitation.

The implementation focuses on clarity and readability so that it can be
used as a portfolio-quality example of applied reinforcement learning.
"""

from __future__ import annotations

import random
from collections import deque, namedtuple
from typing import Deque, Optional

import torch
from torch import nn, optim

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


class _DQNNetwork(nn.Module):
    """
    Simple feed-forward network used to approximate Q-values.

    The network operates on an embedded representation of discrete states:

    - An ``nn.Embedding`` layer maps each integer state index to a dense
      vector.
    - A small multi-layer perceptron maps the embedding to a vector of
      Q-values, one for each discrete action.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(num_states, embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, state_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        state_indices:
            Long tensor of shape ``(batch_size,)`` containing integer
            state identifiers.

        Returns
        -------
        torch.Tensor
            Q-values with shape ``(batch_size, num_actions)``.
        """
        embedded = self.embedding(state_indices)
        return self.mlp(embedded)


class NeuralRLAgent:
    """
    Deep Q-Network based learner for discrete states and actions.

    The class is intentionally lightweight and framework-agnostic from
    the caller's perspective: the rest of the system only needs to
    provide integer state indices and scalar rewards, while the agent
    handles all learning details internally.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        # ------------------------------------------------------------------
        # Modern DQN-style parameters
        # ------------------------------------------------------------------
        gamma: float = 0.99,
        learning_rate: Optional[float] = None,
        epsilon_start: Optional[float] = None,
        epsilon_end: float = 0.05,
        epsilon_decay: Optional[float] = None,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        target_update_interval: int = 1_000,
        device: Optional[torch.device] = None,
        verbose: bool = False,
        # ------------------------------------------------------------------
        # Backwards-compatibility parameters (legacy API)
        # ------------------------------------------------------------------
        alpha: float = 0.2,
        rar: float = 0.5,
        radr: float = 0.99,
        dyna: int = 0,
    ) -> None:
        """
        Initialize the neural reinforcement learning agent.

        Parameters (modern API)
        ----------
        num_states:
            Size of the discrete state space (states are ints
            in ``[0, num_states - 1]``).
        num_actions:
            Number of discrete actions available at each state.
        gamma:
            Discount factor controlling how much future rewards matter.
        learning_rate:
            Learning rate for the Adam optimizer. If ``None``, falls
            back to the legacy ``alpha`` parameter.
        epsilon_start:
            Initial probability of selecting a random action
            (exploration). If ``None``, falls back to the legacy
            ``rar`` parameter.
        epsilon_end:
            Minimum exploration probability after decay.
        epsilon_decay:
            Multiplicative factor applied to epsilon after each call to
            :meth:`query`. If ``None``, falls back to the legacy
            ``radr`` parameter.
        buffer_size:
            Maximum length of the replay buffer.
        batch_size:
            Number of transitions sampled per gradient step.
        target_update_interval:
            Number of environment steps between hard copies of the
            policy network into the target network.
        device:
            Optional explicit torch device. If ``None``, CUDA will be
            used when available, otherwise CPU.
        verbose:
            If ``True``, prints occasional debug information.
        alpha:
            Alias for ``learning_rate`` kept for backwards compatibility.
        rar:
            Alias for ``epsilon_start`` (initial exploration rate).
        radr:
            Alias for ``epsilon_decay`` (exploration decay factor).
        dyna:
            Present only for API compatibility; ignored by the neural
            implementation.
        """
        self.num_states = int(num_states)
        self.num_actions = int(num_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_interval = int(target_update_interval)
        self.verbose = verbose

        # Resolve legacy aliases when modern arguments are not supplied.
        if learning_rate is None:
            learning_rate = alpha
        if epsilon_start is None:
            epsilon_start = rar
        if epsilon_decay is None:
            epsilon_decay = radr

        # Device selection: prefer GPU if available.
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Online and target networks.
        self.policy_net = _DQNNetwork(num_states, num_actions).to(self.device)
        self.target_net = _DQNNetwork(num_states, num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=float(learning_rate))

        # Replay buffer storing (s, a, r, s', done) tuples.
        self.replay_buffer: Deque[Transition] = deque(maxlen=int(buffer_size))

        # Exploration schedule.
        self.epsilon = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)

        # Internal tracking of the most recent state and action so that
        # ``query`` can apply updates using the previous transition.
        self._last_state: Optional[int] = None
        self._last_action: Optional[int] = None
        self._step_count: int = 0

    # ------------------------------------------------------------------
    # Public interface used by the scheduling code
    # ------------------------------------------------------------------
    def querysetstate(self, state: int) -> int:
        """
        Register the current state and choose an action.

        This should be called at the start of an episode, before any
        rewards have been observed.

        Parameters
        ----------
        state:
            Integer identifier for the current environment state.

        Returns
        -------
        int
            Selected action index in ``[0, num_actions - 1]``.
        """
        action = self._select_action(state)
        self._last_state = int(state)
        self._last_action = int(action)

        if self.verbose:
            print(f"[querysetstate] state={state}, action={action}")

        return action

    def query(self, next_state: int, reward: float) -> int:
        """
        Update the model with a transition and return the next action.

        The contract mirrors the classic `query` method from many
        introductory RL assignments: the learner internally stores the
        most recent state and action, receives a reward and the next
        state, and then returns the action to take from that next state.

        If this is the very first call (no previous state/action), the
        reward is ignored and the method simply behaves like
        :meth:`querysetstate`.

        Parameters
        ----------
        next_state:
            Integer identifier for the new state ``s'``.
        reward:
            Scalar reward observed after transitioning from the previous
            state/action.

        Returns
        -------
        int
            Action index for the new state.
        """
        next_state_int = int(next_state)

        # If we have no previous transition stored yet, treat this as a
        # pure action selection call.
        if self._last_state is None or self._last_action is None:
            return self.querysetstate(next_state_int)

        # Store transition in replay buffer.
        transition = Transition(
            state=self._last_state,
            action=self._last_action,
            reward=float(reward),
            next_state=next_state_int,
            done=False,
        )
        self.replay_buffer.append(transition)

        # Perform one gradient update if there is enough data.
        if len(self.replay_buffer) >= self.batch_size:
            self._optimize_model()

        # Periodically sync target network with policy network.
        self._step_count += 1
        if self._step_count % self.target_update_interval == 0 and self._step_count > 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Decay epsilon towards its floor.
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon, self.epsilon_end)

        # Choose action for the new state and cache it.
        action = self._select_action(next_state_int)
        self._last_state = next_state_int
        self._last_action = int(action)

        if self.verbose:
            print(
                "[query] last_state=%d, last_action=%d, "
                "reward=%.3f, next_state=%d, next_action=%d, epsilon=%.3f"
                % (
                    transition.state,
                    transition.action,
                    transition.reward,
                    next_state_int,
                    action,
                    self.epsilon,
                )
            )

        return action

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _select_action(self, state: int) -> int:
        """
        Epsilon-greedy action selection.

        With probability ``epsilon`` a random action is chosen; otherwise
        the action with the highest Q-value under the current policy
        network is selected.
        """
        if random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        state_tensor = torch.tensor([state], dtype=torch.long, device=self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def _optimize_model(self) -> None:
        """
        Perform one gradient step on a minibatch from the replay buffer.

        The loss is the mean squared error between:

            target_q = r + gamma * max_a' Q_target(s', a')
            predicted_q = Q_policy(s, a)

        where ``Q_target`` is a slowly updated copy of the policy
        network, as in the original DQN algorithm.
        """
        batch = random.sample(self.replay_buffer, self.batch_size)
        batch_transitions = Transition(*zip(*batch))

        # Convert to tensors on the chosen device.
        state_batch = torch.tensor(batch_transitions.state, dtype=torch.long, device=self.device)
        action_batch = torch.tensor(
            batch_transitions.action, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        reward_batch = torch.tensor(
            batch_transitions.reward, dtype=torch.float32, device=self.device
        ).unsqueeze(1)
        next_state_batch = torch.tensor(
            batch_transitions.next_state,
            dtype=torch.long,
            device=self.device,
        )
        done_batch = torch.tensor(
            batch_transitions.done,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(1)

        # Q(s, a) under current policy.
        q_values = self.policy_net(state_batch)
        q_sa = q_values.gather(1, action_batch)

        # max_a' Q_target(s', a') for the next states.
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch)
            max_next_q = next_q_values.max(dim=1, keepdim=True).values

        # Bellman target.
        target_q = reward_batch + self.gamma * max_next_q * (1.0 - done_batch)

        loss = nn.functional.mse_loss(q_sa, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Optional: clip gradients for numerical stability.
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        if self.verbose and self._step_count % 500 == 0:
            print(f"[optimize_model] step={self._step_count}, loss={loss.item():.6f}")

