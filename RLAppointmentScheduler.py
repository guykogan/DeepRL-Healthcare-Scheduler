"""
Reinforcement Learning Appointment Scheduler
============================================

This module wires a neural reinforcement learning agent into the patient
appointment scheduling environment.

The idea is to expose a clean, high-level interface:

    - :meth:`train` runs multiple simulated episodes and updates the
      underlying RL agent.
    - :meth:`run_episode` executes a single pass over a given patient
      cohort, either in training or evaluation mode.

The actual neural network and learning logic live inside the RL agent,
while this class is focused on:

    - Translating real-world scheduling features into discrete states.
    - Generating actions and applying them to the appointment calendar.
    - Computing rewards that reflect business goals (no-shows,
      utilization, and patient-centered access).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from Patient_Generator import generate_patients
from Scheduler_Receptionist import generate_daily_schedule


class RLAppointmentScheduler:
    """
    Reinforcement-learning-driven appointment scheduler.

    The scheduler wraps a neural RL agent instance and exposes a
    simulation-friendly interface for training and evaluation. It is
    intentionally stateless between episodes so that different patient
    cohorts or parameter configurations can be explored.
    """

    def __init__(
        self,
        rl_agent,
        n_providers: int = 5,
        max_schedule_window: int = 27,
        verbose: bool = False,
    ) -> None:
        """
        Initialize the scheduler.

        Parameters
        ----------
        rl_agent:
            An object implementing the ``querysetstate`` and ``query``
            methods (typically an instance of :class:`NeuralRLAgent`).
        n_providers:
            Number of providers available each day.
        max_schedule_window:
            Number of future days to consider when placing an
            appointment relative to a patient's request day.
        verbose:
            If ``True``, prints per-episode diagnostics during training.
        """
        self.rl_agent = rl_agent
        self.n_providers = int(n_providers)
        self.max_schedule_window = int(max_schedule_window)
        self.verbose = verbose

        # Mapping from urgency level to appointment duration (minutes).
        self.slot_durations: Dict[int, int] = {1: 30, 2: 60, 3: 90}

        # Optional debug traces which can be inspected after training.
        self.debug_rewards: List[float] = []
        self.debug_states: List[int] = []

    # ------------------------------------------------------------------
    # State representation
    # ------------------------------------------------------------------
    def get_state(
        self,
        urgency: int,
        preferred_day: int,
        schedule: Dict[int, List[Tuple[int, str]]],
        flexibility: int,
        total_patients: int,
    ) -> int:
        """
        Convert patient and system features into a discrete state index.

        The state space is intentionally compact but expressive. It
        combines:

        - ``urgency``      → 3 bins  (high/medium/low)
        - preferred day    → 9 bins  (3-day buckets over a 27-day window)
        - short-horizon load (next few days) → 6 bins
        - flexibility      → 3 bins
        - total volume     → 4 bins

        These bins are composed into a single integer index so that the
        learner can treat the problem as a standard discrete MDP.
        """
        # Urgency: values are 1–3 in the data; shift to 0–2 for indexing.
        urgency_bin = int(urgency) - 1

        # Coarsely bucket the preferred day into 3-day windows.
        day_bin = min(int(preferred_day) // 3, 8)

        # Estimate short-term load from the next three days of the
        # schedule. We care about how "crowded" the near future is,
        # rather than exact slot positions here.
        slot_view = [len(schedule.get(preferred_day + offset, [])) for offset in range(3)]
        slot_sum = sum(slot_view)
        # Bucket load into six levels; the absolute threshold is
        # environment-specific and can be tuned empirically.
        slot_level = min(slot_sum // 1_000, 5)

        # Flexibility: how far a patient is willing to deviate from the
        # preferred date. This influences whether pushing them out is
        # "cheap" or heavily penalised in the reward.
        if flexibility <= 4:
            flex_bin = 0
        elif flexibility <= 9:
            flex_bin = 1
        else:
            flex_bin = 2

        # Total volume of patients in the cohort provides a rough proxy
        # for system pressure (e.g., flu season vs. a typical week).
        if total_patients <= 500:
            patient_bin = 0
        elif total_patients <= 750:
            patient_bin = 1
        elif total_patients <= 1_000:
            patient_bin = 2
        else:
            patient_bin = 3

        # Compose the five categorical dimensions into a single index:
        #   urgency:  3 values
        #   day:      9 values
        #   slots:    6 values
        #   flex:     3 values
        #   volume:   4 values
        #
        # Total number of distinct states = 3 × 9 × 6 × 3 × 4 = 1 944,
        # which matches the configuration used by the drivers.
        state_index = (
            urgency_bin * 9 * 6 * 3 * 4
            + day_bin * 6 * 3 * 4
            + slot_level * 3 * 4
            + flex_bin * 4
            + patient_bin
        )
        return int(state_index)

    # ------------------------------------------------------------------
    # Core simulation logic
    # ------------------------------------------------------------------
    def run_episode(self, patients_df: pd.DataFrame, training: bool = True) -> pd.DataFrame:
        """
        Simulate a full scheduling run over a cohort of patients.

        Parameters
        ----------
        patients_df:
            DataFrame describing the patients to be scheduled. At a
            minimum it must include the columns:

            - ``patient_id``
            - ``urgency``
            - ``request_day``
            - ``preferred_day``
        training:
            If ``True``, the underlying learner will be updated using
            observed rewards. If ``False``, the episode is purely
            evaluative and the learner is not modified.

        Returns
        -------
        pandas.DataFrame
            One row per patient with scheduling outcomes (wait time,
            delay, no-show indicator, etc.).
        """
        # Each episode starts from a fresh calendar. For simplicity we
        # allocate 100 days of potential schedule.
        schedule = {day: generate_daily_schedule(self.n_providers) for day in range(100)}
        appointments = []

        # Reset debug traces for this episode.
        self.debug_rewards.clear()
        self.debug_states.clear()

        # Interaction pattern: each patient is a sequential decision.
        # We track the reward from the previous patient to update Q-values
        # when processing the current patient.
        prev_reward = None
        is_first_patient = True

        for _, patient in patients_df.iterrows():
            # ------------------------------------------------------------------
            # Extract patient-specific features
            # ------------------------------------------------------------------
            pid = patient["patient_id"]
            urgency = int(patient["urgency"])
            request_day = int(patient["request_day"])
            preferred_day = int(patient["preferred_day"])
            flexibility = preferred_day - request_day

            # Current load factor: how many slots are already claimed in
            # the future window visible to the agent.
            upcoming_slots = sum(
                len(schedule[day])
                for day in range(request_day, request_day + self.max_schedule_window)
                if day in schedule
            )
            total_possible = (
                self.max_schedule_window
                * self.n_providers
                * (540 // 30)  # 9 hours/day at 30-minute increments
            )
            load_level = 1.0 - (upcoming_slots / total_possible)

            # Encode the environment into a discrete state index.
            state = self.get_state(
                urgency=urgency,
                preferred_day=preferred_day,
                schedule=schedule,
                flexibility=flexibility,
                total_patients=patients_df.shape[0],
            )
            self.debug_states.append(state)

            # ------------------------------------------------------------------
            # Select an action (which day to schedule on)
            # ------------------------------------------------------------------
            if training:
                # Training mode: use proper sequential RL pattern
                if is_first_patient:
                    # First patient: just get action (no previous reward)
                    action = self.rl_agent.querysetstate(state)
                    is_first_patient = False
                else:
                    # Subsequent patients: update Q(prev_state, prev_action)
                    # with prev_reward, then get action for current state
                    if prev_reward is not None:
                        action = self.rl_agent.query(state, prev_reward)
                    else:
                        # Fallback if somehow prev_reward is None
                        action = self.rl_agent.querysetstate(state)
            else:
                # Evaluation mode: keep the policy fixed and simply pick
                # the greedy/e-greedy action for this state.
                action = self.rl_agent.querysetstate(state)

            target_day = min(request_day + int(action), max(schedule.keys()))

            # ------------------------------------------------------------------
            # Attempt to place the appointment on the selected day
            # If the chosen day doesn't have slots, try nearby days as fallback
            # This helps the agent learn faster by reducing failed attempts
            # ------------------------------------------------------------------
            duration = self.slot_durations[urgency]
            required_slots = duration // 30

            found = False
            chosen_provider = None
            chosen_time_slots: List[str] = []
            actual_scheduled_day = target_day

            # Try the chosen day first, then try nearby days if needed
            days_to_try = [target_day]
            # Add nearby days within the schedule window as fallback
            for offset in range(1, min(5, self.max_schedule_window)):
                if request_day + offset <= max(schedule.keys()):
                    days_to_try.append(request_day + offset)
                if target_day - offset >= request_day:
                    days_to_try.append(target_day - offset)

            # Remove duplicates and sort
            days_to_try = sorted(set(days_to_try))

            for try_day in days_to_try:
                slots = schedule.get(try_day, [])
                if len(slots) < required_slots:
                    continue

                # Search for a contiguous block of slots with the same provider
                for start_idx in range(len(slots) - required_slots + 1):
                    provider_ids = [slots[j][0] for j in range(start_idx, start_idx + required_slots)]
                    time_slots = [slots[j][1] for j in range(start_idx, start_idx + required_slots)]
                    if len(set(provider_ids)) == 1:
                        chosen_provider = provider_ids[0]
                        chosen_time_slots = time_slots
                        actual_scheduled_day = try_day
                        for j in range(required_slots):
                            slots.remove((chosen_provider, time_slots[j]))
                        found = True
                        break
                
                if found:
                    break

            if found:
                # --------------------------------------------------------------
                # Compute outcomes and reward signal
                # --------------------------------------------------------------
                wait_days = actual_scheduled_day - request_day
                delay = max(0, actual_scheduled_day - preferred_day)

                # Simple no-show model: risk increases linearly with
                # days beyond the preferred date.
                no_show_prob = min(1.0, 0.10 + 0.05 * delay)
                no_show = bool(np.random.rand() < no_show_prob)

                # Reward design ensures scheduling is ALWAYS better than
                # not scheduling, even for patients with very low show
                # probability (e.g., 1%). This is achieved by:
                #
                #   1. Base positive reward for successfully scheduling
                #      (regardless of outcome) = +5.0
                #   2. Large bonus if patient shows up = +20.0
                #   3. Small penalty if no-show = -1.0
                #
                # Even with 1% show rate: 0.01 * (5 + 20) + 0.99 * (5 - 1)
                #   = 0.25 + 3.96 = +4.21 (very positive!)
                # vs. unscheduled: -100.0 (much worse)
                base_scheduling_reward = 5.0  # Reward for successfully scheduling
                if no_show:
                    reward = base_scheduling_reward - 1.0  # Small penalty for no-show
                else:
                    reward = base_scheduling_reward + 20.0  # Large bonus for showing up

                # Penalize waiting significantly longer than the
                # patient's flexibility window, but keep the penalty
                # modest so the agent still prefers "some care" over
                # "no care".
                ideal_wait = max(0, preferred_day - request_day)
                excess_wait = max(0, wait_days - ideal_wait)
                reward -= 0.05 * excess_wait  # Very small penalty to encourage scheduling

                # Bonus for filling the schedule when it is
                # under-utilized; pushes toward higher utilisation.
                slot_fill_bonus = (1.0 - load_level) * 2.0  # Increased bonus
                reward += slot_fill_bonus

                # Mild penalty if a low-urgency patient is seen
                # extremely quickly, preserving capacity for higher
                # urgency patients.
                if urgency == 3 and wait_days < 2:
                    reward -= 0.25  # Very small penalty

                if training:
                    # Store reward to be used when processing next patient
                    prev_reward = reward
                    self.debug_rewards.append(reward)

                appointments.append(
                    {
                        "patient_id": pid,
                        "urgency": urgency,
                        "request_day": request_day,
                        "preferred_day": preferred_day,
                        "scheduled_day": actual_scheduled_day,
                        "wait_time": wait_days,
                        "delay_beyond_preference": delay,
                        "no_show": no_show,
                        "seen": not no_show,
                        "appointment_length_min": duration,
                        "provider_id": chosen_provider,
                        "time_slots": chosen_time_slots,
                    }
                )
            else:
                # Appointment could not be scheduled at all. This is
                # considered significantly worse than a no-show, since
                # the patient never receives care. The penalty is set
                # high enough that even scheduling a patient with 1%
                # show probability is much better than leaving them
                # unscheduled.
                if training:
                    # Store penalty to be used when processing next patient
                    prev_reward = -100.0
                    self.debug_rewards.append(-100.0)

                appointments.append(
                    {
                        "patient_id": pid,
                        "urgency": urgency,
                        "request_day": request_day,
                        "preferred_day": preferred_day,
                        "scheduled_day": np.nan,
                        "wait_time": self.max_schedule_window,
                        "delay_beyond_preference": self.max_schedule_window,
                        "no_show": True,
                        "seen": False,
                        "appointment_length_min": 0,
                        "provider_id": None,
                        "time_slots": [],
                    }
                )

        return pd.DataFrame(appointments)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self, n_episodes: int = 1_000, n_patients: int = 1_000) -> pd.DataFrame:
        """
        Train the underlying RL agent over multiple simulated episodes.

        Parameters
        ----------
        n_episodes:
            Number of independent episodes to simulate.
        n_patients:
            Number of patients generated per episode.

        Returns
        -------
        pandas.DataFrame
            High-level training history including episode-level
            averages for wait time, no-show rate, and patients seen.
        """
        history: List[Tuple[int, float, float, int]] = []

        for episode in range(n_episodes):
            patients = generate_patients(n_patients)
            appts = self.run_episode(patients, training=True)

            scheduled = appts.dropna(subset=["scheduled_day"])

            # Aggregate episode-level metrics.
            avg_wait = float(scheduled["wait_time"].mean())
            no_show_rate = float(scheduled["no_show"].mean())
            seen_count = int(scheduled["seen"].sum())

            history.append((episode, avg_wait, no_show_rate, seen_count))

            if self.verbose:
                print(
                    f"Episode {episode}: "
                    f"Avg Wait={avg_wait:.2f}, "
                    f"No-Show={no_show_rate:.2%}, "
                    f"Seen={seen_count}"
                )

        return pd.DataFrame(
            history,
            columns=["episode", "avg_wait", "no_show_rate", "seen_count"],
        )

