"""
QScheduler.py

Author: Guy Kogan

This module implements a Q-learning based appointment scheduler that learns
to optimize patient bookings by minimizing no-shows and balancing
appointment slot utilization.
"""

import numpy as np
import pandas as pd
from Patient_Generator import generate_patients
from Scheduler_Receptionist import generate_daily_schedule


class QScheduler:
    """
    A scheduler that uses a Q-learning agent to book appointments for patients
    based on urgency, schedule load, and patient flexibility.
    """

    def __init__(self, qlearner, n_providers=5, max_schedule_window=27, verbose=False):
        """
        Initialize the QScheduler.

        Parameters:
            qlearner: An instance of the QLearner class.
            n_providers (int): Number of available providers per day.
            max_schedule_window (int): Number of future days to consider for scheduling.
            verbose (bool): If True, prints debugging information during training.
        """
        self.qlearner = qlearner
        self.n_providers = n_providers
        self.max_schedule_window = max_schedule_window
        self.verbose = verbose

        # Appointment length in minutes by urgency level
        self.slot_durations = {1: 30, 2: 60, 3: 90}

        # Debug tracking
        self.debug_rewards = []
        self.debug_states = []

    def get_state(self, urgency, preferred_day, schedule, flexibility, total_patients):
        urgency_bin = urgency - 1  # 0 = high, 1 = medium, 2 = low
        day_bin = min(preferred_day // 3, 8)

        slot_view = [len(schedule.get(preferred_day + i, [])) for i in range(3)]
        slot_sum = sum(slot_view)
        slot_level = min(slot_sum // 1000, 5)

        flex_bin = 0 if flexibility <= 4 else 1 if flexibility <= 9 else 2

        if total_patients <= 500:
            patient_bin = 0
        elif total_patients <= 750:
            patient_bin = 1
        elif total_patients <= 1000:
            patient_bin = 2
        else:
            patient_bin = 3

        # 3 (urgency) × 9 × 6 × 3 × 4 = 1944 total states
        state_index = (
                urgency_bin * 9 * 6 * 3 * 4 +
                day_bin * 6 * 3 * 4 +
                slot_level * 3 * 4 +
                flex_bin * 4 +
                patient_bin
        )
        return state_index

    def run_episode(self, patients_df, training=True):
        """
        Runs one scheduling episode, either training the Q-learner or testing performance.

        Parameters:
            patients_df (DataFrame): The generated patient data.
            training (bool): Whether to train the Q-learner or use it in test mode.

        Returns:
            DataFrame: Appointment outcomes.
        """
        # Generate a blank schedule for the next 100 days
        schedule = {day: generate_daily_schedule(self.n_providers) for day in range(100)}
        appointments = []

        for _, patient in patients_df.iterrows():
            pid = patient['patient_id']
            urgency = patient['urgency']
            request_day = patient['request_day']
            preferred_day = patient['preferred_day']
            flexibility = preferred_day - request_day

            # Calculate load level of future slots
            upcoming_slots = sum(len(schedule[d]) for d in
                                 range(request_day, request_day + self.max_schedule_window) if d in schedule)
            total_possible = self.max_schedule_window * self.n_providers * (540 // 30)
            load_level = 1.0 - (upcoming_slots / total_possible)

            # Get state and action
            state = self.get_state(urgency, preferred_day, schedule, flexibility, patients_df.shape[0])
            action = self.qlearner.query(state, 0)
            target_day = min(request_day + action, max(schedule.keys()))

            slots = schedule.get(target_day, [])
            duration = self.slot_durations[urgency]
            required_slots = duration // 30

            # Find available contiguous time slots with one provider
            found = False
            for i in range(len(slots) - required_slots + 1):
                provider_ids = [slots[j][0] for j in range(i, i + required_slots)]
                time_slots = [slots[j][1] for j in range(i, i + required_slots)]
                if len(set(provider_ids)) == 1:
                    provider_id = provider_ids[0]
                    for j in range(required_slots):
                        slots.remove((provider_id, time_slots[j]))
                    found = True
                    break

            if found:
                # Calculate outcomes and reward
                wait_days = target_day - request_day
                delay = max(0, target_day - preferred_day)
                no_show_prob = min(1.0, 0.10 + 0.05 * delay)
                no_show = np.random.rand() < no_show_prob

                # Reward shaping
                reward = -2.5 if no_show else 7
                excess_wait = max(0, wait_days - (preferred_day - request_day))
                reward -= 0.25 * excess_wait
                slot_fill_bonus = (1.0 - load_level) * 0.5
                reward += slot_fill_bonus
                if urgency == 3 and wait_days < 2:
                    reward -= 1

                if training:
                    self.qlearner.query(state, reward)

                appointments.append({
                    'patient_id': pid,
                    'urgency': urgency,
                    'request_day': request_day,
                    'preferred_day': preferred_day,
                    'scheduled_day': target_day,
                    'wait_time': wait_days,
                    'delay_beyond_preference': delay,
                    'no_show': no_show,
                    'seen': not no_show,
                    'appointment_length_min': duration,
                })
            else:
                # If no slots are available
                if training:
                    self.qlearner.query(state, -10.0)
                appointments.append({
                    'patient_id': pid,
                    'urgency': urgency,
                    'request_day': request_day,
                    'preferred_day': preferred_day,
                    'scheduled_day': np.nan,
                    'wait_time': self.max_schedule_window,
                    'delay_beyond_preference': self.max_schedule_window,
                    'no_show': True,
                    'seen': False,
                    'appointment_length_min': 0,
                })

        return pd.DataFrame(appointments)

    def train(self, n_episodes=1000, n_patients=1000):
        """
        Train the Q-learner over multiple episodes.

        Parameters:
            n_episodes (int): Number of training episodes.
            n_patients (int): Number of patients per episode.

        Returns:
            DataFrame: Training history with wait time, no-show rate, and seen count.
        """
        history = []
        unchanged_count = 0
        qtable_prev = self.qlearner.q_table.copy()

        for ep in range(n_episodes):
            patients = generate_patients(n_patients)
            appts = self.run_episode(patients, training=True)

            wait = appts['wait_time'].mean()
            noshow = appts['no_show'].mean()
            seen = appts['seen'].sum()
            history.append((ep, wait, noshow, seen))

            # Convergence check
            if np.allclose(self.qlearner.q_table, qtable_prev, atol=1e-4):
                unchanged_count += 1
                if unchanged_count >= 25:
                    print(f"Converged at episode {ep}")
                    break
            else:
                unchanged_count = 0
                qtable_prev = self.qlearner.q_table.copy()

            if self.verbose:
                print(f"Episode {ep}: Avg Wait={wait:.2f}, No-Show={noshow:.2%}, Seen={seen}")

        return pd.DataFrame(history, columns=['episode', 'avg_wait', 'no_show_rate', 'seen_count'])
