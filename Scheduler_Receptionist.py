"""
Scheduler_Receptionist.py

Author: Guy Kogan

This module simulates a heuristic-based receptionist scheduler for patient appointments.
It assigns patients to available time slots based on urgency, availability, and preferred timing,
and models the likelihood of no-shows increasing with delay beyond preferred day.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Mapping of urgency level to appointment duration (in minutes)
slot_durations = {1: 30, 2: 60, 3: 90}

# Base no-show probability if scheduled on the preferred day
base_no_show_prob = 0.10

# Increase in no-show probability per day beyond preferred
daily_penalty_rate = 0.05


def generate_daily_schedule(n_providers=5):
    """
    Generates available time slots for a single day, for each provider.

    Parameters:
        n_providers (int): Number of healthcare providers. Default is 5.

    Returns:
        list of tuples: Each tuple contains (provider_id, time_slot)
                        where time_slot is a string like "08:00"
    """
    schedule = []
    for provider in range(n_providers):
        current_time = datetime.strptime("08:00", "%H:%M")
        end_time = datetime.strptime("17:00", "%H:%M")

        while current_time + timedelta(minutes=30) <= end_time:
            schedule.append((provider, current_time.strftime("%H:%M")))
            current_time += timedelta(minutes=30)

    return schedule


def run_scheduler(patients_df, n_providers=3):
    """
    Runs a greedy heuristic scheduler that assigns patients to appointment slots
    in order of urgency and availability.

    Parameters:
        patients_df (pandas.DataFrame): DataFrame with patient info, including:
            - patient_id
            - urgency (1 = high, 2 = medium, 3 = low)
            - request_day (day patient calls)
            - preferred_day (ideal day for appointment)
        n_providers (int): Number of providers. Default is 3.

    Returns:
        pandas.DataFrame: Appointment records including scheduled day, wait time,
                          no-show prediction, and slot details.
    """
    schedule = {}  # Dictionary holding daily schedules
    appointments = []  # Final list of confirmed appointments
    pending_patients = patients_df.copy()
    scheduled_ids = set()
    day = 0

    # Keep scheduling until all patients are handled
    while len(scheduled_ids) < len(patients_df):

        # Generate daily schedule if not already created
        if day not in schedule:
            schedule[day] = generate_daily_schedule(n_providers)

        available_slots = schedule[day]

        # Select patients eligible to be scheduled today
        todays_pool = pending_patients[
            (pending_patients['request_day'] <= day) &
            (~pending_patients['patient_id'].isin(scheduled_ids))
        ].sort_values(by='urgency', ascending=False)

        for _, row in todays_pool.iterrows():
            duration = slot_durations[row['urgency']]
            slots_needed = duration // 30

            # Try to find contiguous available slots with the same provider
            for i in range(len(available_slots) - slots_needed + 1):
                provider_ids = [slot[0] for slot in available_slots[i:i+slots_needed]]
                time_slots = [slot[1] for slot in available_slots[i:i+slots_needed]]

                if len(set(provider_ids)) == 1:  # All same provider
                    provider_id = provider_ids[0]
                    time_str = time_slots[0]

                    # Book slots by removing them from availability
                    for j in range(slots_needed):
                        available_slots.remove((provider_id, time_slots[j]))

                    wait_time = day - row['request_day']
                    delay = max(0, day - row['preferred_day'])

                    # Calculate dynamic no-show probability
                    penalty = delay * daily_penalty_rate
                    no_show_prob = min(1.0, base_no_show_prob + penalty)
                    actual_no_show = np.random.rand() < no_show_prob

                    # Record the appointment
                    appointments.append({
                        'patient_id': row['patient_id'],
                        'urgency': row['urgency'],
                        'request_day': row['request_day'],
                        'preferred_day': row['preferred_day'],
                        'scheduled_day': day,
                        'provider_id': provider_id,
                        'time_slot': time_str,
                        'appointment_length_min': duration,
                        'wait_time': wait_time,
                        'delay_beyond_preference': delay,
                        'no_show': actual_no_show,
                        'seen': not actual_no_show
                    })

                    scheduled_ids.add(row['patient_id'])
                    break  # Move to next patient

        day += 1  # Advance to the next day

    return pd.DataFrame(appointments)
