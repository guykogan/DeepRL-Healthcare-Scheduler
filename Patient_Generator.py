"""
generate_patients.py

Author: Guy Kogan

This module provides a function to simulate a population of patients
with varying urgency levels, request dates, and preferred appointment dates.
It is used to generate synthetic data for scheduling experiments.
"""

import numpy as np
import pandas as pd


def generate_patients(n_patients=1000, seed=100):
    """
    Generates a synthetic DataFrame of patients with urgency levels,
    request days, and preferred appointment days.

    Parameters:
        n_patients (int): The number of patients to generate. Default is 1000.
        seed (int): Random seed for reproducibility. Default is 100.

    Returns:
        pandas.DataFrame: A DataFrame with columns:
            - patient_id: Unique identifier for each patient
            - urgency: Urgency level (1 = high, 2 = medium, 3 = low)
            - request_day: Day the patient calls to schedule
            - preferred_day: Day the patient prefers to be scheduled
    """
    np.random.seed(seed)

    # Assign urgency levels based on a weighted probability distribution
    urgency_levels = np.random.choice([1, 2, 3], size=n_patients, p=[0.6, 0.3, 0.1])

    # Simulate the day each patient requests an appointment (0–9)
    request_day = np.random.randint(0, 10, size=n_patients)

    # Simulate patient preference for how many days after request they'd like to be seen
    preferred_delay = np.random.randint(1, 8, size=n_patients)

    # Calculate preferred appointment day
    preferred_day = request_day + preferred_delay

    # Assemble all patient data into a DataFrame
    patients_df = pd.DataFrame({
        'patient_id': np.arange(n_patients),
        'urgency': urgency_levels,
        'request_day': request_day,
        'preferred_day': preferred_day
    })
    patients_df.to_csv('Generated_Patients.csv', index=False)
    return patients_df
