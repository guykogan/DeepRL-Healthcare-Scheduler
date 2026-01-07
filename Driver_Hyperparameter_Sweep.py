"""
Driver.py

Author: Guy Kogan

This script runs the patient scheduling simulation using a reinforcement learning Q-Learner.
It performs a full hyperparameter sweep across combinations of:
    - alpha (learning rate)
    - gamma (discount factor)
    - rar (random action rate, i.e. exploration)

For each combination, it trains and evaluates the Q-Learner and reports the top 5
best-performing configurations based on:
    - lowest no-show rate
    - highest slot utilization
"""

# --- Import necessary modules ---
from Patient_Generator import generate_patients         # Function to generate synthetic patient data
from Scheduler_Receptionist import run_scheduler        # (optional) heuristic baseline – not used here
from RLAppointmentScheduler import RLAppointmentScheduler  # Wrapper for training & running the RL agent
from NeuralRLAgent import NeuralRLAgent  # The core neural reinforcement learning agent
import pandas as pd                                     # For tabular results and CSV export
import numpy as np                                      # For generating hyperparameter ranges
from itertools import product                           # To create all (alpha, gamma, rar) combinations

# --- Global simulation config ---
config = {
    "providers": 3,                  # Number of doctors/providers available
    "max_schedule_window": 27,      # Days ahead patients can be scheduled
    "seed": 42,                     # Random seed for reproducibility
    "num_patients": 1000,           # Number of patients to simulate
    "num_episodes": 1000            # Training iterations per hyperparameter combo
}


def run_program():
    # --- Extract config parameters ---
    providers = config["providers"]
    seed = config["seed"]
    max_schedule_window = config["max_schedule_window"]
    num_patients = config["num_patients"]
    num_episodes = config["num_episodes"]

    # --- Generate the synthetic patient dataset ---
    patients_df = generate_patients(seed=seed, n_patients=num_patients)

    # --- Define grid search hyperparameter ranges ---
    alphas = [round(a, 1) for a in np.arange(0.0, 1.1, 0.1)]     # Learning rate
    gammas = [round(g, 1) for g in np.arange(0.0, 1.1, 0.1)]     # Discount factor
    rars = [round(r, 1) for r in np.arange(0.0, 1.1, 0.1)]       # Random action rate (exploration)
    hyperparam_combinations = list(product(alphas, gammas, rars))  # All 11x11x11 = 1331 combinations

    results = []  # To store results for each combo

    # --- Run the full grid search ---
    for i, (alpha, gamma, rar) in enumerate(hyperparam_combinations):
        print(f"Testing combo {i+1}/{len(hyperparam_combinations)}: alpha={alpha}, gamma={gamma}, rar={rar}")

        # Initialize a new RL Agent with current hyperparams
        rl_agent = NeuralRLAgent(
            num_states=1944,  # Based on discretized feature space
            num_actions=max_schedule_window,  # One action per possible day
            alpha=alpha,
            gamma=gamma,
            rar=rar,
            radr=0.99  # Decay rate for rar
        )

        # Initialize the scheduling system
        rl_scheduler = RLAppointmentScheduler(rl_agent, n_providers=providers, max_schedule_window=max_schedule_window)

        # Train the RL Agent
        rl_scheduler.train(n_episodes=num_episodes, n_patients=num_patients)

        # Evaluate using the same patient data (but no exploration)
        appts_qlearner = rl_scheduler.run_episode(patients_df.copy(), training=False)

        # --- Calculate performance metrics ---
        scheduled = appts_qlearner.dropna(subset=['scheduled_day'])    # Appointments that got scheduled
        seen = scheduled['seen'].sum()                                 # Patients who showed up

        no_show_rate = (
            (1 - seen / len(scheduled)) * 100 if len(scheduled) > 0 else 100
        )

        utilization = (
            scheduled['appointment_length_min'].sum()
            / (scheduled['scheduled_day'].nunique() * providers * 540)
        ) * 100  # 540 minutes = 9 working hours per day

        # Store results
        results.append({
            "alpha": alpha,
            "gamma": gamma,
            "rar": rar,
            "no_show_rate": round(no_show_rate, 2),
            "slot_utilization": round(utilization, 2),
            "scheduled": len(scheduled),
            "seen": int(seen)
        })

    # --- Compile and report best-performing combinations ---
    df_results = pd.DataFrame(results)

    # Sort first by 'seen' (descending), then by 'utilization' (descending)
    df_results = df_results.sort_values(by=["seen", "slot_utilization"], ascending=[False, False])

    # Print top 5 combos
    print("\nTop 5 Best Performing Hyperparameter Combos:")
    print(df_results.head(5).to_string(index=False))

    # Optional: save all results to CSV
    df_results.to_csv("QScheduler_Hyperparameter_Results.csv", index=False)


# --- Main entry point ---
if __name__ == '__main__':
    run_program()
    print("Complete!")