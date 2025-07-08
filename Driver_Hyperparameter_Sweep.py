
"""
Driver.py

Author: Guy Kogan

This script runs the patient scheduling simulation using both a heuristic scheduler
and a reinforcement learning Q-Learner. It runs a full sweep of hyperparameter combinations
(alpha, gamma, rar) and reports the best 5 configurations based on lowest no-show rate and
highest slot utilization.
"""

from Patient_Generator import generate_patients
from Scheduler_Receptionist import run_scheduler
from QScheduler import QScheduler
from QLearner import QLearner
import pandas as pd
import numpy as np
from itertools import product

config = {
    "providers": 3,
    "max_schedule_window": 27,
    "seed": 42,
    "num_patients": 1000,
    "num_episodes": 1000
}


def run_program():
    providers = config["providers"]
    seed = config["seed"]
    max_schedule_window = config["max_schedule_window"]
    num_patients = config["num_patients"]
    num_episodes = config["num_episodes"]

    # --- Generate Patients & Run Heuristic Scheduler ---
    patients_df = generate_patients(seed=seed, n_patients=num_patients)
    #appts_heuristic = run_scheduler(patients_df.copy(), n_providers=providers)

    # --- Define hyperparameter grid ---
    alphas = [round(a, 1) for a in np.arange(0.0, 1.1, 0.1)]
    gammas = [round(g, 1) for g in np.arange(0.0, 1.1, 0.1)]
    rars = [round(r, 1) for r in np.arange(0.0, 1.1, 0.1)]
    hyperparam_combinations = list(product(alphas, gammas, rars))
    results = []

    for i, (alpha, gamma, rar) in enumerate(hyperparam_combinations):
        print(f"Testing combo {i+1}/{len(hyperparam_combinations)}: alpha={alpha}, gamma={gamma}, rar={rar}")

        qlearner = QLearner(num_states=1944, num_actions=max_schedule_window,
                            alpha=alpha, gamma=gamma, rar=rar, radr=0.99)

        qs = QScheduler(qlearner, n_providers=providers, max_schedule_window=max_schedule_window)
        qs.train(n_episodes=num_episodes, n_patients=num_patients)

        appts_qlearner = qs.run_episode(patients_df.copy(), training=False)
        scheduled = appts_qlearner.dropna(subset=['scheduled_day'])
        seen = scheduled['seen'].sum()
        no_show_rate = (1 - seen / len(scheduled)) * 100 if len(scheduled) > 0 else 100
        utilization = scheduled['appointment_length_min'].sum() / (
            scheduled['scheduled_day'].nunique() * providers * 540) * 100

        results.append({
            "alpha": alpha,
            "gamma": gamma,
            "rar": rar,
            "no_show_rate": round(no_show_rate, 2),
            "slot_utilization": round(utilization, 2),
            "scheduled": len(scheduled),
            "seen": int(seen)
        })

    # --- Report best results ---
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by=["seen", "slot_utilization"], ascending=[False, False])

    print("\nTop 5 Best Performing Hyperparameter Combos:")
    print(df_results.head(5).to_string(index=False))

    # Optional: save results to CSV
    df_results.to_csv("QScheduler_Hyperparameter_Results.csv", index=False)


if __name__ == '__main__':
    run_program()
    print("Complete!")
