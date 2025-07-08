"""
Driver_Multi_PatientVolume_SeenVsUnseen.py

Author: Guy Kogan

This script evaluates how the Q-Learner performs across different patient volumes
by comparing it to a heuristic scheduler. It generates side-by-side bar charts
of Seen vs Unseen patients for each volume and annotates the no-show rate.
"""

import os
import matplotlib.pyplot as plt
from QScheduler import QScheduler
from QLearner import QLearner
from Patient_Generator import generate_patients
from Scheduler_Receptionist import run_scheduler

# --- Configuration ---
PROVIDERS = 3
MAX_SCHEDULE_WINDOW = 27
EPISODES = 1000
SEED = 42
PATIENT_COUNTS = [1000, 1100, 1200, 1300, 1400]

BEST_PARAMS = {
    "alpha": 0.3,
    "gamma": 0.9,
    "rar": 0.8,
    "radr": 0.99
}

RESULTS_DIR = "Multi_Run_PatientCount_Seed42_Results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# --- Functions ---
def run_comparison_and_plot(patients_df, volume):
    """
    Run QScheduler and Heuristic comparison for a given patient volume.
    Generate and save a 'Seen vs Unseen' subplot bar chart.

    Args:
        patients_df (DataFrame): Generated patients
        volume (int): Number of patients
    """
    # --- Run Q-Learner ---
    qlearner = QLearner(
        num_states=1944,
        num_actions=MAX_SCHEDULE_WINDOW,
        alpha=BEST_PARAMS["alpha"],
        gamma=BEST_PARAMS["gamma"],
        rar=BEST_PARAMS["rar"],
        radr=BEST_PARAMS["radr"]
    )
    scheduler = QScheduler(qlearner, n_providers=PROVIDERS, max_schedule_window=MAX_SCHEDULE_WINDOW)
    scheduler.train(n_episodes=EPISODES, n_patients=len(patients_df))
    appts_q = scheduler.run_episode(patients_df.copy(), training=False)

    # --- Run Heuristic ---
    appts_h = run_scheduler(patients_df.copy(), n_providers=PROVIDERS)

    # --- Stats ---
    seen_q = appts_q['seen'].sum()
    total_q = appts_q['seen'].count()
    unseen_q = total_q - seen_q
    no_show_rate_q = round((unseen_q / total_q) * 100, 2)

    seen_h = appts_h['seen'].sum()
    total_h = appts_h['seen'].count()
    unseen_h = total_h - seen_h
    no_show_rate_h = round((unseen_h / total_h) * 100, 2)

    # --- Plot ---
    fig, axs = plt.subplots(2, 1, figsize=(6, 8))

    axs[0].bar(["Seen", "Unseen"], [seen_h, unseen_h], color=['tab:blue', 'tab:orange'])
    axs[0].set_title(f"Heuristic - {volume} Patients\nNo-Show Rate: {no_show_rate_h:.2f}%", fontsize=10)
    axs[0].set_ylabel("Patients")
    for i, val in enumerate([seen_h, unseen_h]):
        axs[0].text(i, val + 2, str(val), ha='center', va='bottom', fontsize=9)

    axs[1].bar(["Seen", "Unseen"], [seen_q, unseen_q], color=['tab:blue', 'tab:orange'])
    axs[1].set_title(f"Q-Learner - {volume} Patients\nNo-Show Rate: {no_show_rate_q:.2f}%", fontsize=10)
    axs[1].set_ylabel("Patients")
    for i, val in enumerate([seen_q, unseen_q]):
        axs[1].text(i, val + 2, str(val), ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    filename = os.path.join(RESULTS_DIR, f"seen_vs_unseen_{volume}_patients.png")
    plt.savefig(filename)
    plt.close()


if __name__ == "__main__":
    for volume in PATIENT_COUNTS:
        patients_df = generate_patients(n_patients=volume, seed=SEED)
        run_comparison_and_plot(patients_df, volume)
    print("Complete!")
