"""
Driver_Multi_PatientVolume_SeenVsUnseen.py

Author: Guy Kogan

This script evaluates how the Q-Learner performs across varying patient volumes.
It compares the Q-Learner to a heuristic scheduler by plotting bar charts of
Seen vs Unseen (No-Show) patients, with annotated no-show rates for both methods.
"""

# --- Import libraries and modules ---
import os                              # For managing output directory
import matplotlib.pyplot as plt        # For generating bar charts
from RLAppointmentScheduler import RLAppointmentScheduler  # RL scheduler that wraps the neural RL agent
from NeuralRLAgent import NeuralRLAgent  # Core neural reinforcement learning agent
from Patient_Generator import generate_patients        # Function to generate patients
from Scheduler_Receptionist import run_scheduler       # Heuristic baseline scheduler

# --- Experiment Configuration ---
PROVIDERS = 3                          # Number of available doctors
MAX_SCHEDULE_WINDOW = 27              # Max days ahead for booking
EPISODES = 1000                        # Training episodes per patient volume
SEED = 42                              # Random seed for reproducibility
PATIENT_COUNTS = [1000, 1100, 1200, 1300, 1400]  # Different volumes to test

# Best-performing QLearner hyperparameters (from prior tuning)
BEST_PARAMS = {
    "alpha": 0.3,      # Learning rate
    "gamma": 0.9,      # Discount factor
    "rar": 0.8,        # Random action rate (exploration)
    "radr": 0.99       # Decay rate of rar over time
}

# --- Create results output directory ---
RESULTS_DIR = "Multi_Run_PatientCount_Seed42_Results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# --- Main analysis function ---
def run_comparison_and_plot(patients_df, volume):
    """
    Runs both the Q-Learner and Heuristic scheduler for a given patient volume.
    Computes Seen vs Unseen counts and generates a dual bar chart.

    Args:
        patients_df (DataFrame): Patient data for the current volume
        volume (int): Total number of patients in this run
    """

    # --- Initialize and train Neural RL Agent ---
    rl_agent = NeuralRLAgent(
        num_states=1944,
        num_actions=MAX_SCHEDULE_WINDOW,
        alpha=BEST_PARAMS["alpha"],
        gamma=BEST_PARAMS["gamma"],
        rar=BEST_PARAMS["rar"],
        radr=BEST_PARAMS["radr"]
    )

    # Wrap RL Agent in RL Appointment Scheduler and train
    scheduler = RLAppointmentScheduler(rl_agent, n_providers=PROVIDERS, max_schedule_window=MAX_SCHEDULE_WINDOW)
    scheduler.train(n_episodes=EPISODES, n_patients=len(patients_df))

    # Run evaluation (no exploration)
    appts_q = scheduler.run_episode(patients_df.copy(), training=False)

    # --- Run Heuristic scheduler for the same patients ---
    appts_h = run_scheduler(patients_df.copy(), n_providers=PROVIDERS)

    # --- Compute Stats: Q-Learner ---
    seen_q = appts_q['seen'].sum()             # Number of patients who showed up
    total_q = appts_q['seen'].count()          # Total scheduled patients
    unseen_q = total_q - seen_q                # No-shows
    no_show_rate_q = round((unseen_q / total_q) * 100, 2) if total_q > 0 else 0

    # --- Compute Stats: Heuristic ---
    seen_h = appts_h['seen'].sum()
    total_h = appts_h['seen'].count()
    unseen_h = total_h - seen_h
    no_show_rate_h = round((unseen_h / total_h) * 100, 2) if total_h > 0 else 0

    # --- Generate Bar Chart ---
    fig, axs = plt.subplots(2, 1, figsize=(6, 8))  # 2 stacked charts

    # Heuristic bar chart
    axs[0].bar(["Seen", "Unseen"], [seen_h, unseen_h], color=['tab:blue', 'tab:orange'])
    axs[0].set_title(f"Heuristic - {volume} Patients\nNo-Show Rate: {no_show_rate_h:.2f}%", fontsize=10)
    axs[0].set_ylabel("Patients")
    for i, val in enumerate([seen_h, unseen_h]):
        axs[0].text(i, val + 2, str(val), ha='center', va='bottom', fontsize=9)

    # Q-Learner bar chart
    axs[1].bar(["Seen", "Unseen"], [seen_q, unseen_q], color=['tab:blue', 'tab:orange'])
    axs[1].set_title(f"Q-Learner - {volume} Patients\nNo-Show Rate: {no_show_rate_q:.2f}%", fontsize=10)
    axs[1].set_ylabel("Patients")
    for i, val in enumerate([seen_q, unseen_q]):
        axs[1].text(i, val + 2, str(val), ha='center', va='bottom', fontsize=9)

    # Save chart to results directory
    plt.tight_layout()
    filename = os.path.join(RESULTS_DIR, f"seen_vs_unseen_{volume}_patients.png")
    plt.savefig(filename)
    plt.close()


# --- Entry point ---
if __name__ == "__main__":
    # Loop over each patient volume and generate corresponding plots
    for volume in PATIENT_COUNTS:
        patients_df = generate_patients(n_patients=volume, seed=SEED)
        run_comparison_and_plot(patients_df, volume)

    print("Complete!")