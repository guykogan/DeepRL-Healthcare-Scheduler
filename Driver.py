"""
Driver.py

Author: Guy Kogan

This script runs the patient scheduling simulation using both:
- a heuristic scheduler that imitates a human receptionist, and
- a Q-learning reinforcement learner.

It compares outcomes including wait times, no-show rates, slot utilization,
and scheduling efficiency. Results are summarized and visualized through histograms.
"""

# --- Import necessary modules and scheduler components ---
import os  # For creating output directories

from NeuralRLAgent import NeuralRLAgent  # The neural reinforcement learning agent class
from Patient_Generator import generate_patients  # Generates synthetic patient data
from RLAppointmentScheduler import RLAppointmentScheduler  # Scheduling system driven by RL
from Scheduler_Receptionist import run_scheduler  # Runs the heuristic scheduling logic

# --- Define simulation configuration ---
config = {
    "providers": 3,  # Number of doctors available
    "max_schedule_window": 27,  # Maximum days in advance a patient can be scheduled
    "seed": 42,  # Seed for reproducibility
    "num_patients": 1000,  # Number of patients to generate
    "num_episodes": 500,  # Number of training episodes for Q-learning (neural networks need more)
}


def run_program():
    """
    Main driver function that:
    - generates patients,
    - runs both heuristic and Q-learning schedulers,
    - evaluates performance,
    - visualizes results with plots.
    """
    # --- Set up results directory ---
    output_dir = "Main_Single_Run_Patient1000_Seed42_Results"
    os.makedirs(output_dir, exist_ok=True)

    # --- Unpack config variables ---
    providers = config["providers"]
    seed = config["seed"]
    max_schedule_window = config["max_schedule_window"]
    num_patients = config["num_patients"]
    num_episodes = config["num_episodes"]

    # --- Generate patient dataset ---
    patients_df = generate_patients(seed=seed, n_patients=num_patients)

    # --- Run Heuristic Scheduling ---
    appts_heuristic = run_scheduler(patients_df, n_providers=providers)

    # --- Set up Neural RL Agent and RL Appointment Scheduler ---
    rl_agent = NeuralRLAgent(
        num_states=1944,  # Based on discretized feature space
        num_actions=max_schedule_window,  # One action for each possible scheduling day
        alpha=0.5,  # Learning rate (increased for faster learning)
        gamma=0.9,  # Discount factor
        rar=0.8,  # Random action rate (exploration)
        radr=0.9995,  # Rate at which rar decays (slower for neural networks)
        target_update_interval=100,  # Update target network more frequently
        batch_size=32,  # Smaller batch for faster learning
    )
    rl_scheduler = RLAppointmentScheduler(
        rl_agent, n_providers=providers, max_schedule_window=max_schedule_window
    )

    # --- Train RL Agent across multiple episodes ---
    rl_scheduler.train(n_episodes=num_episodes, n_patients=num_patients)

    # --- Use trained policy to schedule patients (evaluation mode) ---
    appts_qlearner = rl_scheduler.run_episode(patients_df, training=False)

    # --- Define function to compute summary stats ---
    def compute_stats(df):
        """
        Calculates stats from a DataFrame of scheduled appointments.

        Parameters:
            df (pandas.DataFrame): The scheduling output

        Returns:
            dict: Summary metrics such as utilization, wait time, no-show rate, etc.
        """
        scheduled = df.dropna(subset=["scheduled_day"])  # Appointments that were scheduled
        unscheduled = df[df["scheduled_day"].isna()]  # Patients who were not scheduled
        seen = scheduled["seen"].sum()  # Patients who showed up
        total = len(df)  # Total number of patients

        # Slot utilization = total time booked / total possible time (per provider, per day)
        utilization = (
            scheduled["appointment_length_min"].sum()
            / (scheduled["scheduled_day"].nunique() * providers * 540)
            * 100
        )  # 540 = 9 hours/day * 60 min

        return {
            "Total Patients": total,
            "Scheduled": len(scheduled),
            "Unscheduled": len(unscheduled),
            "Seen": seen,
            "No-Show Rate": round((1 - seen / len(scheduled)) * 100, 2),
            "Avg Wait Time": round(scheduled["wait_time"].mean(), 2),
            "Avg Delay Beyond Preferred": round(scheduled["delay_beyond_preference"].mean(), 2),
            "Slot Utilization Rate": f"{utilization:.2f}%",
            "Total Days Used": scheduled["scheduled_day"].nunique(),
            "Max Day": f"{scheduled['scheduled_day'].max()} (~{round(scheduled['scheduled_day'].max() / 7, 2)} weeks)",
        }

    # --- Compute stats for both schedulers ---
    stats_heur = compute_stats(appts_heuristic)
    stats_q = compute_stats(appts_qlearner)

    # --- Print results to console ---
    print("\n--- Heuristic Summary ---")
    for k, v in stats_heur.items():
        print(f"{k}: {v}")

    print("\n--- Q-Learner Summary ---")
    for k, v in stats_q.items():
        print(f"{k}: {v}")

    # --- Plotting function for key comparison metrics ---
    def plot_comparison(heur_df, q_df, column, title, ylabel):
        """
        Creates comparison plots between heuristic and Q-learning results.

        Parameters:
        - heur_df, q_df: DataFrames with results
        - column: Which column to plot (e.g., 'wait_time')
        - title: Plot title
        - ylabel: Y-axis label
        """
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        heur_vals = heur_df.dropna(subset=["scheduled_day"])[column].dropna()
        q_vals = q_df.dropna(subset=["scheduled_day"])[column].dropna()

        if column == "seen":
            # Bar chart: Seen vs Not Seen
            seen_counts_heur = heur_vals.value_counts().sort_index()
            seen_counts_q = q_vals.value_counts().sort_index()

            # Heuristic bars
            axs[0].bar(
                ["Seen", "Not Seen"],
                [seen_counts_heur.get(True, 0), seen_counts_heur.get(False, 0)],
                color=["green", "red"],
            )
            axs[0].set_title(f"Heuristic - {title}")
            axs[0].set_ylabel(ylabel)

            # Q-Learner bars
            axs[1].bar(
                ["Seen", "Not Seen"],
                [seen_counts_q.get(True, 0), seen_counts_q.get(False, 0)],
                color=["green", "red"],
            )
            axs[1].set_title(f"Q-Learner - {title}")
            axs[1].set_xlabel("Appointment Outcome")
            axs[1].set_ylabel(ylabel)

            # Annotate bar counts
            for ax, counts in zip([axs[0], axs[1]], [seen_counts_heur, seen_counts_q]):
                for i, label in enumerate(["Seen", "Not Seen"]):
                    count = counts.get(label == "Seen", 0)
                    ax.text(i, count + 5, str(int(count)), ha="center")

            # Annotate no-show rates
            total_q = seen_counts_q.get(True, 0) + seen_counts_q.get(False, 0)
            total_h = seen_counts_heur.get(True, 0) + seen_counts_heur.get(False, 0)
            no_show_rate_q = (seen_counts_q.get(False, 0) / total_q) * 100 if total_q else 0
            no_show_rate_h = (seen_counts_heur.get(False, 0) / total_h) * 100 if total_h else 0

            axs[1].text(
                1.5,
                max(seen_counts_q.values) * 0.9,
                f"No-Show Rate: {no_show_rate_q:.2f}%",
                fontsize=12,
                fontweight="bold",
                ha="center",
            )
            axs[0].text(
                1.5,
                max(seen_counts_heur.values) * 0.9,
                f"No-Show Rate: {no_show_rate_h:.2f}%",
                fontsize=12,
                fontweight="bold",
                ha="center",
            )

        else:
            # Histogram: Wait Time / Delay
            heur_avg = heur_vals.mean()
            q_avg = q_vals.mean()

            axs[0].hist(heur_vals, bins=20, color="skyblue", edgecolor="black")
            axs[0].axvline(
                heur_avg,
                color="blue",
                linestyle="dotted",
                linewidth=2,
                label=f"Avg: {heur_avg:.2f}",
            )
            axs[0].set_title(f"Heuristic - {title}")
            axs[0].set_ylabel(ylabel)
            axs[0].legend()

            axs[1].hist(q_vals, bins=20, color="lightcoral", edgecolor="black")
            axs[1].axvline(
                q_avg, color="red", linestyle="dotted", linewidth=2, label=f"Avg: {q_avg:.2f}"
            )
            axs[1].set_title(f"Q-Learner - {title}")
            axs[1].set_xlabel("Days")
            axs[1].set_ylabel(ylabel)
            axs[1].legend()

            # Annotate bar heights
            for ax in axs:
                for patch in ax.patches:
                    height = patch.get_height()
                    if height > 0:
                        ax.text(
                            patch.get_x() + patch.get_width() / 2,
                            height + 1,
                            str(int(height)),
                            ha="center",
                        )

        fig.suptitle(title)
        plt.tight_layout()
        filename = title.lower().replace(" ", "_") + ".png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

    # --- Additional Plot: Unscheduled Patients and Utilization ---
    def plot_unscheduled_and_utilization(heur, q):
        """
        Bar charts comparing unscheduled patients and utilization rate
        between Heuristic and Q-Learner methods.
        """
        import matplotlib.pyplot as plt

        labels = ["Heuristic", "Q-Learner"]
        unscheduled = [heur["Unscheduled"], q["Unscheduled"]]
        utilization = [
            float(heur["Slot Utilization Rate"].strip("%")),
            float(q["Slot Utilization Rate"].strip("%")),
        ]

        fig, axs = plt.subplots(2, 1, figsize=(8, 6))

        # Unscheduled patients bar chart
        axs[0].bar(labels, unscheduled, color=["skyblue", "lightcoral"])
        axs[0].set_title("Unscheduled Patients")
        axs[0].set_ylabel("Number of Patients")
        for i, val in enumerate(unscheduled):
            axs[0].text(i, val + 2, str(val), ha="center")

        # Utilization rate bar chart
        axs[1].bar(labels, utilization, color=["skyblue", "lightcoral"])
        axs[1].set_title("Slot Utilization Rate")
        axs[1].set_ylabel("Utilization (%)")
        axs[1].set_ylim(0, 100)
        for i, val in enumerate(utilization):
            axs[1].text(i, val + 2, f"{val:.2f}%", ha="center")

        fig.suptitle("Unscheduled Patients and Slot Utilization")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "unscheduled_and_utilization.png"))
        plt.close()

    # --- Generate all plots ---
    plot_comparison(
        appts_heuristic, appts_qlearner, "wait_time", "Wait Time Distribution", "Number of Patients"
    )
    plot_comparison(
        appts_heuristic,
        appts_qlearner,
        "delay_beyond_preference",
        "Delay Beyond Preferred Window",
        "Number of Patients",
    )
    plot_comparison(
        appts_heuristic, appts_qlearner, "seen", "Seen vs No-Show", "Number of Patients"
    )
    plot_unscheduled_and_utilization(stats_heur, stats_q)


# --- Run everything when script is executed ---
if __name__ == "__main__":
    run_program()
    print("Complete!")
