"""
Driver.py

Author: Guy Kogan

This script runs the patient scheduling simulation using both a heuristic scheduler
imitating a receptionist that books people first come basis unless their priority 3
then she un-books the most recent low priority person to swap that same day, also each persons
chance to no-show is 10% unless it goes over their desired time to see one of the three doctors
then it increases by 5% each day. priority 1 patient is booked for 30 minutes, priority 2
60 minutes, and priority 3 for 90 minutes on a hospital that works 8:00AM to 5:00PM.
and a reinforcement learning Q-Learner. It compares outcomes including wait times,
no-show rates, slot utilization, and scheduling efficiency. Results are summarized
and visualized through histograms.
"""

from Patient_Generator import generate_patients
from Scheduler_Receptionist import run_scheduler
from QScheduler import QScheduler
from QLearner import QLearner
import os

config = {
    "providers": 3,
    "max_schedule_window": 27,
    "seed": 42,
    "num_patients": 1000,
    "num_episodes": 200
}


def run_program():
    """
    Main driver function that runs both the heuristic and Q-learning scheduler.
    It compares performance based on appointment efficiency and generates summary
    statistics and visual plots.
    """
    output_dir = "Main_Single_Run_Patient1000_Seed42_Results"
    os.makedirs(output_dir, exist_ok=True)

    # Extract from config
    providers = config["providers"]
    seed = config["seed"]
    max_schedule_window = config["max_schedule_window"]
    num_patients = config["num_patients"]
    num_episodes = config["num_episodes"]

    # --- Generate Patients & Run Heuristic Scheduler ---
    patients_df = generate_patients(seed=seed, n_patients=num_patients)
    appts_heuristic = run_scheduler(patients_df, n_providers=providers)

    # --- Initialize Q-Learner and Train ---
    qlearner = QLearner(num_states=1944, num_actions=max_schedule_window, alpha=0.3, gamma=0.9, rar=0.8, radr=0.99)
    qs = QScheduler(qlearner, n_providers=providers, max_schedule_window=max_schedule_window)
    qs.train(n_episodes=num_episodes, n_patients=num_patients)
    appts_qlearner = qs.run_episode(patients_df, training=False)

    # --- Compute Performance Metrics ---
    def compute_stats(df):
        """
        Computes summary statistics for appointment outcomes.

        Parameters:
            df (pandas.DataFrame): Appointment dataset

        Returns:
            dict: Summary metrics (wait time, no-show rate, utilization, etc.)
        """
        scheduled = df.dropna(subset=['scheduled_day'])
        unscheduled = df[df['scheduled_day'].isna()]
        seen = scheduled['seen'].sum()
        total = len(df)

        # Utilization = booked time / total possible time
        utilization = scheduled['appointment_length_min'].sum() / (scheduled['scheduled_day'].nunique() * providers
                                                                   * 540) * 100

        return {
            "Total Patients": total,
            "Scheduled": len(scheduled),
            "Unscheduled": len(unscheduled),
            "Seen": seen,
            "No-Show Rate": round((1 - seen / len(scheduled)) * 100, 2),
            "Avg Wait Time": round(scheduled['wait_time'].mean(), 2),
            "Avg Delay Beyond Preferred": round(scheduled['delay_beyond_preference'].mean(), 2),
            "Slot Utilization Rate": f"{utilization:.2f}%",
            "Total Days Used": scheduled['scheduled_day'].nunique(),
            "Max Day": f"{scheduled['scheduled_day'].max()} (~{round(scheduled['scheduled_day'].max() / 7, 2)} weeks)"
        }

    stats_heur = compute_stats(appts_heuristic)
    stats_q = compute_stats(appts_qlearner)

    # --- Print Summary Tables ---
    print("\n--- Heuristic Summary ---")
    for k, v in stats_heur.items():
        print(f"{k}: {v}")

    print("\n--- Q-Learner Summary ---")
    for k, v in stats_q.items():
        print(f"{k}: {v}")

    # --- Plot Results ---
    def plot_comparison(heur_df, q_df, column, title, ylabel):
        """
        Generate and save a comparison plot between heuristic and Q-learning appointment outcomes.

        Parameters:
        - heur_df (pd.DataFrame): DataFrame with heuristic scheduling results
        - q_df (pd.DataFrame): DataFrame with Q-learning scheduling results
        - column (str): The column to visualize (e.g., 'wait_time', 'seen')
        - title (str): Title for the plot
        - ylabel (str): Y-axis label for the plot
        """
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        heur_vals = heur_df.dropna(subset=['scheduled_day'])[column].dropna()
        q_vals = q_df.dropna(subset=['scheduled_day'])[column].dropna()

        if column == 'seen':
            seen_counts_heur = heur_vals.value_counts().sort_index()
            seen_counts_q = q_vals.value_counts().sort_index()

            # Heuristic bars
            axs[0].bar(
                ['Seen', 'Not Seen'],
                [seen_counts_heur.get(True, 0), seen_counts_heur.get(False, 0)],
                color=['green', 'red']
            )
            axs[0].set_title(f"Heuristic - {title}")
            axs[0].set_ylabel(ylabel)

            # Q-Learner bars
            axs[1].bar(
                ['Seen', 'Not Seen'],
                [seen_counts_q.get(True, 0), seen_counts_q.get(False, 0)],
                color=['green', 'red']
            )
            axs[1].set_title(f"Q-Learner - {title}")
            axs[1].set_xlabel("Appointment Outcome")
            axs[1].set_ylabel(ylabel)

            # Add counts on bars
            for ax, counts in zip([axs[0], axs[1]], [seen_counts_heur, seen_counts_q]):
                for i, label in enumerate(['Seen', 'Not Seen']):
                    count = counts.get(label == 'Seen', 0)
                    ax.text(i, count + 5, str(int(count)), ha='center', va='bottom')

            # No-Show rate annotations
            total_q = seen_counts_q.get(True, 0) + seen_counts_q.get(False, 0)
            total_h = seen_counts_heur.get(True, 0) + seen_counts_heur.get(False, 0)
            no_show_rate_q = (seen_counts_q.get(False, 0) / total_q) * 100 if total_q else 0
            no_show_rate_h = (seen_counts_heur.get(False, 0) / total_h) * 100 if total_h else 0

            axs[1].text(1.5, max(seen_counts_q.values) * 0.9,
                        f"No-Show Rate: {no_show_rate_q:.2f}%",
                        fontsize=12, color='black', ha='center', fontweight='bold')
            axs[0].text(1.5, max(seen_counts_heur.values) * 0.9,
                        f"No-Show Rate: {no_show_rate_h:.2f}%",
                        fontsize=12, color='black', ha='center', fontweight='bold')

        else:
            # Compute averages
            heur_avg = heur_vals.mean()
            q_avg = q_vals.mean()

            # Heuristic histogram
            axs[0].hist(heur_vals, bins=20, edgecolor='black', color='skyblue')
            axs[0].axvline(heur_avg, color='blue', linestyle='dotted', linewidth=2, label=f'Avg: {heur_avg:.2f}')
            axs[0].set_title(f"Heuristic - {title}")
            axs[0].set_ylabel(ylabel)
            axs[0].legend()

            for patch in axs[0].patches:
                height = patch.get_height()
                if height > 0:
                    axs[0].text(
                        patch.get_x() + patch.get_width() / 2,
                        height + 1,
                        str(int(height)),
                        ha='center'
                    )

            # Q-Learner histogram
            axs[1].hist(q_vals, bins=20, edgecolor='black', color='lightcoral')
            axs[1].axvline(q_avg, color='red', linestyle='dotted', linewidth=2, label=f'Avg: {q_avg:.2f}')
            axs[1].set_title(f"Q-Learner - {title}")
            axs[1].set_xlabel("Days")
            axs[1].set_ylabel(ylabel)
            axs[1].legend()

            for patch in axs[1].patches:
                height = patch.get_height()
                if height > 0:
                    axs[1].text(
                        patch.get_x() + patch.get_width() / 2,
                        height + 1,
                        str(int(height)),
                        ha='center'
                    )

        fig.suptitle(title)
        plt.tight_layout()
        filename = title.lower().replace(" ", "_") + ".png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

    def plot_unscheduled_and_utilization(heur, q):
        """
        Plots comparison of Unscheduled Patients and Slot Utilization Rate
        between Heuristic and Q-Learner schedulers.
        """
        import matplotlib.pyplot as plt

        labels = ['Heuristic', 'Q-Learner']
        unscheduled = [stats_heur['Unscheduled'], q['Unscheduled']]
        utilization = [
            float(heur['Slot Utilization Rate'].strip('%')),
            float(q['Slot Utilization Rate'].strip('%'))
        ]

        fig, axs = plt.subplots(2, 1, figsize=(8, 6))

        # Plot Unscheduled Patients
        axs[0].bar(labels, unscheduled, color=['skyblue', 'lightcoral'])
        axs[0].set_title("Unscheduled Patients")
        axs[0].set_ylabel("Number of Patients")
        for i, val in enumerate(unscheduled):
            axs[0].text(i, val + 2, str(val), ha='center', va='bottom')

        # Plot Slot Utilization
        axs[1].bar(labels, utilization, color=['skyblue', 'lightcoral'])
        axs[1].set_title("Slot Utilization Rate")
        axs[1].set_ylabel("Utilization (%)")
        axs[1].set_ylim(0, 100)
        for i, val in enumerate(utilization):
            axs[1].text(i, val + 2, f"{val:.2f}%", ha='center', va='bottom')

        fig.suptitle("Unscheduled Patients and Slot Utilization")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "unscheduled_and_utilization.png"))
        plt.close()

    # Run plots for key metrics
    plot_comparison(appts_heuristic, appts_qlearner, 'wait_time', 'Wait Time Distribution', 'Number of Patients')
    plot_comparison(appts_heuristic, appts_qlearner, 'delay_beyond_preference', 'Delay Beyond Preferred Window',
                    'Number of Patients')
    plot_comparison(appts_heuristic, appts_qlearner, 'seen', 'Seen vs No-Show', 'Number of Patients')
    plot_unscheduled_and_utilization(stats_heur, stats_q)


if __name__ == '__main__':
    run_program()
    print("Complete!")
