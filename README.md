
# Reinforcement Learning vs Rule-Based Patient Scheduler

## Overview

This project simulates a healthcare scheduling system for 1000 patients over about a month (~28 days).
It compares two approaches for scheduling appointments with 3 providers:

- **Receptionist Scheduler**: A rule-based scheduler that prioritizes urgency and can bump lower-priority patients.
- **Q-Learning Scheduler**: A reinforcement learning agent that learns to optimize appointments over time.

Patients vary in urgency, appointment preferences, and likelihood to no-show. The system aims to minimize no-shows and delays while maximizing provider utilization.

---

## Components

| File                         | Description                                                                                                |
|------------------------------|------------------------------------------------------------------------------------------------------------|
| `QLearner.py`               | Implements tabular Q-learning with optional Dyna-Q simulation.                                             |
| `QScheduler.py`             | Wraps QLearner to simulate patient scheduling using learned policies.                                      |
| `Scheduler_Receptionist.py`| A rule-based first-come-first-serve scheduler with urgency bumping.                                        |
| `Patient_Generator.py`     | Creates a synthetic list of patients with randomized urgency, flexibility, and request dates.              |
| `Driver.py`                | Runs and compares both schedulers on a fixed dataset of 1000 patients about a month.                       |
| `Driver_Hyperparameter_Sweep.py` | Performs a full grid search over learning parameters to find the best-performing Q-learning configuration. |
| `Driver_Multi_Run_PatientVolume.py` | Runs a stress test across varying patient volumes (1000 to 1400), comparing seen vs unseen patient counts using both schedulers. Results are saved into structured subplots and output folders. |

---

## Simulation Rules

- **Providers**: 3 providers available daily from 8:00 AM to 5:00 PM (30-minute slots).
- **Time Slots**: 18 per provider × 3 = 54 slots per day.
- **Urgency Levels**:
  - Urgency 1 (High): 30 minutes
  - Urgency 2 (Medium): 60 minutes
  - Urgency 3 (Low): 90 minutes
- **Preferred Day / Flexibility**: Each patient has a preferred appointment window after request day.
- **No-Show Risk**:
  - Base: 10%
  - +5% for every day beyond preferred day
- **Receptionist Logic**:
  - Assigns slots in order of urgency and availability.
  - If a high-priority patient calls late, the system bumps the most recent low-priority patient.
- **RL Scheduler (QScheduler)**:
  - Uses Q-learning to balance patient urgency, wait time, slot utilization, and no-shows.

---

## Technical Details

### QScheduler State Features

State is a combination of:
- Urgency (3 bins)
- Preferred day bin (9 bins)
- Schedule load (6 bins)
- Flexibility (3 bins)
- Patient volume (4 bins)

**Total states**: 3 × 9 × 6 × 3 × 4 = 1944

### QLearner Hyperparameters

- `alpha`: Learning rate. Controls how much new rewards overwrite past ones.
- `gamma`: Discount factor. Controls importance of future rewards.
- `rar`: Random action rate. Higher = more exploration.
- `radr`: Decay rate of `rar`. Slows exploration over time.
- `dyna`: Number of Dyna-Q hallucinated updates per step (not used in this implementation).

### Reward Function

- **+7** if patient shows up
- **–2.5** if patient no-shows
- **–0.25 × days waited beyond preferred**
- **+bonus** for helping fill the schedule (slot utilization)
- **–1** if urgency 3 patient is seen too early
- **–10** penalty if no appointment is found

### Training Logic

- Each training run simulates 1000 patients over about a month (~28 days).
- Convergence is detected if Q-table remains stable for 25 iterations.
- Full hyperparameter sweep across 1331 (11 × 11 × 11) combinations took ~8 hours to run.

---

## Installation

Ensure Python 3.7+ is installed.

Install required libraries:

```bash
pip install numpy pandas matplotlib
```

---

## Running the Simulation

### Option 1: Compare Receptionist vs Q-Learning

```bash
python Driver.py
```

- Trains a Q-learning scheduler on 1000 patients
- Compares performance with the receptionist approach
- Plots wait times, delay, no-show rates, utilization
- When you run the simulation, a file named Generated_Patients.csv is automatically created. This file contains the synthetic patient data used in the simulation


### Option 2: Hyperparameter Sweep

```bash
python Driver_Hyperparameter_Sweep.py
```

- Tests all alpha, gamma, rar combinations
- Logs performance in `QScheduler_Hyperparameter_Results.csv`
- Displays top 5 configurations

### Option 3: Varying Patient Volumes (Seen vs Unseen Comparison)

```bash
python Driver_Multi_Run_PatientVolume.py
```
- Runs both schedulers (Q-Learner and receptionist) across patient counts of 1000, 1100, 1200, 1300, and 1400

- Generates subplot graphs comparing "Seen" vs "Unseen" patients for each volume

- Includes no-show rate annotations on each graph

- Saves results to Multi_Run_PatientCount_Seed_Results/

- Useful for evaluating how each scheduler generalizes across different workload sizes




---

## Interpreting Results

Each simulation reports:

- **Seen**: Patients that attended their appointment
- **No-Show Rate**: Missed appointments over total scheduled
- **Utilization**: % of available provider time booked
- **Average Wait Time**: Time from request to scheduled date
- **Delay Beyond Preferred**: Days after desired date
- **Unscheduled**: Patients who never got a slot

---


## Generated Graphs

Each run generates visual performance comparisons between the **Receptionist** and **Q-Learner** schedulers. The following graphs are saved in their respective folders based on the run type:

### Graph Types:

1. **Wait Time Distribution**
   - Compares how long patients waited to be seen (from request day).
   - Top plot: Heuristic scheduler
   - Bottom plot: Q-learning scheduler

2. **Delay Beyond Preferred Window**
   - Shows how many days after a patient’s preferred date they were scheduled.
   - Useful for measuring satisfaction or service delays.

3. **Seen vs No-Show**
   - Bar graph split into "Seen" and "Not Seen".
   - Includes exact counts and **annotated no-show rate** on each graph.

4. **Unscheduled Patients and Slot Utilization**
   - First subplot: Total number of patients who never got an appointment.
   - Second subplot: Percentage of available doctor time filled.

### Folder Structure for Graphs:

- `Main_Single_Run_1000Patient_42seed_Results/`  
  Graphs from the standard 1000-patient simulation (`Driver.py`)

- `Multi_Run_PatientCount_Seed_Results/`  
  Bar charts for seen/unseen across patient volumes (1000–1400) from `Driver_Multi_Run_PatientVolume.py`

Each image file uses a consistent name format like:
- `wait_time_distribution.png`
- `delay_beyond_preferred_window.png`
- `seen_vs_no_show.png`
- `unscheduled_and_utilization.png`


## Example Output

```
--- Heuristic Summary ---
Total Patients: 1000
Scheduled: 979
Seen: 494
No-Show Rate: 49.54%
Avg Wait Time: 11.73 days
Avg Delay Beyond Preferred: 7.91
Slot Utilization Rate: 98.35%
Total Days Used: 27
Max Day: 26 (~3.71 weeks)

--- Q-Learner Summary ---
Total Patients: 1000
Scheduled: 876
Seen: 626
No-Show Rate: 28.54%
Avg Wait Time: 9.12 days
Avg Delay Beyond Preferred: 5.61
Slot Utilization Rate: 74.36%
Total Days Used: 27
Max Day: 26 (~3.71 weeks)
```

**Top 5 Hyperparameter Combos** (from 8-hour sweep):

| alpha | gamma | rar | No-Show Rate | Utilization | Seen |
|-------|--------|-----|----------------|--------------|------|
| 0.3   | 0.9    | 0.8 | **28.54%**     | 74.36%       | 626  |
| 1.0   | 0.9    | 1.0 | 32.21%         | 76.82%       | 623  |
| 0.9   | 0.7    | 0.1 | 36.02%         | 77.78%       | 620  |
| 0.2   | 0.6    | 0.6 | 34.96%         | 80.84%       | 612  |
| 0.1   | 0.8    | 0.5 | **27.03%**     | **87.54%**    | 610  |

---

## Contact

Author: **Guy Kogan**  
Use, modify, and share for educational or research purposes.
