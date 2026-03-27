import numpy as np
import matplotlib.pyplot as plt
import random

# --- Configuration ---
CLASS_SIZE = 129
CLASS_TOP_90 = int(CLASS_SIZE * 0.9)

WIFE_CURRENT_GPA = 3.68
WIFE_CURRENT_RANK = 9

MAX_GPA = 4.00
MIN_GPA = 2.89

# Credit hours used for weighted GPA calculations
PRIOR_CREDITS = 76
CLASSMATE_TERM_CREDITS = 12
WIFE_TERM_CREDITS = 9

NUM_SIMULATIONS = 1000


# --- GPA Calculation Functions ---
def calc_classmate_final_gpa(current_gpa):
    """Simulate a classmate's final GPA based on their current GPA."""
    swing = MAX_GPA - current_gpa
    low_end = current_gpa - swing
    term_gpa = round(random.uniform(low_end, MAX_GPA), 2)
    total_credits = PRIOR_CREDITS + CLASSMATE_TERM_CREDITS
    return round(((current_gpa * PRIOR_CREDITS) + (term_gpa * CLASSMATE_TERM_CREDITS)) / total_credits, 2)


def calc_wife_final_gpa(term_gpa):
    """Calculate wife's final GPA given her projected term GPA."""
    total_credits = PRIOR_CREDITS + WIFE_TERM_CREDITS
    return round(((WIFE_CURRENT_GPA * PRIOR_CREDITS) + (term_gpa * WIFE_TERM_CREDITS)) / total_credits, 2)


# --- Simulation ---
vectorized_classmate_gpa = np.vectorize(calc_classmate_final_gpa)
possible_grades = [MAX_GPA, 3.67, 3.33, 3.00]
final_rank_list = []

for _ in range(NUM_SIMULATIONS):
    # Build the class GPAs (excluding wife)
    above_wife = [round(random.uniform(WIFE_CURRENT_GPA, MAX_GPA), 2) for _ in range(1, WIFE_CURRENT_RANK)]
    below_wife = [round(random.uniform(MIN_GPA, WIFE_CURRENT_GPA), 2) for _ in range(WIFE_CURRENT_RANK + 1, CLASS_TOP_90 + 1)]
    classmates = np.sort(np.concatenate((above_wife, below_wife)))

    # Simulate each classmate's final GPA
    final_classmate_gpas = list(vectorized_classmate_gpa(classmates))

    # Estimate wife's final term GPA via random sampling
    sampled_term_gpas = [np.average(np.random.choice(possible_grades, size=3, replace=True)) for _ in range(NUM_SIMULATIONS)]
    wife_term_gpa = np.average(sampled_term_gpas)
    wife_final_gpa = calc_wife_final_gpa(wife_term_gpa)

    # Determine wife's final rank
    final_classmate_gpas.append(wife_final_gpa)
    all_gpas_sorted = np.sort(np.array(final_classmate_gpas))[::-1]
    wife_rank = np.where(all_gpas_sorted == wife_final_gpa)[0][0]
    final_rank_list.append(wife_rank)


# --- Results ---
avg_rank = np.average(final_rank_list)
print(f"Average predicted rank: {avg_rank:.2f}")

plt.hist(final_rank_list)
plt.axvline(x=12, color='r', linestyle='--', linewidth=2)
plt.xlabel("Class Rank")
plt.ylabel("Frequency")
plt.title("Simulated Final Class Rank Distribution")
plt.savefig("rank_distribution.png", dpi=150)
plt.show()
