"""
===============================================================================
PART 1   Probability tables                               AIMA 4e §12.2 - 12.3
Questions Q1, Q2 (16 points)

YOUR TODO LIST FOR THIS PART (do them in order)
    [x] Task 1.1   write normalize()                       Q1    6 points
    [x] Task 1.2   write conditional()                     Q2   10 points
    [x] Task 1.3   run this file:      python part1_tables.py
                   check your points:  python autograder.py -p 1      (goal: 16/16)

HOW TO FIND YOUR WORK
    Search this file for "TODO Task" (Ctrl+F or Cmd+F). Every task has a box
    that says WHAT IT DOES, gives an EXAMPLE, lists the STEPS and how to CHECK
    it. Inside each function the steps are repeated right where you type, above
    the line  raise NotImplementedError   # <-- TODO ...  that you replace.
    Read the NOTES below first: they explain everything the tasks need.
===============================================================================

NOTES
-----
Pac-Man has a ghost detector. Before we build it as a Bayes net (Part 2), here
is the brute-force version: a FULL JOINT TABLE that lists every combination of
three yes/no variables and how often it happened in 1,000 logged moves.

    Ghost      a ghost is within 2 steps
    Ear        Pac-Man heard a rattle
    Whiskers   Pac-Man's whiskers felt a rattle

    Ghost  Ear    Whiskers   P
    True   True   True       0.06
    True   True   False      0.02
    True   False  True       0.01
    True   False  False      0.01
    False  True   True       0.01
    False  True   False      0.08
    False  False  True       0.01
    False  False  False      0.80

In Python the table is a dict from a tuple of values to a probability, plus a
list saying which variable each position of the tuple belongs to:

    VARIABLES = ["Ghost", "Ear", "Whiskers"]
    JOINT[(True, True, False)]   ->  0.02      (Ghost = True, Ear = True, Whiskers = False)

The rules you need (lecture slides 5 to 7):

    Marginalize   add up the rows you do not care about
                  P(Ghost = True) = 0.06 + 0.02 + 0.01 + 0.01 = 0.10
    Condition     keep only the rows that match what you know, then rescale
                  P(Ghost | Ear = True): keep the 4 rows with Ear = True
                     Ghost True:  0.06 + 0.02 = 0.08
                     Ghost False: 0.01 + 0.08 = 0.09
                  rescale: 0.08 / 0.17 = 0.47  and  0.09 / 0.17 = 0.53
    Normalize     divide every number by their total so they add up to 1
                  (written with the Greek letter α, alpha, in the lecture)

WHY THIS MATTERS IN AI
    Every agent that works with uncertainty asks the same kind of question:
    P(something I cannot see | what I did see). A spam filter asks P(spam |
    the words in the email), a doctor's assistant asks P(disease | symptoms), a
    self-driving car asks P(pedestrian | camera pixels), and Pac-Man asks
    P(ghost nearby | sensor readings). Answering that question is called
    INFERENCE, and conditional() below does it in its simplest form.

    The good news: with a full joint table you can answer ANY such question,
    with the same three steps (keep, add up, normalize). Everything else in this
    project (enumeration, variable elimination, Pac-Man's belief map) is a
    smarter way to get the same answer.

    The bad news: the table has 2^n rows for n yes/no variables. 3 variables
    need 8 rows, 30 variables over a billion, and a medical system with a few
    hundred diseases and symptoms needs more rows than there are atoms in the
    universe. Worse, every row has to come from somewhere: this table was
    filled in by COUNTING 1,000 logged moves (0.06 means 60 of the 1,000 moves).
    Learning numbers by counting data is how probabilistic models learn
    (textbook Chapter 20), but 1,000 moves can never fill a billion rows. That
    is the problem Bayes nets solve in Part 2.

WHAT YOU WILL SEE
    The terminal prints the table and what each combination of readings says
    about the ghost. Parts 1 to 3 run in the terminal; the game window starts
    in Part 4.
"""
from pacman import run

VARIABLES = ["Ghost", "Ear", "Whiskers"]
JOINT = {
    (True, True, True): 0.06,   (True, True, False): 0.02,
    (True, False, True): 0.01,  (True, False, False): 0.01,
    (False, True, True): 0.01,  (False, True, False): 0.08,
    (False, False, True): 0.01, (False, False, False): 0.80,
}


# =============================================================================
# TODO Task 1.1   normalize(dist)                                  Q1, 6 points
# =============================================================================
# WHAT IT DOES
#   Rescales the numbers in a dict so they add up to 1 (the α in the lecture).
#
# EXAMPLE
#   normalize({"a": 1, "b": 3})               ->  {"a": 0.25, "b": 0.75}
#   normalize({True: 0.08, False: 0.09})      ->  {True: 0.4706..., False: 0.5294...}
#
# STEPS (also written inside the function)
#   1. Add up all the values in dist.
#   2. Make a NEW dict with the same keys, each value divided by that total.
#   3. Return the new dict. Do not change dist itself.
#
# CHECK IT
#   python autograder.py -q q1
#
# WHY IT MATTERS
#   You will call normalize in every part from now on. It lets you skip the hard
#   part of Bayes' rule: instead of computing P(evidence), you compute numbers
#   that are only PROPORTIONAL to the answer and rescale them at the end. The
#   same last step turns a neural network's raw scores into probabilities (it is
#   called softmax there), including in the language models behind ChatGPT.
# =============================================================================
def normalize(dist):
    # TODO Task 1.1  Steps:
    #   1. total = the sum of all values in dist           (hint: sum(dist.values()))
    #   2. build a NEW dict: same keys, each value / total (hint: {k: ... for k, v in dist.items()})
    #   3. return the new dict
    total = sum(dist.values())
    return {key: value / total for key, value in dist.items()}


# =============================================================================
# TODO Task 1.2   conditional(variables, joint, query, evidence)   Q2, 10 points
# =============================================================================
# WHAT IT DOES
#   Answers P(query | evidence) from a full joint table: keep the rows that match
#   the evidence, add them up per value of the query variable, then normalize.
#
# EXAMPLE
#   conditional(VARIABLES, JOINT, "Ghost", {"Ear": True})
#       ->  {True: 0.4706..., False: 0.5294...}          = P(Ghost | Ear = True)
#   conditional(VARIABLES, JOINT, "Ghost", {})
#       ->  {True: 0.1, False: 0.9}                       = P(Ghost)
#
# THE INPUTS
#   variables  the names of the positions in each row tuple, e.g. ["Ghost", "Ear", "Whiskers"]
#   joint      {row tuple: probability}, e.g. JOINT above
#   query      the variable you want the distribution of, e.g. "Ghost"
#   evidence   {variable: value} that you know, e.g. {"Ear": True}
#
# STEPS (also written inside the function)
#   1. Find where the query variable sits in a row:  q = variables.index(query)
#   2. Make an empty dict for the totals.
#   3. Loop over every row and its probability:  for row, p in joint.items():
#   4.   Skip the row if it disagrees with ANY piece of evidence. The value of
#        variable var in this row is  row[variables.index(var)].
#   5.   Otherwise add p to the total for this row's query value, row[q].
#        (The first time a value is seen its total starts at 0.)
#   6. Return the totals, normalized (call your normalize()).
#   Values are not always True/False: your code must also work for a table whose
#   values are strings like "hot"/"cold", so do not write True or False anywhere.
#
# CHECK IT
#   python autograder.py -q q2
#
# WHY IT MATTERS
#   This short function is inference: it answers any question about Pac-Man's
#   world from evidence. The rest of the project never changes WHAT is computed,
#   only HOW: Part 3 gets the same answers without building the full table, and
#   Part 4 does it for every square of the maze after every move.
# =============================================================================
def conditional(variables, joint, query, evidence):
    # TODO Task 1.2  Steps:
    #   1. q = variables.index(query)
    #   2. totals = {}
    #   3. for row, p in joint.items():
    #   4.     if the row disagrees with any (var, value) in evidence.items(): skip it (continue)
    #          (the row's value for var is row[variables.index(var)])
    #   5.     totals[row[q]] = totals.get(row[q], 0.0) + p
    #   6. return normalize(totals)
    q = variables.index(query)
    totals = {}
    for row, p in joint.items():
        # Keep the row only if it agrees with every piece of evidence.
        if any(row[variables.index(var)] != value for var, value in evidence.items()):
            continue
        # Add it to the total for this row's value of the query variable (marginalizing the rest).
        totals[row[q]] = totals.get(row[q], 0.0) + p
    return normalize(totals)


# =============================================================================
# Demo (you do not need to change anything below)
# TODO Task 1.3: run this file (python part1_tables.py), then python autograder.py -p 1
# =============================================================================
def main():
    print("Pac-Man's logged ghost-detector table (1,000 moves):\n")
    print("  Ghost  Ear    Whiskers   P")
    for row, p in JOINT.items():
        print("  " + "".join(f"{str(v):<7}" for v in row) + f"   {p:.2f}")
    print(f"\n  normalize: the table adds up to {sum(normalize(JOINT).values()):.2f}\n")
    cases = [({}, "no readings yet"),
             ({"Ear": True}, "Ear heard a rattle"),
             ({"Whiskers": True}, "Whiskers felt a rattle"),
             ({"Ear": True, "Whiskers": True}, "both sensors fired"),
             ({"Ear": True, "Whiskers": False}, "Ear only"),
             ({"Ear": False, "Whiskers": False}, "neither sensor fired")]
    print("  What Pac-Man knows                  P(Ghost within 2 steps)")
    for evidence, words in cases:
        p = conditional(VARIABLES, JOINT, "Ghost", evidence)[True]
        print(f"  {words:<35} {p:6.1%}")
    print("\n  Every line is the same two moves: keep the rows that match, then normalize.")

    print("\nWhat to notice")
    print("  - Evidence moves belief both ways: one rattle raises the chance of a ghost from 10% to")
    print("    about 47%, two agreeing sensors push it higher, and silence pushes it close to 0.")
    print("    Hearing NOTHING is evidence too. A good agent uses both.")
    print("  - Whiskers miss rattles more often than the Ear, yet a Whiskers rattle is MORE")
    print("    convincing. Why? Look at how often each sensor fires when there is NO ghost.")
    print("    (You will measure this properly in Part 4.)")
    print("  - The table needs one row per combination of values. It grows fast:")
    for n in (3, 10, 20, 30, 100):
        print(f"      {n:>3} yes/no variables: {2 ** n:>41,} rows")
    print("    Part 2 shows how a Bayes net stores the same knowledge in a few small tables.")
    print("\nNext: python autograder.py -p 1     then open part2_network.py")


if __name__ == "__main__":
    run(main)
