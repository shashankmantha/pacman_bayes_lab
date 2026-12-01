"""
===============================================================================
PART 2   Pac-Man's ghost detector as a Bayes net             AIMA 4e §13.1 - 13.2
Questions Q3, Q4 (23 points: 17 checked by the autograder, 6 written)

YOUR TODO LIST FOR THIS PART (do them in order)
    [ ] Task 2.1   write node_probability()                Q3   12 points
    [ ] Task 2.2   write joint_probability()               Q3   (together with 2.1)
    [ ] Task 2.3   write count_parameters()                Q4    5 points
    [ ] Task 2.4   run this file:      python part2_network.py
                   check your points:  python autograder.py -p 2      (goal: 17/17)
    [ ] Task 2.5   write your answer in ANSWER_Q4           Q4    6 points (written)

HOW TO FIND YOUR WORK
    Search this file for "TODO Task" (Ctrl+F or Cmd+F). Every task has a box
    that says WHAT IT DOES, gives an EXAMPLE, lists the STEPS and how to CHECK
    it. Inside each function the steps are repeated right where you type, above
    the line  raise NotImplementedError   # <-- TODO ...  that you replace.
    Read the NOTES below first: they explain everything the tasks need.
===============================================================================

NOTES
-----
The table in Part 1 grows as 2^n rows. A Bayes net stores the same knowledge as
one small table per variable (lecture slides 18 to 22). Pac-Man's detector:

        Ghost          Fruit             Ghost:    a ghost is within 2 steps
             \\        /                  Fruit:    a bonus fruit is bouncing nearby
              Rattle                     Rattle:   the maze walls rattle
             /      \\                    Ear:      Pac-Man hears the rattle
          Ear      Whiskers              Whiskers: Pac-Man's whiskers feel it

    P(Ghost) = 0.10                       P(Fruit) = 0.20
    P(Rattle | Ghost, Fruit):  both 0.95   ghost only 0.90   fruit only 0.30   neither 0.01
    P(Ear | Rattle):       0.90 if it rattled, 0.05 if not  (Ear sometimes imagines it)
    P(Whiskers | Rattle):  0.70 if it rattled, 0.01 if not  (Whiskers often miss it)

It is the lecture's burglar-alarm network with new names: a fruit can rattle the
walls just as an earthquake sets off the alarm.

These numbers are the network's own. They were not computed from Part 1's
logged table, and the network has a variable the log never recorded (Fruit),
so from now on you will get different answers than in Part 1 for the same
question. That is normal: they are two different MODELS of Pac-Man's world.

In Python (from pacman/network.py):

    DETECTOR["Rattle"]["parents"]              ['Ghost', 'Fruit']
    DETECTOR["Rattle"]["cpt"][(True, False)]   0.90 = P(Rattle = True | Ghost = True, Fruit = False)
    DETECTOR["Ghost"]["cpt"][()]               0.10 = P(Ghost = True)   (no parents: the key is ())

Each cpt row is the chance that the variable is TRUE. The chance of False is 1 minus it.

THE PRODUCT FORMULA (slides 23 to 25). The chance of one complete story is one
number from each table, multiplied:

    P(g, f, r, e, w) = P(g) · P(f) · P(r | g, f) · P(e | r) · P(w | r)

For example a ghost, no fruit, a rattle, Ear hears it, Whiskers miss it:

    0.10 × 0.80 × 0.90 × 0.90 × 0.30 = 0.01944

COUNTING NUMBERS (slide 22). A yes/no variable with k yes/no parents needs one
number per combination of parent values: 2^k numbers.

WHY THIS MATTERS IN AI
    This part is the central idea of the whole topic. In the 1980s Judea Pearl
    showed that a picture of "what directly affects what", plus one small table
    per variable, describes a full probability distribution exactly. This idea
    is called CONDITIONAL INDEPENDENCE: each variable only needs to know about
    its parents. It is what turned probability from a nice theory into
    something computers could use on real problems, and it earned Pearl the
    2011 Turing Award, computing's highest prize.

    - Small tables mean less to store, less to compute and, above all, less to
      LEARN. Every number has to come from experts or from data, and 10 numbers
      are far easier to get right than 31 (or a billion).
    - It scales. Real networks have hundreds or thousands of variables: the
      QMR-DT medical network links about 500 diseases to about 4,000 symptoms
      and test results. A full table for that is unthinkable; a Bayes net is not.
    - Drawing the arrows from CAUSE to EFFECT (ghost -> rattle -> ear) gives
      tables that are easy to fill in and easy to check. "How often does the Ear
      hear a real rattle?" is a question an engineer can answer by testing the
      sensor. "How often is a ghost near, given that the Whiskers felt
      something?" is not. And if a sensor is replaced, only its own small table
      changes; nothing else in the network has to be touched.
    - The network is a GENERATIVE MODEL: you can run it forward to simulate the
      world. That is exactly how the game makes Pac-Man's sensor readings in
      Part 4 (look at sample() in pacman/network.py). Part 3 runs it backward,
      from readings to the ghost. The same model does both.
    - The product formula is the chain rule of probability with the
      unnecessary parents removed. Language models such as ChatGPT also use the
      chain rule, one word at a time (guided lab, section 16).

WHAT YOU WILL SEE
    A few stories and their probabilities, a check that all 32 stories add up to
    1, how many numbers the network needs, and two independence tests.
"""
import itertools

from pacman import DETECTOR, run


# =============================================================================
# TODO Task 2.1 and Task 2.2   node_probability() and joint_probability()   Q3, 12 points
# =============================================================================
# TASK 2.1   node_probability(net, var, value, assignment)
# WHAT IT DOES
#   Returns P(var = value | the values of var's parents in `assignment`):
#   one number from one table.
# EXAMPLE
#   node_probability(DETECTOR, "Rattle", True,  {"Ghost": True, "Fruit": False})  ->  0.90
#   node_probability(DETECTOR, "Rattle", False, {"Ghost": True, "Fruit": False})  ->  0.10
#   node_probability(DETECTOR, "Ghost",  False, {})                               ->  0.90
# STEPS (also written inside the function)
#   1. Build the key: a tuple of the parents' values, in the order of
#      net[var]["parents"]. For "Rattle" that is (assignment["Ghost"], assignment["Fruit"]).
#      A variable without parents gets the empty tuple (), which is correct.
#      `assignment` may contain other variables too: use only the parents.
#   2. Look up the chance that var is True:  net[var]["cpt"][key]
#   3. Return it if value is True, and 1 minus it if value is False.
# WHY IT MATTERS
#   This is LOCAL knowledge: to know the chance of a variable you only need its
#   parents, never the whole world. That locality is what keeps Bayes nets
#   small, and it is why `assignment` may contain extra variables you ignore.
#
# TASK 2.2   joint_probability(net, assignment)
# WHAT IT DOES
#   The product formula from the notes: the chance of one complete story.
#   `assignment` gives a value for EVERY variable in net.
# EXAMPLE
#   joint_probability(DETECTOR, {"Ghost": True, "Fruit": False, "Rattle": True,
#                                "Ear": True, "Whiskers": False})  ->  0.01944
# STEPS (also written inside the function)
#   1. Start with p = 1.0
#   2. For every variable in net, multiply p by node_probability(...) for that
#      variable and its value in assignment (use your Task 2.1 function).
#   3. Return p.
# WHY IT MATTERS
#   With this one function, 10 numbers give you all 32 rows of the full joint
#   table. Anything you could ask the full table in Part 1, you can now ask the
#   network, and Part 3 does exactly that.
#
# CHECK IT
#   python autograder.py -q q3
# =============================================================================
def node_probability(net, var, value, assignment):
    # TODO Task 2.1  Steps:
    #   1. key = a tuple of assignment[parent] for each parent in net[var]["parents"]
    #      (hint: tuple(assignment[parent] for parent in net[var]["parents"]))
    key = tuple(assignment[parent] for parent in net[var]["parents"])
    #   2. p_true = net[var]["cpt"][key]
    p_true = net[var]["cpt"][key]
    #   3. return p_true if value is True, otherwise 1 - p_true
    return p_true if value is True else 1 - p_true


def joint_probability(net, assignment):
    # TODO Task 2.2  Steps:
    #   1. p = 1.0
    p = 1.0
    #   2. for var in net:  multiply p by node_probability(net, var, assignment[var], assignment)
    for var in net:
        p *= node_probability(net, var, assignment[var], assignment)
    #   3. return p
    return p


# =============================================================================
# TODO Task 2.3   count_parameters(net)                    Q4, 5 points (+6 written)
# =============================================================================
# WHAT IT DOES
#   Counts how many numbers the network stores. A yes/no variable with k yes/no
#   parents stores 2 ** k numbers.
# EXAMPLE
#   count_parameters(DETECTOR)  ->  1 + 1 + 4 + 2 + 2 = 10
# STEPS (also written inside the function)
#   1. For every variable in net, find k = the number of its parents:
#      len(net[var]["parents"])
#   2. Add up 2 ** k over all variables and return the total.
#   Use only net[var]["parents"]: the autograder also tests networks without a "cpt".
# CHECK IT
#   python autograder.py -q q4
# WHY IT MATTERS
#   The number of parameters measures how much the model has to KNOW. In
#   machine learning it is also how much the model has to LEARN from data:
#   fewer parameters need less data to estimate well. Notice that the count
#   depends only on the arrows, not on the numbers: the structure of the network
#   decides how big the model is.
# =============================================================================
def count_parameters(net):
    # TODO Task 2.3  Steps:
    #   1. for every var in net: k = len(net[var]["parents"]), and that variable needs 2 ** k numbers
    #   2. return the sum of those numbers over all variables
    return sum(2 ** len(net[var]["parents"]) for var in net)


# =============================================================================
# TODO Task 2.5   Written answer ANSWER_Q4          (6 points, graded by your instructor)
# =============================================================================
# STEPS
#   1. Run the file first:   python part2_network.py
#   2. Answer the questions below in the ANSWER_Q4 string under this box. Type
#      each answer on the empty line after its label (a) and (b).
#   3. Write 2 to 5 sentences per letter. Full credit needs the reason AND a
#      number copied from YOUR output.
#   4. Check that it counts as filled in:   python autograder.py -p 2
#      It should say:  Written answer ANSWER_Q4 ...: filled in
#
# THE QUESTIONS
# (a) The network stores 10 numbers, the full joint table 31. Every arrow that is
#     NOT drawn is a claim that saves numbers. Name two such claims in Pac-Man words
#     (for example "once you know whether the walls rattled, ...") and say which
#     table got smaller because of each one.
# (b) The demo prints P(Ear | Rattle) with and without also knowing Ghost, and
#     P(Ear) with and without knowing Ghost. Which pair is equal and which is not?
#     Explain why, using the idea of a "road" from Ghost to Ear through Rattle.
#     (Roads, and when we are open or closed: guided lab section 13, lecture
#     slide 59.)
# =============================================================================
ANSWER_Q4 = """
(a) Once the walls are rattling is known, the Ear's chance of hearing the rattle is determined only by Rattle, so Ghost and Fruit do not need separate rows in the Ear table; that missing direct-link claim keeps the Ear table at only 2 numbers instead of rows for four combinations of parents. Likewise, once Rattle is known, Whiskers no longer need separate probabilities based on Ghost or Fruit, so the Whiskers table is reduced to 2 numbers rather than 8 full-combination rows. Overall, these missing arrows contribute to the network's 10 numbers instead of the 31 independent probabilities in the full joint table.

(b) P(Ear | Rattle) = 0.900 equals P(Ear | Rattle, Ghost) = 0.900, but P(Ear) = 0.179 differs from P(Ear | Ghost) = 0.823. When Rattle is known, the road Ghost -> Rattle -> Ear is blocked: Rattle has already been observed, so Ghost adds no information about Ear. When Rattle is not known, that road is open, and learning Ghost changes the likelihood of a rattle and therefore changes P(Ear).

"""


# =============================================================================
# Demo (you do not need to change anything below)
# TODO Task 2.4: run this file (python part2_network.py), then python autograder.py -p 2
# =============================================================================
def _prob(net, query, evidence):
    """P(query | evidence) by adding up complete stories (Part 3 asks you to write this properly)."""
    names = list(net)
    num = den = 0.0
    for values in itertools.product([True, False], repeat=len(names)):
        a = dict(zip(names, values))
        if any(a[k] != v for k, v in evidence.items()):
            continue
        p = joint_probability(net, a)
        den += p
        if all(a[k] == v for k, v in query.items()):
            num += p
    return num / den


def main():
    stories = [
        ({"Ghost": True, "Fruit": False, "Rattle": True, "Ear": True, "Whiskers": False},
         "ghost, no fruit, rattle, Ear hears it, Whiskers miss it"),
        ({"Ghost": True, "Fruit": False, "Rattle": True, "Ear": True, "Whiskers": True},
         "ghost, no fruit, rattle, both sensors fire"),
        ({"Ghost": False, "Fruit": True, "Rattle": True, "Ear": True, "Whiskers": True},
         "no ghost, fruit, rattle, both sensors fire"),
        ({"Ghost": False, "Fruit": False, "Rattle": False, "Ear": False, "Whiskers": False},
         "a quiet move: nothing at all"),
    ]
    p = node_probability(DETECTOR, "Rattle", True, {"Ghost": True, "Fruit": False})
    print(f"One number from one table: P(Rattle | Ghost, no Fruit) = {p:.2f}\n")
    print("Chance of some complete stories (one number from each table, multiplied):\n")
    for a, words in stories:
        print(f"  {joint_probability(DETECTOR, a):.6f}   {words}")
    names = list(DETECTOR)
    total = sum(joint_probability(DETECTOR, dict(zip(names, v)))
                for v in itertools.product([True, False], repeat=len(names)))
    print(f"\n  All 2^5 = 32 stories add up to {total:.6f} (it must be 1)")

    n = count_parameters(DETECTOR)
    print(f"\nNumbers stored: Bayes net {n}, full joint table {2 ** len(DETECTOR) - 1}")

    print("\nIndependence tests (for ANSWER_Q4 (b)):")
    print(f"  P(Ear | Rattle)            = {_prob(DETECTOR, {'Ear': True}, {'Rattle': True}):.3f}")
    print(f"  P(Ear | Rattle, Ghost)     = {_prob(DETECTOR, {'Ear': True}, {'Rattle': True, 'Ghost': True}):.3f}")
    print(f"  P(Ear)                     = {_prob(DETECTOR, {'Ear': True}, {}):.3f}")
    print(f"  P(Ear | Ghost)             = {_prob(DETECTOR, {'Ear': True}, {'Ghost': True}):.3f}")

    print("\nWhat to notice")
    print("  - The 32 stories add up to 1, so the network IS a full probability distribution,")
    print("    even though you only stored a few numbers. Nothing was lost.")
    print("  - The saving grows with the size of the world. If every variable has at most 2")
    print("    parents, it needs at most 4 numbers:")
    print(f"      {'variables':>9}  {'full joint table':>41}  {'Bayes net (at most)':>19}")
    for k in (5, 10, 30, 100):
        print(f"      {k:>9}  {2 ** k - 1:>41,}  {4 * k:>19,}")
    print("    Exponential versus linear: this is why Bayes nets made probabilistic AI practical.")
    print("  - Look at the four independence lines: in one pair, learning about the ghost changes")
    print("    nothing. Which missing arrows make that happen is your ANSWER_Q4.")
    print("\nNext: answer ANSWER_Q4, run python autograder.py -p 2, then open part3_inference.py")


if __name__ == "__main__":
    run(main)
