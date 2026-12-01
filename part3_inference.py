"""
===============================================================================
PART 3   Exact inference: enumeration and variable elimination   AIMA 4e §13.3
Questions Q5, Q6 (32 points: 24 checked by the autograder, 8 written)

YOUR TODO LIST FOR THIS PART (do them in order)
    [x] Task 3.1   write enumeration_ask()                 Q5   14 points
    [x] Task 3.2   write multiply()                        Q6   10 points (with 3.3)
    [x] Task 3.3   write sum_out()                         Q6
    [x] Task 3.4   run this file:      python part3_inference.py
                   check your points:  python autograder.py -p 3      (goal: 24/24)
    [x] Task 3.5   write your answer in ANSWER_Q6           Q6    8 points (written)
    Part 3 uses your Part 2 joint_probability(), so finish Part 2 first.

HOW TO FIND YOUR WORK
    Search this file for "TODO Task" (Ctrl+F or Cmd+F). Every task has a box
    that says WHAT IT DOES, gives an EXAMPLE, lists the STEPS and how to CHECK
    it. Inside each function the steps are repeated right where you type, above
    the line  raise NotImplementedError   # <-- TODO ...  that you replace.
    Read the NOTES below first: they explain everything the tasks need.
===============================================================================

NOTES
-----
Pac-Man's sensors fired. How likely is a ghost? That is a query
P(Query | evidence), and the network can answer it exactly.

ENUMERATION (slides 35 to 39). Variables are of three kinds:
    query     the one you ask about                     (Ghost)
    evidence  the ones you observed                     (Ear = True, Whiskers = True)
    hidden    everything else: you must add them up     (Fruit, Rattle)

    P(Ghost = g | e, w)  =  α · Σ_f Σ_r  P(g) · P(f) · P(r | g, f) · P(e | r) · P(w | r)

For each value of the query: list every complete story that agrees with the
evidence and has that query value, add up their joint probabilities (your Part 2
joint_probability), then normalize.

    itertools.product([True, False], repeat=k)   gives every combination of k yes/no values

VARIABLE ELIMINATION (slides 51 to 54). Enumeration repeats the same products
over and over. Variable elimination works with FACTORS: tables over a few
variables. Two operations do all the work:

    multiply(f, g)   a factor over the variables of both; each row is f's row × g's row
    sum_out(X, f)    a factor without X; each row is the sum of f's rows for X = True and X = False

Example: f(A) = {True: 0.2, False: 0.8} and g(A, B) = P(B | A) = 0.9 / 0.3:

    multiply(f, g)          A      B      value                sum_out("A", ...)    B      value
                            True   True   0.2 × 0.9  = 0.18                         True   0.18 + 0.24 = 0.42
                            True   False  0.2 × 0.1  = 0.02                         False  0.02 + 0.56 = 0.58
                            False  True   0.8 × 0.3  = 0.24
                            False  False  0.8 × 0.7  = 0.56

A Factor has .variables (a tuple of names) and .table ({tuple of values: number}),
with each key ordered like .variables:

    f = Factor(("A",), {(True,): 0.2, (False,): 0.8})
    g = Factor(("A", "B"), {(True, True): 0.9, (True, False): 0.1, (False, True): 0.3, (False, False): 0.7})

elimination_ask() below (given) turns each table of the network into a factor,
then for each hidden variable in turn multiplies the factors that mention it and
sums it out. The ORDER of elimination does not change the answer, but it can
change the size of the biggest factor enormously (slide 54).

WHY THIS MATTERS IN AI
    A model is only useful if you can ask it questions. Inference turns the
    network into answers, and it is the part that does the "reasoning".

    - One network, any question. The same enumeration_ask answers a DIAGNOSTIC
      question (from effects to causes: readings -> ghost), a PREDICTIVE one
      (from causes to effects: ghost -> readings) and questions about the middle
      (the demo asks about Rattle). Rule-based systems needed separate rules for
      each direction; a Bayes net needs none.
    - Speed decides what is possible. Enumeration adds up 2^(hidden variables)
      stories, so it is hopeless beyond a few dozen variables. Variable
      elimination avoids repeating the same products: it is DYNAMIC PROGRAMMING,
      the same idea as storing answers to subproblems in algorithms courses.
    - multiply and sum_out show up all over computing. In databases, multiply is
      a JOIN and sum_out is a GROUP BY with a SUM. In deep learning libraries the
      same operation on big tables is called einsum. In phones and Wi-Fi,
      "belief propagation", a cousin of variable elimination, decodes the
      error-correcting codes in the signal. In speech recognition the "forward
      algorithm" for hidden Markov models (Chapter 14) is variable elimination
      on a network that repeats over time.
    - Exact inference is hard in general (NP-hard, textbook §13.3), so the
      shape of the network and the elimination order matter. For the biggest
      networks AI uses approximate inference by sampling (§13.4): simulate the
      network many times and count, the same way the game makes Pac-Man's
      sensor readings.
    - Watch the explaining-away lines in the demo. People reason this way
      without thinking about it; the expert systems of the 1970s and 80s got it
      wrong; a Bayes net gets it right with no extra rules. You will explain it
      in ANSWER_Q6.

WHAT YOU WILL SEE
    Pac-Man's chance of a ghost for different readings, computed both ways, an
    explaining-away example, and an elimination-order experiment.
"""
import itertools

from pacman import DETECTOR, Factor, cpt_factor, energizer_network, run
from part2_network import joint_probability


# =============================================================================
# TODO Task 3.1   enumeration_ask(net, query, evidence)     Q5, 14 points
# =============================================================================
# WHAT IT DOES
#   Answers P(query | evidence) exactly by adding up every complete story that
#   agrees with the evidence, then normalizing.
# EXAMPLE
#   enumeration_ask(DETECTOR, "Ghost", {"Ear": True, "Whiskers": True})
#       ->  {True: 0.5953..., False: 0.4046...}
# RETURN
#   {True: P(query = True | evidence), False: P(query = False | evidence)}
# STEPS (also written inside the function)
#   1. hidden = the variables in net that are neither the query nor in evidence.
#      For the example: ["Fruit", "Rattle"].
#   2. For each value of the query, True and then False:
#      a. start a total at 0.0
#      b. loop over every combination of values for the hidden variables:
#             for values in itertools.product([True, False], repeat=len(hidden)):
#      c.     build the complete story: a copy of evidence, plus the hidden
#             variables with these values, plus the query with this value
#      d.     add joint_probability(net, story) to the total (your Part 2 code,
#             already imported above)
#      e. remember the total for this query value
#   3. Normalize the two totals so they add up to 1 and return them.
# CHECK IT
#   python autograder.py -q q5
# WHY IT MATTERS
#   Enumeration is slow, but it is the DEFINITION of the right answer, written
#   as code. That makes it the reference that faster algorithms are checked
#   against: the demo compares variable elimination with your enumeration on
#   every line. Testing a fast algorithm against a slow but obviously correct
#   one is a habit worth keeping in every program you write.
# =============================================================================
def enumeration_ask(net, query, evidence):
    # TODO Task 3.1  Steps:
    #   1. hidden = [v for v in net if v != query and v not in evidence]
    hidden = [v for v in net if v != query and v not in evidence]
    totals = {}

    #   2. for q_value in (True, False):
    for q_value in (True, False):
        total = 0.0
        #      for values in itertools.product([True, False], repeat=len(hidden)):
        for values in itertools.product([True, False], repeat=len(hidden)):
            #          story = dict(evidence)
            story = dict(evidence)
            #          story.update(zip(hidden, values))
            story.update(zip(hidden, values))
            #          story[query] = q_value
            story[query] = q_value
            #          total += joint_probability(net, story)
            total += joint_probability(net, story)
        totals[q_value] = total

    #   3. divide both totals by their sum and return {True: ..., False: ...}
    z = totals[True] + totals[False]
    return {True: totals[True] / z, False: totals[False] / z}


# =============================================================================
# TODO Task 3.2 and Task 3.3   multiply() and sum_out()   Q6, 10 points (+8 written)
# =============================================================================
# These are the two operations of variable elimination. The example in the NOTES
# above (f(A) and g(A, B)) is exactly what the autograder tests first: work it
# out on paper and compare.
#
# TASK 3.2   multiply(f, g)
# WHAT IT DOES
#   Makes a factor over the variables of both f and g. Each row is f's matching
#   row times g's matching row.
# STEPS (also written inside the function)
#   1. variables = f's variables, then g's variables that are not in f (a tuple).
#   2. Make an empty dict for the table.
#   3. Loop over every combination of True/False for those variables:
#          for values in itertools.product([True, False], repeat=len(variables)):
#   4.     a = dict(zip(variables, values))      (each name -> its value in this row)
#   5.     f's key = the tuple of a[v] for v in f.variables; the same for g
#   6.     table[values] = f.table[f's key] * g.table[g's key]
#   7. Return Factor(variables, table).
#
# TASK 3.3   sum_out(var, f)
# WHAT IT DOES
#   Makes a factor without var. Each row is the sum of f's rows that differ only
#   in var.
# STEPS (also written inside the function)
#   1. i = the position of var in f.variables
#   2. variables = f.variables without position i
#   3. For every row of f (for values, p in f.table.items()):
#          key = values without position i
#          add p to table[key] (starting at 0 the first time)
#   4. Return Factor(variables, table).
#
# elimination_ask() below is given: it uses your multiply() and sum_out().
# CHECK IT
#   python autograder.py -q q6
# WHY IT MATTERS
#   These two small functions are the whole engine of variable elimination.
#   multiply combines what two tables know; sum_out forgets a variable you no
#   longer need, keeping its effect on the others. Each sum_out shrinks the
#   problem, and that is where all the speed comes from. The size of the tables
#   that multiply creates is the cost, which is why the order matters.
# =============================================================================
def multiply(f, g):
    # TODO Task 3.2  Steps:
    #   1. variables = f.variables + a tuple of the g.variables that are not in f.variables
    variables = f.variables + tuple(v for v in g.variables if v not in f.variables)
    table = {}

    #   3. for values in itertools.product([True, False], repeat=len(variables)):
    for values in itertools.product([True, False], repeat=len(variables)):
        #   4. a = dict(zip(variables, values))
        a = dict(zip(variables, values))
        #   5. f_key = tuple(a[v] for v in f.variables), g_key likewise
        f_key = tuple(a[v] for v in f.variables)
        g_key = tuple(a[v] for v in g.variables)
        #   6. table[values] = f.table[f_key] * g.table[g_key]
        table[values] = f.table[f_key] * g.table[g_key]

    #   7. return Factor(variables, table)
    return Factor(variables, table)


def sum_out(var, f):
    # TODO Task 3.3  Steps:
    #   1. i = f.variables.index(var)
    i = f.variables.index(var)
    #   2. variables = f.variables[:i] + f.variables[i + 1:]
    variables = f.variables[:i] + f.variables[i + 1:]
    table = {}

    #   3. for values, p in f.table.items():
    for values, p in f.table.items():
        #          key = values[:i] + values[i + 1:]
        key = values[:i] + values[i + 1:]
        #          table[key] = table.get(key, 0.0) + p
        table[key] = table.get(key, 0.0) + p

    #   4. return Factor(variables, table)
    return Factor(variables, table)


def elimination_ask(net, query, evidence, order=None):
    """Variable elimination (given). Returns ({True: p, False: 1 - p}, size of the biggest factor made).
    order: the hidden variables in the order to eliminate them (default: the network's order)."""
    factors = [cpt_factor(net, var, evidence) for var in net]
    hidden = [v for v in (order or list(net)) if v != query and v not in evidence]
    biggest = max(len(f.table) for f in factors)
    for var in hidden:
        used = [f for f in factors if var in f.variables]
        factors = [f for f in factors if var not in f.variables]
        product = used[0]
        for f in used[1:]:
            product = multiply(product, f)
        biggest = max(biggest, len(product.table))
        factors.append(sum_out(var, product))
    result = factors[0]
    for f in factors[1:]:
        result = multiply(result, f)
    result = sum_out_all_but(query, result)
    z = result.table[(True,)] + result.table[(False,)]
    return {True: result.table[(True,)] / z, False: result.table[(False,)] / z}, biggest


def sum_out_all_but(query, f):
    for var in [v for v in f.variables if v != query]:
        f = sum_out(var, f)
    return f


# =============================================================================
# TODO Task 3.5   Written answer ANSWER_Q6          (8 points, graded by your instructor)
# =============================================================================
# STEPS
#   1. Run the file first:   python part3_inference.py
#   2. Answer the questions below in the ANSWER_Q6 string under this box. Type
#      each answer on the empty line after its label (a) and (b).
#   3. Write 2 to 5 sentences per letter. Full credit needs the reason AND a
#      number copied from YOUR output.
#   4. Check that it counts as filled in:   python autograder.py -p 3
#      It should say:  Written answer ANSWER_Q6 ...: filled in
#
# THE QUESTIONS
# (a) Explaining away. Compare P(Ghost | Ear, Whiskers) with
#     P(Ghost | Ear, Whiskers, Fruit). Give both numbers. Why does learning that a
#     fruit is bouncing nearby lower the chance of a ghost, even though fruits and
#     ghosts are independent?
# (b) The elimination-order experiment asks P(Glow1 | Seen2) in a network where one
#     Energizer pulse makes 12 pellets glow. Give the biggest factor and the time for
#     both orders. Why is eliminating the Energizer first so expensive, and what
#     rule of thumb would you use to pick an order?
# =============================================================================
ANSWER_Q6 = """
(a) P(Ghost | Ear, Whiskers) is 0.595, while P(Ghost | Ear, Whiskers, Fruit) is 0.260. Learning about the fruit lowers the ghost probability because Fruit is another independent explanation for the rattle: once it is known that a fruit is bouncing, the observed sensors are more likely explained by the fruit and less evidence is left for a ghost. The unobserved Rattle is the shared cause where this competition occurs, even though Ghost and Fruit were independent before evidence arrived.

(b) In the Energizer experiment, P(Glow1 | Seen2) was 0.4827 with both orders. Eliminating Energizer first made the largest factor contain 8,192 rows and take about 91.1 ms, while eliminating it last made the largest factor contain 8 rows and take about 0.6 ms. Eliminating Energizer first combines factors for all twelve glow variables, creating a very large table, so the rule of thumb is to eliminate variables with few neighbors or that are not evidence as late or minimally as possible—typically eliminate low-degree variables first and retain central variables until other variables have been eliminated.

"""


# =============================================================================
# Demo (you do not need to change anything below)
# TODO Task 3.4: run this file (python part3_inference.py), then python autograder.py -p 3
# =============================================================================
def main():
    cases = [({}, "no readings"),
             ({"Ear": True}, "Ear heard a rattle"),
             ({"Whiskers": True}, "Whiskers felt a rattle"),
             ({"Ear": True, "Whiskers": True}, "both sensors fired"),
             ({"Ear": True, "Whiskers": False}, "Ear only"),
             ({"Ear": False, "Whiskers": False}, "neither fired")]
    print("P(ghost within 2 steps | readings)\n")
    print(f"  {'readings':<24}{'enumeration':>12}{'elimination':>13}")
    for evidence, words in cases:
        e = enumeration_ask(DETECTOR, "Ghost", evidence)[True]
        v = elimination_ask(DETECTOR, "Ghost", evidence)[0][True]
        print(f"  {words:<24}{e:>11.1%}{v:>13.1%}" + ("" if abs(e - v) < 1e-9 else "   <- they should match"))

    both = {"Ear": True, "Whiskers": True}
    print("\nExplaining away (for ANSWER_Q6 (a)):")
    print(f"  P(Ghost | Ear, Whiskers)           = {enumeration_ask(DETECTOR, 'Ghost', both)[True]:.3f}")
    print(f"  P(Ghost | Ear, Whiskers, Fruit)    = "
          f"{enumeration_ask(DETECTOR, 'Ghost', dict(both, Fruit=True))[True]:.3f}")
    print(f"  P(Ghost | Ear, Whiskers, no Fruit) = "
          f"{enumeration_ask(DETECTOR, 'Ghost', dict(both, Fruit=False))[True]:.3f}")
    print(f"  P(Ghost | Fruit)                   = {enumeration_ask(DETECTOR, 'Ghost', {'Fruit': True})[True]:.3f}"
          "   (on their own, ghosts and fruits are independent)")

    import time
    n = 12
    net = energizer_network(n)
    print(f"\nElimination order (for ANSWER_Q6 (b)): P(Glow1 | Seen2) in a network where one Energizer")
    print(f"pulse can make {n} pellets glow (Energizer -> Glow1..Glow{n}, each Glow_i -> Seen_i).")
    hidden = [v for v in net if v not in ("Glow1", "Seen2")]
    orders = {"Energizer first": ["Energizer"] + [v for v in hidden if v != "Energizer"],
              "Energizer last":  [v for v in hidden if v != "Energizer"] + ["Energizer"]}
    for name, order in orders.items():
        t0 = time.perf_counter()
        dist, biggest = elimination_ask(net, "Glow1", {"Seen2": True}, order)
        dt = time.perf_counter() - t0
        print(f"  {name:<16} P(Glow1 | Seen2) = {dist[True]:.4f}   biggest factor {biggest:>6,} rows   "
              f"{dt * 1000:8.1f} ms")
    stories = 2 * 2 ** len(hidden)
    print(f"  Enumeration would add up 2 x 2^{len(hidden)} = {stories:,} complete stories for the same answer.")

    print("\nWhat to notice")
    print("  - Enumeration and elimination agree on every line: two very different algorithms,")
    print("    one exact answer. Elimination is simply smarter about not repeating work.")
    print("  - The network gives different answers from Part 1's logged table (both sensors: 59.5%")
    print("    here, 85.7% there). Same question, different MODEL. An agent's beliefs are only as")
    print("    good as its model: its structure (here, a fruit that can also rattle the walls) and")
    print("    where its numbers came from. Real systems are checked against real data.")
    print("  - The fruit lines: learning about something that has nothing to do with ghosts")
    print("    changed the chance of a ghost. Find out why in ANSWER_Q6 (a).")
    print("  - Same answer, same algorithm, only the order changed, and the biggest table grew by a")
    print("    factor of about a thousand. On real networks the difference is between")
    print("    milliseconds and never finishing.")
    print("\nNext: answer ANSWER_Q6, run python autograder.py -p 3, then open part4_ghost_hunt.py")


if __name__ == "__main__":
    run(main)
