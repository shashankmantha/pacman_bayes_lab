"""
===============================================================================
PART 4   Ghost hunt: where is the invisible ghost?          AIMA 4e §13.2 - 13.3
Questions Q7, Q8 (29 points: 20 checked by the autograder, 9 written)

YOUR TODO LIST FOR THIS PART (do them in order)
    [x] Task 4.1   write sensor_likelihood()               Q7    8 points
    [x] Task 4.2   write observe()                         Q8   12 points
    [x] Task 4.3   run this file:      python part4_ghost_hunt.py     (the game window opens)
                   check your points:  python autograder.py -p 4      (goal: 20/20)
    [x] Task 4.4   write your answer in ANSWER_Q8           Q8    9 points (written)
    This is the last part. When you are done:  python autograder.py   (your total)

HOW TO FIND YOUR WORK
    Search this file for "TODO Task" (Ctrl+F or Cmd+F). Every task has a box
    that says WHAT IT DOES, gives an EXAMPLE, lists the STEPS and how to CHECK
    it. Inside each function the steps are repeated right where you type, above
    the line  raise NotImplementedError   # <-- TODO ...  that you replace.
    Read the NOTES below first: they explain everything the tasks need.
===============================================================================

NOTES
-----
Pac-Man has eaten a power pellet. Somewhere in the maze a ghost is hiding,
frozen in place and invisible. Catching it is worth +200, and every move costs 1.
All Pac-Man gets is its two sensor readings after every move, from the detector
network of Parts 2 and 3, where Ghost now means "the ghost is at most 2 maze
steps from where Pac-Man is standing".

THE BIG NETWORK. Let X be the ghost's square: one variable with one value per
open square of the maze. After each move t, Pac-Man stands on a known square and
gets readings:

        X  ---->  Near_t  ---->  Rattle_t  <----  Fruit_t
                                 /      \\
                             Ear_t    Whiskers_t

    P(X = s)                 the prior: env.prior(), the same for every square
                             more than 2 steps from Pac-Man's start (the game
                             never hides the ghost closer than that, so those
                             squares are not in the prior at all)
    Near_t                   a DETERMINISTIC node (slide 61): True exactly when
                             env.maze_distance(pacman_t, s) <= 2
    Rattle_t, Ear_t, ...     the detector network, with Ghost = Near_t

BAYES' RULE FOR ONE READING. After a reading (e, w) taken on square pacman:

    P(X = s | e, w)  =  α · P(X = s) · P(e, w | Near = near(s))

so the belief in every square is multiplied by how well that square explains
the reading, then everything is normalized. Fruit and Rattle are hidden, so the
likelihood adds them up (exactly like enumeration in Part 3):

    P(e, w | near)  =  Σ_f Σ_r  P(f) · P(r | near, f) · P(e | r) · P(w | r)

The ghost never moves, so readings simply keep stacking up: the belief after
one reading is the prior for the next one.

ONE MORE PIECE OF EVIDENCE. If Pac-Man is standing on a square and the game has
not ended, the ghost is not on that square: its probability becomes 0.

WHY THIS MATTERS IN AI
    Pac-Man cannot see the ghost, so it cannot act on the truth. It acts on its
    BELIEF: a probability for every square. An agent like this is called a
    belief-state agent, and it is how AI handles a world it can only partly
    observe (textbook §4.4 and Chapter 12).

    - observe() is a BAYES FILTER, the core loop of many real AI systems: start
      from what you believed, weigh every possibility by how well it explains
      the new reading, normalize, repeat. Robots use it to work out where they
      are on a map (robot localization), radar and GPS use it to track moving
      objects, and search-and-rescue teams use it to decide where to search
      next: that is how the wreck of Air France flight 447 was found in 2011.
    - You never need P(ghost | reading) from anyone. You only need the SENSOR
      MODEL, P(reading | ghost), which is something you can measure by testing
      the sensor. Bayes' rule turns it around for you. That is why engineers
      describe a sensor, or a medical test, by how often it detects a real
      target and how often it gives a false alarm.
    - Nothing in this part is new: the detector is the network from Part 2,
      plugged into a bigger network through the Near node, and
      sensor_likelihood is Part 3's enumeration on a small scale. Bayes nets are
      built from reusable pieces, like programs from functions.
    - Readings stack up because they are conditionally independent given the
      ghost's square: each move's Fruit and Rattle are fresh. So the belief
      after one reading is simply the prior for the next.
    - Where this leads: in Chapter 14 the ghost MOVES, and adding a model of how
      it moves turns this update into a hidden Markov model filter (the
      Kalman filter is the version for continuous positions). For huge worlds,
      particle filters keep a sample of guesses instead of every square. In
      Chapter 16 Pac-Man would also choose where to walk by asking which move
      teaches it the most, instead of just heading for the brightest square.

WHAT YOU WILL SEE
    Two Pac-Men hunt the same hidden ghosts side by side. Each square is colored
    by its probability of hiding the ghost: dark = unlikely, bright = likely.
    Left: your observe(). Right: a Pac-Man without sensors, which only learns
    where the ghost is NOT by walking over squares. Both walk toward their most
    likely square. Press H to show where the ghost really is.
"""
from pacman import DETECTOR, NEAR_DISTANCE, GhostEnv, HuntAgent, blind_observe, Lane, run_phase, finish, setup, run


# =============================================================================
# TODO Task 4.1   sensor_likelihood(near, ear, whiskers)      Q7, 8 points
# =============================================================================
# WHAT IT DOES
#   Returns P(Ear = ear, Whiskers = whiskers | Ghost = near): how likely this pair
#   of readings is when the ghost is near (near = True) or not (near = False).
# EXAMPLE
#   sensor_likelihood(True,  True,  True)   ->  0.573345
#   sensor_likelihood(False, False, False)  ->  0.878586
# STEPS (also written inside the function)
#   1. Fruit and Rattle are hidden, so add up over their 4 combinations:
#          for fruit in (True, False):
#              for rattle in (True, False):
#                  add  P(fruit) · P(rattle | near, fruit) · P(ear | rattle) · P(whiskers | rattle)
#   2. Read every number from DETECTOR (do not type the numbers in yourself). The keys:
#          DETECTOR["Fruit"]["cpt"][()]                   P(Fruit = True)
#          DETECTOR["Rattle"]["cpt"][(near, fruit)]       P(Rattle = True | near, fruit)
#          DETECTOR["Ear"]["cpt"][(rattle,)]              P(Ear = True | rattle)
#          DETECTOR["Whiskers"]["cpt"][(rattle,)]         P(Whiskers = True | rattle)
#      Each is the chance of True: use 1 minus it when the value is False.
#      (This is node_probability from Part 2. A small helper function inside
#      sensor_likelihood saves a lot of typing.)
#   3. Return the total.
# CHECK IT
#   python autograder.py -q q7      The demo also prints all 8 values.
# WHY IT MATTERS
#   This function is the SENSOR MODEL: everything Pac-Man knows about its
#   sensors, in one place. Fruit and Rattle are hidden, so you add them up,
#   exactly as enumeration does in Part 3. Notice what it answers: how likely
#   the READINGS are given the ghost, not the other way around. Part 4.2 uses
#   Bayes' rule to turn it around.
# =============================================================================
def sensor_likelihood(near, ear, whiskers):
    def probability(variable, value, parents):
        p_true = DETECTOR[variable]["cpt"][parents]
        return p_true if value else 1 - p_true

    total = 0.0
    for fruit in (True, False):
        for rattle in (True, False):
            total += (
                probability("Fruit", fruit, ())
                * probability("Rattle", rattle, (near, fruit))
                * probability("Ear", ear, (rattle,))
                * probability("Whiskers", whiskers, (rattle,))
            )
    return total


# =============================================================================
# TODO Task 4.2   observe(belief, env, pacman, ear, whiskers)   Q8, 12 points (+9 written)
# =============================================================================
# WHAT IT DOES
#   Bayes' rule for one reading: returns Pac-Man's new belief about where the
#   ghost is, after it read its sensors while standing on square `pacman`.
# THE INPUTS
#   belief          {square: P(ghost on that square)} before this reading (adds up to 1)
#   env             the game: env.maze_distance(a, b) is the number of moves from a to b
#   pacman          the square Pac-Man is standing on, e.g. (3, 5)
#   ear, whiskers   the readings (True / False)
# STEPS (also written inside the function)
#   1. Make an empty dict for the new belief.
#   2. For every square s and its probability p in belief:
#        - if s is Pac-Man's square: the new value is 0 (the game would have ended)
#        - otherwise: near = (env.maze_distance(pacman, s) <= NEAR_DISTANCE)
#                     new value = p * sensor_likelihood(near, ear, whiskers)
#   3. Normalize: divide every new value by the sum of all new values.
#   4. Return the new dict. Do not change `belief` itself.
# CHECK IT
#   python autograder.py -q q8      Then watch it: python part4_ghost_hunt.py
# WHY IT MATTERS
#   Count what this one function does: Bayes' rule for every square of the maze,
#   after every move. That is one complete step of a Bayes filter, the same
#   update a robot uses to find where it is on a map. When you watch the game,
#   every change of color you see is this function running.
# =============================================================================
def observe(belief, env, pacman, ear, whiskers):
    likelihood = {
        near: sensor_likelihood(near, ear, whiskers) for near in (True, False)
    }
    weights = {}
    for square, prior in belief.items():
        if square == pacman:
            weights[square] = 0.0
        else:
            near = env.maze_distance(pacman, square) <= NEAR_DISTANCE
            weights[square] = prior * likelihood[near]

    total = sum(weights.values())
    return {square: weight / total for square, weight in weights.items()}


# =============================================================================
# TODO Task 4.4   Written answer ANSWER_Q8          (9 points, graded by your instructor)
# =============================================================================
# STEPS
#   1. Run the file first:   python part4_ghost_hunt.py
#   2. Answer the questions below in the ANSWER_Q8 string under this box. Type
#      each answer on the empty line after its label (a), (b) and (c).
#   3. Write 2 to 5 sentences per letter. Full credit needs the reason AND a
#      number copied from YOUR output.
#   4. Check that it counts as filled in:   python autograder.py -p 4
#      It should say:  Written answer ANSWER_Q8 ...: filled in
#
# THE QUESTIONS
# (a) The demo prints sensor_likelihood for every reading. Which reading is the
#     strongest evidence that the ghost is near, and which is the strongest evidence
#     that it is not? Use the ratio P(reading | near) / P(reading | not near).
# (b) Give the average number of moves to catch the ghost with sensors and without.
#     Watch a few games: describe the shape the bright squares make after Pac-Man
#     hears a rattle, and explain where that shape comes from.
# (c) The Pac-Man WITHOUT sensors still catches the ghost every time. What evidence
#     does it use, and why is that evidence so much weaker than a sensor reading?
# =============================================================================
ANSWER_Q8 = """
(a)
Both sensors firing gives the strongest evidence that the ghost is near: this
reading was 13.24 times as likely when the ghost was near as when it was far.
Both sensors staying quiet gives the strongest evidence that it is far, with
a near-to-far likelihood ratio of just 0.13. By Bayes' rule, each ratio
multiplies the prior odds that the ghost is near (Russell and Norvig,
Artificial Intelligence: A Modern Approach, 4th ed., §12.5, p. 399).

(b)
Across the same 20 games, Pac-Man averaged 44.1 moves with sensors and 59.5
without them. After a positive reading, the squares that brighten form short
stretches along nearby corridors, sometimes branching at an intersection.
A square gets the higher likelihood if Pac-Man can reach it in at most two
moves, so a wall can keep a square dim even when it looks close. The squares
can differ in brightness because the update multiplies each square's previous
probability by the likelihood of the new reading (§14.2, pp. 466–467).

(c)
Pac-Man without sensors still caught 20/20 ghosts because every move that
leaves the game running rules out the square it just entered. Since the ghost
stays still, that square stays ruled out, just as a belief-state update drops
states inconsistent with an observation (§4.4, p. 130). An unsuccessful visit
can eliminate only one new square and leaves the other candidates equally
likely, while a sensor reading changes the odds for a whole neighborhood.

"""


# =============================================================================
# Demo (you do not need to change anything below)
# TODO Task 4.3: run this file (python part4_ghost_hunt.py), then python autograder.py -p 4
# =============================================================================
GAMES = 20


def main():
    args = setup("Part 4: ghost hunt. Pac-Man tracks an invisible ghost with its two sensors.")
    print("sensor_likelihood: P(readings | ghost near) and P(readings | ghost not near)\n")
    print(f"  {'Ear':<7}{'Whiskers':<10}{'near':>9}{'not near':>10}{'ratio':>9}")
    for ear in (True, False):
        for wh in (True, False):
            a, b = sensor_likelihood(True, ear, wh), sensor_likelihood(False, ear, wh)
            print(f"  {str(ear):<7}{str(wh):<10}{a:>9.4f}{b:>10.4f}{a / b:>9.2f}")

    lanes = []
    for name, update in (("With sensors (your observe)", observe), ("Without sensors", blind_observe)):
        env = GhostEnv("hunt", seed=7)
        lanes.append(Lane(name, HuntAgent(env, update), env, seed=7))
    print(f"\nBoth Pac-Men hunt the same {GAMES} hidden ghosts (same seeds).")
    run_phase(lanes, GAMES, args.display, watch=True,
              banner=f"Part 4: the same {GAMES} hidden ghosts for both. Bright = likely ghost square. "
                     "Press H to show the real ghost, F to fast-forward.")
    print()
    for lane in lanes:
        moves = lane.moves
        print(f"  {lane.name:<28} caught {lane.outcomes.count('win')}/{len(moves)}   "
              f"average moves {sum(moves) / len(moves):5.1f}   fewest {min(moves)}   most {max(moves)}")
    print("\nWhat to notice")
    print("  - Both Pac-Men use the same rule to walk: head for the most likely square. The only")
    print("    difference is the EVIDENCE they use. The gap in average moves is what the sensors")
    print("    are worth, measured in moves.")
    print("  - Neither Pac-Man ever sees the ghost. Every decision was made from a belief.")
    print("  - Every idea of this project is in this hunt: normalizing (Part 1), reading numbers off")
    print("    a network's tables and multiplying them (Part 2), adding up hidden variables (Part 3),")
    print("    and Bayes' rule over the whole maze (Part 4). That is a complete probabilistic agent,")
    print("    and you built its reasoning from scratch.")
    print("\nNext: answer ANSWER_Q8, then run python autograder.py for your total. This is the last part.")
    finish(args.display, lanes, "Part 4 done. Close the window (or press Q), then run: python autograder.py -p 4")


if __name__ == "__main__":
    run(main)
