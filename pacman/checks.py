"""
The auto-graded tests (77 of the 100 points). Run them with autograder.py.
Your instructor grades with an untouched copy of this file, so editing it does not change your grade.
"""
import importlib
import itertools
import json
import os
import re
import sys
import traceback

from .network import DETECTOR, energizer_network
from .factors import Factor
from .engine import GhostEnv, HuntAgent, play

MODULES = {1: "part1_tables", 2: "part2_network", 3: "part3_inference", 4: "part4_ghost_hunt"}
PART_OF = {"q1": 1, "q2": 1, "q3": 2, "q4": 2, "q5": 3, "q6": 3, "q7": 4, "q8": 4}
AUTO_POINTS = {"q1": 6, "q2": 10, "q3": 12, "q4": 5, "q5": 14, "q6": 10, "q7": 8, "q8": 12}
WRITTEN_POINTS = {"q4": 6, "q6": 8, "q8": 9}
WRITTEN_PARTS = {"q4": "ab", "q6": "ab", "q8": "abc"}
ALL_QUESTIONS = [f"q{i}" for i in range(1, 9)]

# P(Ear = e, Whiskers = w | Ghost = near) for the DETECTOR network
LIKELIHOOD = {(True, True, True): 0.573345, (True, True, False): 0.250155, (True, False, True): 0.064555,
              (True, False, False): 0.111945, (False, True, True): 0.043306, (False, True, False): 0.064494,
              (False, False, True): 0.013614, (False, False, False): 0.878586}


def _close(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


def _dist_close(d, expected, tol=1e-6):
    return isinstance(d, dict) and set(d) == set(expected) and all(_close(d[k], v, tol) for k, v in expected.items())


def _module(part):
    return importlib.import_module(MODULES[part])


# ---------------------------------------------------------------------------- Part 1
def tests_q1():
    norm = _module(1).normalize

    def basic():
        return _dist_close(norm({"a": 1, "b": 3}), {"a": 0.25, "b": 0.75}) and \
            _dist_close(norm({True: 0.08, False: 0.09}), {True: 0.08 / 0.17, False: 0.09 / 0.17})

    def fresh():
        d = {"x": 2.0, "y": 0.0, "z": 6.0}
        out = norm(d)
        return out is not d and d == {"x": 2.0, "y": 0.0, "z": 6.0} and _dist_close(out, {"x": 0.25, "y": 0.0, "z": 0.75})

    return [("normalize({'a': 1, 'b': 3}) gives {'a': 0.25, 'b': 0.75}", 3, basic),
            ("returns a new dict, leaves the input unchanged, keeps zeros", 3, fresh)]


def tests_q2():
    m = _module(1)
    cond, V, J = m.conditional, ["Ghost", "Ear", "Whiskers"], {
        (True, True, True): 0.06, (True, True, False): 0.02, (True, False, True): 0.01, (True, False, False): 0.01,
        (False, True, True): 0.01, (False, True, False): 0.08, (False, False, True): 0.01, (False, False, False): 0.80}
    weather_vars = ["Temp", "Weather"]
    weather = {("hot", "sun"): 0.4, ("hot", "rain"): 0.1, ("cold", "sun"): 0.2, ("cold", "rain"): 0.3}
    return [("no evidence: P(Ghost) = 0.10 (marginalize)", 3,
             lambda: _dist_close(cond(V, J, "Ghost", {}), {True: 0.1, False: 0.9})),
            ("P(Ghost | Ear = True) = 0.08 / 0.17", 3,
             lambda: _dist_close(cond(V, J, "Ghost", {"Ear": True}), {True: 0.08 / 0.17, False: 0.09 / 0.17})),
            ("two pieces of evidence: P(Ear | Ghost = False, Whiskers = True) = 0.5", 2,
             lambda: _dist_close(cond(V, J, "Ear", {"Ghost": False, "Whiskers": True}), {True: 0.5, False: 0.5})),
            ("works for values that are not True/False: P(Weather | Temp = 'hot')", 2,
             lambda: _dist_close(cond(weather_vars, weather, "Weather", {"Temp": "hot"}), {"sun": 0.8, "rain": 0.2}))]


# ---------------------------------------------------------------------------- Part 2
STORY = {"Ghost": True, "Fruit": False, "Rattle": True, "Ear": True, "Whiskers": False}


def tests_q3():
    m = _module(2)
    node, joint = m.node_probability, m.joint_probability

    def lookups():
        return (_close(node(DETECTOR, "Rattle", True, {"Ghost": True, "Fruit": False}), 0.90) and
                _close(node(DETECTOR, "Rattle", False, {"Ghost": True, "Fruit": False}), 0.10) and
                _close(node(DETECTOR, "Ghost", False, {}), 0.90) and
                _close(node(DETECTOR, "Ear", True, {"Rattle": False}), 0.05))

    def extra_vars():
        return _close(node(DETECTOR, "Whiskers", False, dict(STORY)), 0.30)

    def total():
        names = list(DETECTOR)
        s = sum(joint(DETECTOR, dict(zip(names, v))) for v in itertools.product([True, False], repeat=5))
        return _close(s, 1.0, 1e-9)

    def other_net():
        net = energizer_network(1)
        a = {"Energizer": False, "Glow1": True, "Seen1": False}
        return _close(joint(net, a), 0.7 * 0.1 * 0.1, 1e-12)

    return [("node_probability looks up the right row, and uses 1 - p for False", 4, lookups),
            ("node_probability ignores variables that are not parents", 1, extra_vars),
            ("joint_probability of the story in the notes is 0.01944", 4,
             lambda: _close(joint(DETECTOR, dict(STORY)), 0.01944, 1e-9)),
            ("all 32 stories add up to 1", 1, total),
            ("works on a different network", 2, other_net)]


def tests_q4():
    count = _module(2).count_parameters
    net = {"A": {"parents": []}, "B": {"parents": ["A"]}, "C": {"parents": ["A", "B"]}, "D": {"parents": ["A", "B", "C"]}}
    return [("count_parameters(DETECTOR) is 10", 3, lambda: count(DETECTOR) == 10),
            ("uses only the parents: 1 + 2 + 4 + 8 = 15 for a network without cpts", 2, lambda: count(net) == 15)]


# ---------------------------------------------------------------------------- Part 3
def tests_q5():
    ask = _module(3).enumeration_ask

    def p(net, q, ev, expected):
        return _dist_close(ask(net, q, ev), {True: expected, False: 1 - expected}, 1e-9)

    both = {"Ear": True, "Whiskers": True}
    return [("no evidence: P(Ghost) = 0.10", 2, lambda: p(DETECTOR, "Ghost", {}, 0.1)),
            ("P(Ghost | Ear, Whiskers) = 0.5953", 4, lambda: p(DETECTOR, "Ghost", both, 0.5953126314117241)),
            ("a query in the middle: P(Rattle | Ear = False) = 0.0185", 3,
             lambda: p(DETECTOR, "Rattle", {"Ear": False}, 0.0185467262956509)),
            ("explaining away: P(Ghost | Ear, Whiskers, Fruit) = 0.2599", 2,
             lambda: p(DETECTOR, "Ghost", dict(both, Fruit=True), 0.25992595568197857)),
            ("works on a different network", 3,
             lambda: p(energizer_network(3), "Energizer", {"Seen1": True, "Seen2": True}, 0.7725023405109002) and
             p(energizer_network(3), "Glow3", {"Seen1": True, "Seen2": False}, 0.2987856141989724))]


def _as_dict(f):
    """{frozenset of (variable, value): number}, so the order of variables does not matter."""
    return {frozenset(zip(f.variables, k)): v for k, v in f.table.items()}


def tests_q6():
    m = _module(3)
    fa = Factor(("A",), {(True,): 0.2, (False,): 0.8})
    gab = Factor(("A", "B"), {(True, True): 0.9, (True, False): 0.1, (False, True): 0.3, (False, False): 0.7})

    def mult():
        h = m.multiply(fa, gab)
        expect = {frozenset({("A", True), ("B", True)}): 0.18, frozenset({("A", True), ("B", False)}): 0.02,
                  frozenset({("A", False), ("B", True)}): 0.24, frozenset({("A", False), ("B", False)}): 0.56}
        got = _as_dict(h)
        return set(h.variables) == {"A", "B"} and set(got) == set(expect) and all(_close(got[k], v) for k, v in expect.items())

    def mult_disjoint():
        gb = Factor(("B",), {(True,): 0.5, (False,): 0.25})
        got = _as_dict(m.multiply(fa, gb))
        return len(got) == 4 and _close(got[frozenset({("A", False), ("B", False)})], 0.2)

    def sumout():
        h = m.sum_out("A", Factor(("A", "B"), {(True, True): 0.18, (True, False): 0.02, (False, True): 0.24,
                                                (False, False): 0.56}))
        got = _as_dict(h)
        return h.variables == ("B",) and _close(got[frozenset({("B", True)})], 0.42) and \
            _close(got[frozenset({("B", False)})], 0.58)

    def matches():
        for ev in ({}, {"Ear": True}, {"Ear": True, "Whiskers": False}, {"Whiskers": True, "Fruit": True}):
            names = list(DETECTOR)
            num = den = 0.0
            for v in itertools.product([True, False], repeat=5):
                a = dict(zip(names, v))
                if any(a[k] != x for k, x in ev.items()):
                    continue
                pr = 1.0
                for var in names:
                    pt = DETECTOR[var]["cpt"][tuple(a[q] for q in DETECTOR[var]["parents"])]
                    pr *= pt if a[var] else 1 - pt
                den += pr
                num += pr if a["Ghost"] else 0
            got = m.elimination_ask(DETECTOR, "Ghost", ev)[0]
            if not _close(got[True], num / den, 1e-9):
                return False
        return True

    return [("multiply(f(A), g(A, B)) gives 0.18, 0.02, 0.24, 0.56", 4, mult),
            ("multiply works when the factors share no variable", 2, mult_disjoint),
            ("sum_out('A', ...) gives 0.42 and 0.58 and drops A", 2, sumout),
            ("elimination_ask with your operations gives the exact answers", 2, matches)]


# ---------------------------------------------------------------------------- Part 4
def tests_q7():
    lik = _module(4).sensor_likelihood
    return [("all 8 values of P(ear, whiskers | near) are right", 6,
             lambda: all(_close(lik(*k), v, 1e-6) for k, v in LIKELIHOOD.items())),
            ("for each value of near, the 4 readings add up to 1", 2,
             lambda: all(_close(sum(lik(n, e, w) for e in (True, False) for w in (True, False)), 1.0, 1e-9)
                         for n in (True, False)))]


def _expected_observe(env, belief, pacman, ear, whiskers):
    new = {}
    for s, p in belief.items():
        near = env.maze_distance(pacman, s) <= 2
        new[s] = 0.0 if s == pacman else p * LIKELIHOOD[(near, ear, whiskers)]
    z = sum(new.values())
    return {s: p / z for s, p in new.items()}


def tests_q8():
    m = _module(4)
    env = GhostEnv("tiny", seed=0)
    squares = env.open_squares()
    uniform = {s: 1 / len(squares) for s in squares}
    pac = env.start_pacman

    def one():
        return _dist_close(m.observe(dict(uniform), env, pac, True, True),
                           _expected_observe(env, uniform, pac, True, True), 1e-9)

    def fresh():
        before = dict(uniform)
        out = m.observe(before, env, pac, False, False)
        return before == uniform and out is not before and set(out) == set(uniform) and \
            _close(sum(out.values()), 1.0, 1e-9) and _close(out[pac], 0.0)

    def stacked():
        b = m.observe(dict(uniform), env, pac, True, False)
        b = m.observe(b, env, (1, 1), False, True)
        e = _expected_observe(env, _expected_observe(env, uniform, pac, True, False), (1, 1), False, True)
        return _dist_close(b, e, 1e-9)

    def hunts():
        total = n = 0
        for seed in (3, 7, 21):
            env2 = GhostEnv("hunt", seed=seed)
            agent = HuntAgent(env2, m.observe)
            for _ in range(30):
                total += play(agent, env2)[2]
                n += 1
        return total / n <= 47

    return [("one reading from a uniform belief", 5, one),
            ("new dict, input unchanged, same squares, adds to 1, 0 on Pac-Man's square", 2, fresh),
            ("two readings in a row stack up", 2, stacked),
            ("a Pac-Man using your observe catches ghosts in at most 47 moves on average (90 games)", 3, hunts)]


TESTS = {q: globals()[f"tests_{q}"] for q in AUTO_POINTS}


# ---------------------------------------------------------------------------- running
def _where(exc):
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if os.path.basename(f.filename).startswith("part")]
    return f" at {os.path.basename(frames[-1].filename)} line {frames[-1].lineno}" if frames else ""


def grade_question(q):
    """Returns (points, possible, list of result lines)."""
    lines, earned = [], 0
    try:
        tests = TESTS[q]()
    except Exception as e:
        return 0, AUTO_POINTS[q], [f"  [ ] could not load {MODULES[PART_OF[q]]}.py ({type(e).__name__}: {e}{_where(e)})"]
    for name, pts, fn in tests:
        try:
            ok, note = bool(fn()), ""
        except NotImplementedError as e:
            ok, note = False, f"not written yet{_where(e)}"
        except Exception as e:
            ok, note = False, f"{type(e).__name__}: {e}{_where(e)}"
        earned += pts if ok else 0
        lines.append(("  [x] " if ok else "  [ ] ") + f"{name}  ({pts if ok else 0}/{pts})"
                     + (f"\n        {note}" if note else ""))
    return earned, AUTO_POINTS[q], lines


def written_status(q):
    """'filled in', 'partly filled in' or 'empty' for a written question."""
    try:
        text = getattr(_module(PART_OF[q]), f"ANSWER_{q.upper()}", "")
    except Exception:
        return "could not read"
    pieces = re.split(r"^\s*\(([a-d])\)", text or "", flags=re.M)
    answers = {pieces[i]: pieces[i + 1] for i in range(1, len(pieces) - 1, 2)}
    labels = WRITTEN_PARTS[q]
    if not answers:
        n = len(re.sub(r"\s+", "", text or ""))
        return "filled in" if n >= 40 * len(labels) else "partly filled in" if n else "empty"
    done = sum(1 for k in labels if len(re.sub(r"\s+", "", answers.get(k, ""))) >= 25)
    return "filled in" if done == len(labels) else "partly filled in" if done else "empty"


DEPENDS = {3: (2, ("q3",), "Part 3 uses your Part 2 joint_probability")}


def _dependency_note(part):
    if part in DEPENDS:
        dep, qs, why = DEPENDS[part]
        if sum(grade_question(q)[0] for q in qs) < sum(AUTO_POINTS[q] for q in qs):
            return f"  Note: {why}, which does not pass all of its checks yet. Run python autograder.py -p {dep} first."
    return ""


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Auto-grader for the Pac-Man Bayes net lab.")
    p.add_argument("-p", "--part", type=int, choices=range(1, 5), help="check one part (1-4)")
    p.add_argument("-q", "--question", choices=ALL_QUESTIONS, help="check one question (q1-q8)")
    p.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    sys.path.insert(0, ".")

    if args.json:     # used by the instructor's grading script
        out = {}
        for q in AUTO_POINTS:
            pts, possible, lines = grade_question(q)
            out[q] = {"points": pts, "possible": possible, "details": lines}
        print("@@RESULT@@" + json.dumps(out))
        return

    qs = ([args.question] if args.question else
          [q for q in ALL_QUESTIONS if PART_OF[q] == args.part] if args.part else list(ALL_QUESTIONS))
    total = possible = 0
    shown = set()
    for q in qs:
        part = PART_OF[q]
        if part not in shown:
            shown.add(part)
            print(f"\n===== Part {part}: {MODULES[part]}.py =====")
            note = _dependency_note(part)
            if note:
                print(note)
        if q in AUTO_POINTS:
            pts, poss, lines = grade_question(q)
            total, possible = total + pts, possible + poss
            print(f"Question {q}: {pts}/{poss}")
            print("\n".join(lines))
        else:
            print(f"Question {q}: written only")
        if q in WRITTEN_POINTS:
            print(f"  Written answer ANSWER_{q.upper()} ({WRITTEN_POINTS[q]} points, graded by your instructor): "
                  f"{written_status(q)}")
    if possible:
        print(f"\nAuto-graded points: {total}/{possible}")
    if not args.question and not args.part:
        filled = sum(written_status(q) == "filled in" for q in WRITTEN_POINTS)
        print(f"Written answers filled in: {filled} of {len(WRITTEN_POINTS)} "
              f"({sum(WRITTEN_POINTS.values())} points, graded by your instructor)")
        if possible and total == possible:
            print("\nEvery check passes. You wrote, from scratch, the reasoning of a probabilistic agent:")
            print("probability tables, a Bayes net, exact inference and a Bayes filter that finds a")
            print("ghost it cannot see. The same ideas run inside spam filters, medical diagnosis,")
            print("robot localization and search-and-rescue planning.")
