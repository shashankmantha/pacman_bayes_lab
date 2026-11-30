"""
The Pac-Man world for the Bayes net lab. You do not need to edit this file.

One ghost hides on one square and never moves. Pac-Man cannot see it. After every move,
Pac-Man's two sensors (Ear and Whiskers) report whether they noticed a rattle, drawn from the
DETECTOR network in network.py with Ghost = "is the ghost within 2 maze steps?".

    env = GhostEnv("hunt")
    state = env.reset()                       # State(pacman, food, ear, whiskers, t)
    env.legal_actions(state)                  # e.g. ['North', 'East']
    state, reward, done = env.step("North")

Geometry helpers you will use:

    env.open_squares()                        # every square that is not a wall
    env.maze_distance(a, b)                   # shortest number of moves from a to b
    env.prior()                               # {square: chance the ghost hides there} before any reading
"""
import random
from collections import deque, namedtuple

from .network import DETECTOR, NEAR_DISTANCE, sample

ACTIONS = ("North", "South", "East", "West")
DIRS = {"North": (0, -1), "South": (0, 1), "East": (1, 0), "West": (-1, 0)}

STEP_REWARD = -1       # every move costs 1 point
CATCH_REWARD = 200     # catch the ghost (Pac-Man has eaten a power pellet)

# The state is what Pac-Man knows. The ghost's square is NOT in it (env.ghost holds the truth).
#   pacman: (x, y)   food: frozenset of (x, y)   ear, whiskers: this move's sensor readings   t: moves so far
State = namedtuple("State", ["pacman", "food", "ear", "whiskers", "t"])

# % wall   . pellet   P Pac-Man
LAYOUTS = {
    # Part 4: Pac-Man has eaten a power pellet and hunts the hidden ghost
    "hunt": ("hunt", """
%%%%%%%%%%%%%%%%%%%
%        %        %
% %%%%%% % %%%%%% %
% %             % %
% % %%% %%% %%% % %
%     %     %     %
% %%% % %%% % %%% %
%   %           % %
%%% % %%%%%%% % % %
%        P        %
%%%%%%%%%%%%%%%%%%%
"""),
    # A small board for quick experiments and the autograder
    "tiny": ("hunt", """
%%%%%%%%%
%   %   %
% % % % %
%   P   %
%%%%%%%%%
"""),
}


class GhostEnv:
    """A maze with one hidden ghost that never moves.

    Pac-Man has eaten a power pellet. Reaching the ghost's square catches it (+200, win).
    Every move costs 1. A game also ends after max_steps moves (timeout).
    """

    def __init__(self, layout="hunt", mode=None, max_steps=300, seed=None):
        default_mode, text = LAYOUTS.get(layout, ("hunt", layout))
        self.name = layout if layout in LAYOUTS else "custom"
        self.mode = mode or default_mode
        if self.mode != "hunt":
            raise ValueError("mode must be 'hunt'")
        rows = text.strip("\n").split("\n")
        self.height, self.width = len(rows), max(len(r) for r in rows)
        self.walls, food, self.start_pacman = set(), set(), None
        for y, row in enumerate(rows):
            for x, ch in enumerate(row.ljust(self.width, "%")):
                if ch == "%":
                    self.walls.add((x, y))
                elif ch == ".":
                    food.add((x, y))
                elif ch == "P":
                    self.start_pacman = (x, y)
        if self.start_pacman is None:
            raise ValueError("The layout needs exactly one P (Pac-Man)")
        self.start_food = frozenset()                           # no pellets in the hunt
        self.max_steps = max_steps
        self.rng = random.Random(seed)                          # sensor readings
        self.ghost_rng = random.Random(f"ghost-{seed}")         # where the ghost hides: the same sequence
        self._dist = {}                                         # of ghosts whatever Pac-Man does
        self._prior = None
        self.ghost, self.truth, self.result = None, {}, None
        self.state, self.score = None, 0

    # ----- geometry -----
    def next_position(self, pos, action):
        dx, dy = DIRS[action]
        return (pos[0] + dx, pos[1] + dy)

    def open_neighbors(self, pos):
        return [self.next_position(pos, a) for a in ACTIONS if self.next_position(pos, a) not in self.walls]

    def open_squares(self):
        return [(x, y) for y in range(self.height) for x in range(self.width) if (x, y) not in self.walls]

    def maze_distance(self, a, b):
        """Shortest number of moves from a to b (breadth-first search, cached)."""
        if a not in self._dist:
            dist, frontier = {a: 0}, deque([a])
            while frontier:
                p = frontier.popleft()
                for q in self.open_neighbors(p):
                    if q not in dist:
                        dist[q] = dist[p] + 1
                        frontier.append(q)
            self._dist[a] = dist
        return self._dist[a].get(b, self.width * self.height)

    def shortest_path(self, a, b):
        """Squares walked through from a to b (a excluded, b included). Ties: the first in N, S, E, W order."""
        path, p = [], a
        while p != b:
            p = min(self.open_neighbors(p), key=lambda q: self.maze_distance(q, b))
            path.append(p)
        return path

    # ----- the hidden ghost -----
    def prior(self):
        """{square: P(the ghost hides there)} before any reading: every open square more than
        NEAR_DISTANCE steps from Pac-Man's start square is equally likely."""
        if self._prior is None:
            ok = [s for s in self.open_squares() if self.maze_distance(self.start_pacman, s) > NEAR_DISTANCE]
            self._prior = {s: 1.0 / len(ok) for s in ok}
        return dict(self._prior)

    def _read_sensors(self, pacman):
        near = self.maze_distance(pacman, self.ghost) <= NEAR_DISTANCE
        values = sample(DETECTOR, self.rng, {"Ghost": near})
        self.truth = values          # what really happened this move (shown in the window)
        return values["Ear"], values["Whiskers"]

    # ----- game -----
    def reset(self):
        self.ghost = self.ghost_rng.choice(sorted(self.prior()))
        self.result, self.score = None, 0
        ear, whiskers = self._read_sensors(self.start_pacman)
        self.state = State(self.start_pacman, self.start_food, ear, whiskers, 0)
        return self.state

    def is_terminal(self, state=None):
        return self.result is not None

    def legal_actions(self, state=None):
        state = state or self.state
        if self.result is not None:
            return []
        return [a for a in ACTIONS if self.next_position(state.pacman, a) not in self.walls]

    def step(self, action):
        s = self.state
        if action not in self.legal_actions(s):
            raise ValueError(f"Illegal action {action!r} at {s.pacman}. Legal: {self.legal_actions(s)}")
        pac = self.next_position(s.pacman, action)
        reward, food = STEP_REWARD, s.food
        if pac == self.ghost:
            reward += CATCH_REWARD
            self.result = "win"
        if self.result is None and s.t + 1 >= self.max_steps:
            self.result = "timeout"
        ear, whiskers = (s.ear, s.whiskers) if self.result else self._read_sensors(pac)
        self.state = State(pac, food, ear, whiskers, s.t + 1)
        self.score += reward
        return self.state, reward, self.result is not None

    def outcome(self):
        return self.result


# ---------------------------------------------------------------------------
# The agents used in the demos. They call YOUR functions to update their belief and to decide.
# ---------------------------------------------------------------------------

def blind_observe(belief, env, pacman, ear, whiskers):
    """The update of a Pac-Man WITHOUT sensors: it ignores Ear and Whiskers and only learns that the
    ghost is not on the square it is standing on (otherwise the game would have ended)."""
    new = {sq: (0.0 if sq == pacman else p) for sq, p in belief.items()}
    total = sum(new.values())
    return {sq: p / total for sq, p in new.items()} if total > 0 else dict(env.prior())


class HuntAgent:
    """Keeps a belief over the ghost's square with `observe` and walks toward the most likely square."""

    def __init__(self, env, observe):
        self.env, self.observe = env, observe
        self.belief, self.last_t = env.prior(), None

    def start(self):
        self.belief, self.last_t = self.env.prior(), None

    def update_belief(self, state):
        if state.t != self.last_t:
            self.belief = self.observe(self.belief, self.env, state.pacman, state.ear, state.whiskers)
            self.last_t = state.t

    def target(self, state):
        b, env = self.belief, self.env
        squares = sorted(sq for sq in b if sq != state.pacman)
        return max(squares, key=lambda sq: (round(b[sq], 12), -env.maze_distance(state.pacman, sq)))

    def get_action(self, state):
        self.update_belief(state)
        nxt = self.env.shortest_path(state.pacman, self.target(state))[0]
        return _action_to(state.pacman, nxt)


def _action_to(a, b):
    for act, (dx, dy) in DIRS.items():
        if (a[0] + dx, a[1] + dy) == b:
            return act
    raise ValueError(f"{b} is not next to {a}")


def play(agent, env):
    """Play one game without a window. Returns (score, outcome, moves)."""
    state = env.reset()
    agent.start()
    while True:
        state, _, done = env.step(agent.get_action(state))
        if done:
            return env.score, env.outcome(), state.t
