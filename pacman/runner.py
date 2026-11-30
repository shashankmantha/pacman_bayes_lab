"""
Runs one or more Pac-Men ("lanes") side by side, with or without a window.

The game and the agents use their own random-number streams, so the numbers printed in the
terminal are the same whether you watch every move, fast-forward, skip, or close the window.
"""
import time


class Lane:
    """One agent playing on one board."""

    def __init__(self, name, agent, env, seed=0):
        self.name, self.agent, self.env = name, agent, env
        self.scores, self.outcomes, self.moves = [], [], []
        self.state = None               # None = start a new game on the next step
        self.view_state = None
        self.last_action = None
        self.games_in_phase = 0
        self.target = 0
        self.caption = None
        self.message = ""

    def finished(self):
        return self.games_in_phase >= self.target

    def step(self):
        """One move. Returns True if that move ended a game."""
        if self.state is None:
            self.state = self.env.reset()
            self.agent.start()
            self.last_action = None
            self.agent.update_belief(self.state)
        action = self.agent.get_action(self.state)
        self.state, _, done = self.env.step(action)
        self.last_action, self.view_state = action, self.state
        if done:
            self.scores.append(self.env.score)
            self.outcomes.append(self.env.outcome())
            self.moves.append(self.state.t)
            self.games_in_phase += 1
            self.state = None
            return True
        self.agent.update_belief(self.state)
        return False

    def play_rest_of_game(self):
        while not self.step():
            pass


def run_phase(lanes, games, display=None, watch=True, banner="", on_game=None, speed=None):
    """Play `games` games in every lane. watch: start by showing every move (True) or fast-forwarding."""
    if isinstance(lanes, Lane):
        lanes = [lanes]
    for lane in lanes:
        lane.target, lane.games_in_phase = games, 0

    def ended(lane):
        if on_game:
            on_game(lane)

    if display is not None and not display.closed:
        display.begin_phase(lanes, banner, watch, speed)
    while not all(l.finished() for l in lanes):
        if display is None or display.closed or display.skipping:
            for lane in lanes:
                while not lane.finished():
                    lane.play_rest_of_game()
                    ended(lane)
            break
        if display.paused:
            display.wait(0.05)
            continue
        if display.fast:
            t0 = time.time()
            for lane in lanes:
                if not lane.finished():
                    lane.play_rest_of_game()
                    ended(lane)
                    lane.caption = f"game {len(lane.scores)}: {WORD[lane.env.mode][lane.outcomes[-1]]}"
            display.draw(lanes)
            display.wait(max(0.0, display.fast_delay - (time.time() - t0)))
        else:
            any_ended = False
            for lane in lanes:
                lane.caption = None
                if not lane.finished():
                    if lane.step():
                        any_ended = True
                        ended(lane)
            display.draw(lanes)
            display.wait(max(4 * display.delay, 0.5) if any_ended and display.delay > 0 else display.delay)
    if display is not None and not display.closed:
        display.draw(lanes)


WORD = {"hunt": {"win": "caught it", "timeout": "out of time", "lose": "lost"}}


def finish(display, lanes, message):
    """Keep the window open on the last positions so the student can look at it."""
    if display is None or display.closed:
        return
    display.draw(lanes if isinstance(lanes, list) else [lanes])
    display.hold(message)
