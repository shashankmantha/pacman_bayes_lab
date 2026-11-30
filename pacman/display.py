"""
The game window (Tkinter, part of the Python standard library) and a text-mode fallback.

Window controls
    Space          pause / resume
    Left / Right   slower / faster
    F              fast-forward (show only the end of each game) / watch every move
    B              belief overlay on / off: each square is colored by the chance that the
                   ghost hides there (dark = unlikely, bright = likely)
    H              show / hide where the ghost really is
    G              guide on / off: the strip under the boards that explains the screen
    S              skip to the end of this phase
    Q or Esc       quit
"""
import math
import os
import time

from .network import NEAR_DISTANCE, DETECTOR

SPEEDS = [1.0, 0.5, 0.3, 0.15, 0.08, 0.04, 0.02, 0.0]
SPEED_NAMES = ["very slow", "slow", "relaxed", "normal", "quick", "fast", "very fast", "no delay"]
FAST_DELAYS = [1.0, 0.6, 0.4, 0.25, 0.15, 0.08, 0.03, 0.0]   # pause between games when fast-forwarding
DEFAULT_SPEED = 3
HEADING = {"East": 35, "North": 125, "West": 215, "South": 305, None: 35}

UI_BG, UI_FG, UI_DIM = "#202028", "#ececf1", "#9a9aa8"
GUIDE_BG = "#2a2a34"
CHART_H = 90
WALL, FOOD, PACMAN, GHOST, TRUE_GHOST = "#3a3aff", "#ffffff", "#ffff00", "#3355ff", "#66e0ff"


BRIGHT_AT = 0.20      # a square with this chance (or more) of hiding the ghost is drawn bright yellow


def belief_color(t):
    """t in [0, 1] (chance / BRIGHT_AT, capped at 1) -> black, dark red, orange, yellow."""
    t = max(0.0, min(1.0, t)) ** 0.5
    if t < 0.5:
        u = t / 0.5
        r, g, b = int(20 + 170 * u), int(10 + 20 * u), 20
    else:
        u = (t - 0.5) / 0.5
        r, g, b = int(190 + 65 * u), int(30 + 190 * u), int(20 + 40 * u)
    return f"#{r:02x}{g:02x}{b:02x}"


def safe_belief(lane):
    b = getattr(lane.agent, "belief", None)
    return b if isinstance(b, dict) else {}


def reading_text(state):
    if state is None:
        return ""
    return (f"Ear: {'RATTLE' if state.ear else 'quiet'}    "
            f"Whiskers: {'RATTLE' if state.whiskers else 'quiet'}")


def lane_stats(lane):
    n = len(lane.scores)
    lines = [f"games played {n:3d}   this phase {lane.games_in_phase}/{lane.target}"]
    if n:
        lines.append(f"caught {lane.outcomes.count('win')}/{n}   average moves {sum(lane.moves) / n:5.1f}")
    else:
        lines.append("no games finished yet")
    b = safe_belief(lane)
    if b:
        top = max(b.values())
        likely = sum(1 for p in b.values() if p >= 0.01)
        lines.append(f"most likely square {top:5.1%}   squares above 1%: {likely}")
    if lane.message:
        lines.append(lane.message)
    return "\n".join(lines)


GUIDE_SEE = ("Yellow = Pac-Man.\n"
             "Square color = Pac-Man's belief that the ghost hides there: black = ruled out, dark red = "
             "unlikely, bright yellow = 20% or more. Squares at 3% or more show the chance in %.\n"
             "Under the board: this move's sensor readings.\n"
             "Press H to show the real ghost (cyan outline). Pac-Man never sees it.")
GUIDE_SENSORS = ("Ghost = the ghost is at most %d maze steps away.\n"
                 "A rattle happens with chance 0.90 if a ghost is near (0.95 if a fruit is bouncing too), "
                 "0.30 if only a fruit, 0.01 if neither. P(fruit) = 0.20.\n"
                 "Ear hears a rattle 90%% of the time and imagines one 5%% of the time.\n"
                 "Whiskers feel a rattle 70%% of the time and imagine one 1%% of the time." % NEAR_DISTANCE)
GUIDE_MATH = {
    "hunt": ("After every move (Bayes' rule):",
             "P(X=s | reading) = α · P(X=s) · P(reading | near(s))\n"
             "near(s) = maze_distance(Pac-Man, s) <= %d" % NEAR_DISTANCE,
             "Squares that explain the reading well get brighter, the rest darker, then everything is "
             "rescaled (α) to add up to 1. Pac-Man's own square drops to 0. It walks toward the brightest "
             "square."),
}


# ---------------------------------------------------------------------------
# Tkinter window
# ---------------------------------------------------------------------------

class TkDisplay:
    def __init__(self, title="COMP 469 Pac-Man: Bayes nets", speed=DEFAULT_SPEED):
        import tkinter as tk
        self.tk = tk
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=UI_BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.closed = self.paused = self.fast = self.skipping = False
        self.show_belief, self.show_ghost, self.show_guide = True, False, True
        self.speed_i = speed
        self.panes, self.lanes_key, self.cell, self.lanes = [], None, 36, None
        self.mid_run = self.finished = False
        self.guide_auto_hidden = self.guide_user_set = False

        self.banner = tk.Label(self.root, text="", font=("Helvetica", 13, "bold"), fg=UI_FG, bg=UI_BG,
                               justify="left", anchor="w", wraplength=1050)
        self.banner.pack(fill="x", padx=12, pady=(10, 4))
        self.pane_frame = tk.Frame(self.root, bg=UI_BG)
        self.pane_frame.pack(padx=8, pady=4)
        self.guide = tk.Frame(self.root, bg=UI_BG)
        self.guide.pack(padx=8, pady=(4, 0))
        bar = self.bar = tk.Frame(self.root, bg=UI_BG)
        bar.pack(pady=(6, 2))
        self.b_pause = tk.Button(bar, text="Pause", width=8, command=self.toggle_pause)
        self.b_fast = tk.Button(bar, text="Fast-forward", width=16, command=self.toggle_fast)
        self.b_belief = tk.Button(bar, text="Beliefs: on", width=11, command=self.toggle_belief)
        self.b_ghost = tk.Button(bar, text="Ghost: hidden", width=13, command=self.toggle_ghost)
        self.b_guide = tk.Button(bar, text="Guide: on", width=10, command=self.press_guide)
        for b in (self.b_pause, tk.Button(bar, text="Slower", width=7, command=self.slower),
                  tk.Button(bar, text="Faster", width=7, command=self.faster), self.b_fast, self.b_belief,
                  self.b_ghost, self.b_guide, tk.Button(bar, text="Skip phase >>", width=13, command=self.skip),
                  tk.Button(bar, text="Quit", width=6, command=self.close)):
            b.pack(side="left", padx=3)
        self.status = tk.Label(self.root, text="", font=("Helvetica", 10), fg=UI_DIM, bg=UI_BG)
        self.status.pack()
        tk.Label(self.root, text="Keys: Space pause   Left/Right speed   F fast-forward   B beliefs   "
                                 "H show ghost   G guide   S skip   Q quit",
                 font=("Helvetica", 9), fg=UI_DIM, bg=UI_BG).pack(pady=(0, 8))
        for keys, fn in ((("<space>",), self.toggle_pause), (("<Left>", "<minus>"), self.slower),
                         (("<Right>", "<plus>", "<equal>"), self.faster), (("f", "F"), self.toggle_fast),
                         (("b", "B"), self.toggle_belief), (("h", "H"), self.toggle_ghost),
                         (("g", "G"), self.press_guide), (("s", "S"), self.skip),
                         (("q", "Q", "<Escape>"), self.close)):
            for k in keys:
                self.root.bind(k, lambda e, fn=fn: fn())
        self._update_status()
        self._pump()

    # ----- controls -----
    @property
    def delay(self):
        return SPEEDS[self.speed_i]

    @property
    def fast_delay(self):
        return FAST_DELAYS[self.speed_i]

    def toggle_pause(self):
        self.paused = not self.paused
        self._update_status()

    def slower(self):
        self.speed_i = max(0, self.speed_i - 1)
        self._update_status()

    def faster(self):
        self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
        self._update_status()

    def toggle_fast(self):
        self.fast = not self.fast
        self._update_status()

    def _redraw(self):
        if self.lanes and not self.closed:
            self._render(self.lanes)

    def toggle_belief(self):
        self.show_belief = not self.show_belief
        self._update_status()
        self._redraw()

    def toggle_ghost(self):
        self.show_ghost = not self.show_ghost
        self._update_status()
        self._redraw()

    def press_guide(self):
        self.guide_user_set, self.guide_auto_hidden = True, False
        self.toggle_guide()

    def toggle_guide(self):
        self.show_guide = not self.show_guide
        if self.show_guide:
            self.guide.pack(padx=8, pady=(4, 0), before=self.bar)
        else:
            self.guide.pack_forget()
        self._update_status()

    def _fit_screen(self):
        if self.guide_user_set or not self.show_guide:
            return
        self.root.update_idletasks()
        if self.root.winfo_reqheight() > self.root.winfo_screenheight() - 80:
            self.guide_auto_hidden = True
            self.toggle_guide()

    def skip(self):
        self.skipping, self.paused = True, False
        self._update_status()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass
        if self.mid_run:
            print("Window closed: the program keeps running without graphics (the numbers do not change).")

    def _update_status(self):
        if self.closed:
            return
        mode = ("skipping to the end of this phase" if self.skipping else
                "fast-forward: only the end of each game (press F to watch every move)" if self.fast
                else "watching every move")
        fit = "   |   guide hidden to fit your screen (press G to show it)" if self.guide_auto_hidden else ""
        if self.finished:
            text = "Finished. The window stays open so you can look at it (B, H and G still work)." + fit
        else:
            text = (f"Speed: {SPEED_NAMES[self.speed_i]}   |   {mode}" + ("   |   PAUSED" if self.paused else "")
                    + fit)
        self.status.config(text=text)
        self.b_pause.config(text="Resume" if self.paused else "Pause")
        self.b_fast.config(text="Watch every move" if self.fast else "Fast-forward")
        self.b_belief.config(text=f"Beliefs: {'on' if self.show_belief else 'off'}")
        self.b_ghost.config(text=f"Ghost: {'shown' if self.show_ghost else 'hidden'}")
        self.b_guide.config(text=f"Guide: {'on' if self.show_guide else 'off'}")

    def _pump(self):
        if self.closed:
            return
        try:
            self.root.update()
        except self.tk.TclError:
            self.closed = True

    def wait(self, seconds):
        end = time.time() + seconds
        while True:
            self._pump()
            left = end - time.time()
            if self.closed or left <= 0:
                return
            time.sleep(min(0.02, left))

    # ----- phases -----
    def begin_phase(self, lanes, banner, watch=True, speed=None):
        if self.closed:
            return
        self.mid_run = True
        key = tuple(id(l) for l in lanes)
        if key != self.lanes_key:
            self._build(lanes)
            self.lanes_key = key
        self.banner.config(text=banner)
        self.fast, self.skipping, self.paused = not watch, False, False
        if speed is not None:
            self.speed_i = speed
        self._update_status()

    def hold(self, message="Done. Close the window (or press Q) to exit."):
        if self.closed:
            return
        self.mid_run = False
        self.finished, self.paused, self.fast, self.skipping = True, False, False, False
        self.banner.config(text=message)
        self._update_status()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        self.closed = True

    def _build(self, lanes):
        tk = self.tk
        for w in self.pane_frame.winfo_children():
            w.destroy()
        n = len(lanes)
        self.cell = min(max(22, min(48, 1120 // (n * l.env.width), 400 // l.env.height)) for l in lanes)
        self.panes = []
        for i, lane in enumerate(lanes):
            env, c = lane.env, self.cell
            f = tk.Frame(self.pane_frame, bg=UI_BG)
            f.grid(row=0, column=i, padx=10, sticky="n")
            tk.Label(f, text=lane.name, font=("Helvetica", 12, "bold"), fg=UI_FG, bg=UI_BG).pack()
            bw, bh = c * env.width, c * env.height + 46
            board = tk.Canvas(f, width=bw, height=bh, bg="black", highlightthickness=0)
            board.pack()
            cw = max(bw, 300)
            chart = tk.Canvas(f, width=cw, height=CHART_H, bg="#111118", highlightthickness=0)
            chart.pack(pady=(6, 2))
            stats = tk.Label(f, text="", font=("Courier", 10), fg=UI_FG, bg=UI_BG, justify="left", anchor="w")
            stats.pack(fill="x")
            self._draw_walls(board, env, c)
            self.panes.append({"board": board, "chart": chart, "stats": stats, "cw": cw})
        self._build_guide(lanes)
        self._fit_screen()
        self._pump()

    def _build_guide(self, lanes):
        tk = self.tk
        for w in self.guide.winfo_children():
            w.destroy()
        col_w = 330

        def column(i, title):
            f = tk.Frame(self.guide, bg=GUIDE_BG, padx=10, pady=6)
            f.grid(row=0, column=i, sticky="nsew", padx=3)
            tk.Label(f, text=title, font=("Helvetica", 11, "bold"), fg=UI_FG, bg=GUIDE_BG, anchor="w").pack(fill="x")
            return f

        def body(parent, text, font=("Helvetica", 10), fg=UI_FG, wrap=col_w):
            tk.Label(parent, text=text, font=font, fg=fg, bg=GUIDE_BG, justify="left", anchor="w",
                     wraplength=wrap).pack(fill="x", pady=(2, 0))

        see = column(0, "What you see")
        scale = tk.Canvas(see, width=col_w, height=28, bg=GUIDE_BG, highlightthickness=0)
        scale.pack(anchor="w", pady=(2, 0))
        for i in range(60):
            x = 2 + i * (col_w - 4) / 60
            scale.create_rectangle(x, 2, x + (col_w - 4) / 60 + 1, 13, fill=belief_color((i + 0.5) / 60), outline="")
        for x, text, anchor in ((2, "0% (ruled out)", "w"), (2 + (col_w - 4) * 0.05 / BRIGHT_AT, "5%", "center"),
                                (col_w - 2, "20% or more", "e")):
            scale.create_text(x, 21, text=text, anchor=anchor, fill=UI_DIM, font=("Helvetica", 8))
        body(see, GUIDE_SEE)
        body(column(1, "Pac-Man's sensors"), GUIDE_SENSORS)
        math_col = column(2, "The math")
        for mode in dict.fromkeys(l.env.mode for l in lanes):
            title, formula, meaning = GUIDE_MATH[mode]
            body(math_col, title, font=("Helvetica", 10, "bold"), fg=UI_DIM)
            body(math_col, formula, font=("Courier", 10), fg="#ffee66", wrap=0)
            body(math_col, meaning)

    # ----- drawing -----
    def _draw_walls(self, cv, env, c):
        for (x, y) in env.walls:
            for (dx, dy) in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                if (nx, ny) in env.walls or not (0 <= nx < env.width and 0 <= ny < env.height):
                    continue
                if dx == 0:
                    yy = (y + (1 if dy > 0 else 0)) * c
                    cv.create_line(x * c, yy, (x + 1) * c, yy, fill=WALL, width=2)
                else:
                    xx = (x + (1 if dx > 0 else 0)) * c
                    cv.create_line(xx, y * c, xx, (y + 1) * c, fill=WALL, width=2)

    def _ghost(self, cv, x, y, c, color, outline_only=False):
        cx, cy, r = (x + 0.5) * c, (y + 0.5) * c, 0.38 * c
        pts = []
        for i in range(13):
            t = math.pi - i * math.pi / 12
            pts += [cx + r * math.cos(t), cy - 0.05 * c - r * math.sin(t)]
        pts += [cx + r, cy + 0.38 * c, cx + r / 2, cy + 0.26 * c, cx, cy + 0.38 * c,
                cx - r / 2, cy + 0.26 * c, cx - r, cy + 0.38 * c]
        if outline_only:
            cv.create_polygon(pts, fill="", outline=color, width=2, tags="dyn")
            return
        cv.create_polygon(pts, fill=color, outline="", tags="dyn")
        for ex in (-0.14, 0.14):
            ox, oy = cx + ex * c, cy - 0.08 * c
            cv.create_oval(ox - 0.11 * c, oy - 0.11 * c, ox + 0.11 * c, oy + 0.11 * c, fill="white", outline="", tags="dyn")
            cv.create_oval(ox - 0.02 * c, oy - 0.05 * c, ox + 0.08 * c, oy + 0.05 * c, fill="#1a1aff", outline="", tags="dyn")

    def _draw_board(self, pane, lane):
        cv, c, env = pane["board"], self.cell, lane.env
        st = lane.view_state or env.state
        cv.delete("dyn")
        if st is None:
            return
        font = ("Helvetica", max(7, c // 3))
        b = safe_belief(lane)
        if self.show_belief and b:
            for (x, y), p in b.items():
                if p <= 0:
                    continue
                cv.create_rectangle(x * c + 1, y * c + 1, (x + 1) * c - 1, (y + 1) * c - 1,
                                    fill=belief_color(p / BRIGHT_AT), outline="", tags="dyn")
                if c >= 24 and p >= 0.03:          # label only the squares where the belief has gathered
                    ink = "#000000" if p / BRIGHT_AT > 0.3 else "#d8d8d8"
                    cv.create_text((x + 0.5) * c, (y + 0.5) * c, text=f"{100 * p:.0f}",
                                   fill=ink, font=font, tags=("dyn", "num"))
        for (x, y) in st.food:
            r = 0.1 * c
            cv.create_oval((x + 0.5) * c - r, (y + 0.5) * c - r, (x + 0.5) * c + r, (y + 0.5) * c + r,
                           fill=FOOD, outline="", tags="dyn")
        caught = env.result is not None and env.ghost == st.pacman
        if env.ghost is not None and (self.show_ghost or caught):
            gx, gy = env.ghost
            if caught:
                self._ghost(cv, gx, gy, c, GHOST)
            else:
                self._ghost(cv, gx, gy, c, TRUE_GHOST, outline_only=True)
        px, py = st.pacman
        r = 0.4 * c
        cv.create_arc((px + 0.5) * c - r, (py + 0.5) * c - r, (px + 0.5) * c + r, (py + 0.5) * c + r,
                      start=HEADING.get(lane.last_action, 35), extent=290, fill=PACMAN, outline="", tags="dyn")
        cv.tag_raise("num")
        top_line = lane.caption or f"move {st.t}   SCORE: {env.score}" + (
            {"win": "   CAUGHT THE GHOST", "timeout": "   OUT OF TIME"}.get(env.result, "")
            if env.result else "")
        cv.create_text(env.width * c / 2, env.height * c + 14, text=top_line, fill="#ffee66",
                       font=("Times", 15, "bold"), tags="dyn")
        sub = reading_text(st)
        if self.show_ghost and env.truth and not lane.caption:
            t = env.truth
            sub += f"      (truth: ghost {'near' if t['Ghost'] else 'far'}, fruit {'yes' if t['Fruit'] else 'no'}, " \
                   f"rattle {'yes' if t['Rattle'] else 'no'})"
        cv.create_text(env.width * c / 2, env.height * c + 34, text=sub, fill=UI_FG,
                       font=("Helvetica", 10), tags="dyn")

    def _draw_chart(self, pane, lane):
        cv, W, H = pane["chart"], pane["cw"], CHART_H
        cv.delete("all")
        cv.create_text(6, 9, text="moves needed to catch the ghost, per game",
                       anchor="w", fill=UI_DIM, font=("Helvetica", 9))
        vals = lane.moves
        if not vals:
            cv.create_text(W / 2, H / 2 + 6, text="no games yet", fill=UI_DIM, font=("Helvetica", 9))
            return
        L, R, T, B = 34, 6, 20, 6
        lo, hi = 0, max(vals)
        ymap = lambda v: T + (hi - v) / ((hi - lo) or 1) * (H - T - B)
        cv.create_line(L, ymap(0), W - R, ymap(0), fill="#55555f")
        cv.create_text(L - 4, ymap(hi), text=f"{hi:.0f}", anchor="e", fill=UI_DIM, font=("Helvetica", 8))
        cv.create_text(L - 4, ymap(0), text="0", anchor="e", fill=UI_DIM,
                       font=("Helvetica", 8))
        n = len(vals)
        bw = (W - L - R) / max(n, 20)
        for i, v in enumerate(vals):
            x0 = L + i * bw
            col = "#ffd400"
            cv.create_rectangle(x0 + 1, min(ymap(0), ymap(v)), x0 + max(2, bw - 1), max(ymap(0), ymap(v)),
                                fill=col, outline="")

    def draw(self, lanes):
        if self.closed:
            return
        self._render(lanes)
        self._pump()

    def _render(self, lanes):
        self.lanes = lanes
        for pane, lane in zip(self.panes, lanes):
            self._draw_board(pane, lane)
            self._draw_chart(pane, lane)
            pane["stats"].config(text=lane_stats(lane))


# ---------------------------------------------------------------------------
# Text mode (--text)
# ---------------------------------------------------------------------------

class TextDisplay:
    closed = False
    paused = False

    def __init__(self, speed=DEFAULT_SPEED):
        self.speed_i, self.fast, self.skipping = speed, False, False
        self.banner = ""
        if os.name == "nt":
            os.system("")      # turn on ANSI escape codes in the Windows console

    @property
    def delay(self):
        return max(SPEEDS[self.speed_i], 0.05)

    fast_delay = 0

    def begin_phase(self, lanes, banner, watch=True, speed=None):
        self.fast, self.skipping = not watch, False
        if speed is not None:
            self.speed_i = speed
        print("\n" + banner + ("\n(press Ctrl+C to fast-forward this phase)" if watch else ""), flush=True)
        self.banner = banner

    def hold(self, message="Done."):
        print(message)

    def wait(self, seconds):
        try:
            time.sleep(seconds)
        except KeyboardInterrupt:
            self.fast = True

    def _render(self, lane):
        env = lane.env
        st = lane.view_state or env.state
        b = safe_belief(lane)
        top = max(b.values()) if b else 0
        rows = []
        for y in range(env.height):
            row = ""
            for x in range(env.width):
                p = (x, y)
                if p in env.walls:
                    ch = "#"
                elif st and p == st.pacman:
                    ch = "P"
                elif top and b.get(p, 0) > 0.001:
                    ch = str(min(9, int(10 * b[p] / top)))
                elif st and p in st.food:
                    ch = "."
                else:
                    ch = " "
                row += ch
            rows.append(row)
        return [lane.name, *rows, f"move {st.t if st else 0}  SCORE: {env.score}", reading_text(st),
                "digits = belief (9 = most likely square)"]

    def draw(self, lanes):
        if self.fast or self.skipping:
            return
        blocks = [self._render(l) for l in lanes]
        width = [max(len(s) for s in b) + 4 for b in blocks]
        lines = []
        for i in range(max(len(b) for b in blocks)):
            lines.append("".join((b[i] if i < len(b) else "").ljust(w) for b, w in zip(blocks, width)))
        print("\033[2J\033[H" + self.banner + "\n\n" + "\n".join(lines), flush=True)
