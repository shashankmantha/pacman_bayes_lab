# Project: Pac-Man Hunts an Invisible Ghost with Bayes Nets

COMP 469 Introduction to Artificial Intelligence, CSU Channel Islands
Textbook: Russell & Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., **Chapters 12 and 13**

**Points:** 100 (8 questions: 77 checked by the autograder, 23 for written answers)
**Submit:** the four `part*.py` files (zip the whole folder if that is easier)

A ghost is hiding somewhere in the maze, and Pac-Man cannot see it. All Pac-Man has are two noisy sensors: an **Ear** that sometimes hears a rattle in the walls, and **Whiskers** that sometimes feel one. A rattle can mean a ghost is near, or just a bouncing fruit, and the sensors sometimes imagine things. In the guided lab you built Bayes nets by hand. In this project you build the same tools as code and put them inside Pac-Man: first a probability table, then a Bayes net for the detector, then exact inference, and finally a live map of where the ghost probably is, which Pac-Man uses to hunt it down. You watch the last part in a game window that colors each square by its chance of hiding the ghost.

## Why this project matters

### The problem every intelligent agent faces

An intelligent agent almost never sees the whole truth. A self-driving car cannot see around the corner, a doctor cannot see inside the patient, a rescue team cannot see the person lost at sea, and Pac-Man cannot see the ghost. What the agent gets is **clues**, and clues are unreliable: Pac-Man's Ear sometimes hears a rattle that is not there, and a real rattle may come from a fruit instead of a ghost. Every such agent has to answer the same question:

> *Given what I have sensed so far, what is probably true, and what should I do next?*

Bayesian networks are the tool that made this question answerable, correctly and on real problems. That is why they are a cornerstone of modern AI, and it is what this project is really about.

### Why Bayes nets are a cornerstone of AI

1. **They replace "true or false" with "how likely".** Early AI systems (the expert systems of the 1970s and 80s) were built from if-then rules, and they broke as soon as a clue was unreliable. A Bayes net gives every possibility a probability and updates it as evidence arrives. Pac-Man never *knows* where the ghost is; it holds a belief about every square, and that belief is what it acts on.
2. **They make probability affordable.** A single table over every combination of variables doubles in size with each yes/no variable you add: 30 variables already need over a billion rows. A Bayes net splits that table into small local tables, one per variable, using *conditional independence*: each variable only needs to know about its parents. This idea, developed by Judea Pearl in the 1980s (Turing Award, 2011), is what turned probability from a nice theory into something a computer can run.
3. **One model works in both directions.** The detector network is written the way the world works, from cause to effect: a ghost makes the walls rattle, a rattle makes the Ear hear something. Pac-Man uses it backwards, from effect to cause: "my Ear heard a rattle, so how likely is a ghost nearby?" The same network does both prediction and diagnosis, with no extra rules.
4. **They get common sense right.** If Pac-Man knows a fruit is bouncing nearby, a rattle should count as weaker evidence of a ghost, because the fruit already explains it. This is called *explaining away*. People reason this way without thinking; rule-based systems got it wrong; a Bayes net gets it right automatically, as you will see in Part 3.
5. **They are explainable.** Every arrow and every number of Pac-Man's detector is in `pacman/network.py`. When the belief changes, you can point to the exact numbers that changed it. Many modern AI models cannot be inspected this way.

### Pac-Man's ghost hunt is a small copy of real systems

What you write in Part 4 (a belief over every location, updated with Bayes' rule after each noisy reading) is the same method behind:

- **Robot localization.** A robot with noisy sensors keeps a probability for every position on its map and updates it after each reading. That is your `observe()`, with the robot's own position as the hidden thing.
- **Search and rescue.** Searchers keep a probability map of where a missing ship or person could be. Searching an area and finding nothing lowers its probability, which is exactly what the Pac-Man without sensors does. This method found the wreck of Air France flight 447 in 2011 after two years of failed searches, and the U.S. Coast Guard plans its searches at sea with software built on it.
- **Medical diagnosis.** Diagnosis systems reason from symptoms (the readings) back to diseases (the hidden cause), just as Pac-Man reasons from rattles back to the ghost.
- **Spam filters, speech recognition, GPS tracking.** Naive Bayes spam filters, hidden Markov models and Kalman filters are all Bayes nets, or Bayes nets repeated over time (Chapter 14).

The guided lab's section 17 tells this story in more detail.

### What this project teaches

In the guided lab you did each calculation by hand for one small network. Here you write the code that does it for any network, and then let an agent use it. Each part adds one layer, and each layer is used by the next:

| Part | You write | The idea you learn | Where it shows up in real AI |
|---|---|---|---|
| 1 | `normalize`, `conditional` | A belief is a probability distribution. You answer questions by keeping the rows that match the evidence and rescaling. | The base of all probabilistic reasoning, and the reason one big table does not scale |
| 2 | `node_probability`, `joint_probability`, `count_parameters` | A Bayes net stores the same distribution as small tables, multiplied together. Conditional independence decides how many numbers you need. | How knowledge is stored compactly in diagnosis and expert systems |
| 3 | `enumeration_ask`, `multiply`, `sum_out` | Exact inference: answer any question P(X given evidence). Variable elimination gets the same answer far faster, and the order you eliminate in matters. | The inference engines inside Bayes net software, and message passing in phone and Wi-Fi decoders |
| 4 | `sensor_likelihood`, `observe` | Bayes' rule as a **belief update**: multiply each possibility by how well it explains the reading, then normalize. Repeat after every reading. | Robot localization, tracking, search and rescue |

By the end of the project you should be able to:

- Explain why an agent that reasons with probabilities beats one that only knows true and false, using what you saw in the game.
- Build a Bayes net from a story, compute any joint probability with it, and count how many numbers it saves over a full table.
- Answer any query on a Bayes net exactly, and explain why variable elimination is faster than listing every case.
- Recognize explaining away when it happens and explain why it happens.
- Turn a sensor model into a belief over a whole world, update it after every reading, and measure, in moves saved, how much the sensors are worth.

**The one idea to take away.** Every time `observe()` runs, Pac-Man does what every Bayesian agent does: it starts from what it already believed, weighs each possibility by how well it explains what was just sensed, and rescales so the beliefs add up to 1. A robot finding its place on a map, a doctor reading a test result and a search team ruling out an area of ocean are all doing the same calculation.

**Where this leads.** In this project the ghost never moves. In Chapter 14 it moves, and the same update, combined with a model of how the ghost moves, becomes a hidden Markov model filter. In Chapter 16 the belief is combined with costs and rewards so the agent can choose the best action, not just walk to the most likely square.

## Setup (do this before you start)

You need Python 3.9 or newer with Tkinter (the standard GUI library). No other packages, so there is nothing to `pip install`.

### Step 1. Unzip and open a terminal in the lab folder

Unzip `pacman_bayes_lab.zip`. You get a folder `pacman_bayes_lab` with `README.md`, `autograder.py`, four `part*.py` files and a `pacman` folder. Open a terminal **inside that folder**:

| System | How |
|---|---|
| Windows | Open the folder in File Explorer, right-click an empty spot, choose **Open in Terminal**. (Or click the address bar, type `cmd`, press Enter.) |
| macOS | Open **Terminal**, type `cd ` (with a space after it), drag the `pacman_bayes_lab` folder into the Terminal window, press Return. |
| Linux | Right-click inside the folder, choose **Open in Terminal**. Or: `cd ~/Downloads/pacman_bayes_lab` |

Check that you are in the right place: `dir` (Windows) or `ls` (macOS, Linux) must list `autograder.py` and `part1_tables.py`. **Run every command in this README from this folder.** If you unzipped into a folder that contains another `pacman_bayes_lab` folder, `cd pacman_bayes_lab` once more.

### Step 2. Find your Python command

| System | Type this | Check the version |
|---|---|---|
| Windows | `py` (or `python`) | `py --version` |
| macOS, Linux | `python3` | `python3 --version` |

The version must be 3.9 or newer. **This README writes `python`; type `py` or `python3` instead if that is your command.** For example, on a Mac `python autograder.py` becomes `python3 autograder.py`.

- Windows: if `py` is not found or `python` opens the Microsoft Store, Python is not installed. Install it from [python.org](https://www.python.org/downloads/) and tick **Add python.exe to PATH** in the installer.
- macOS: install Python from [python.org](https://www.python.org/downloads/). The `python3` that comes with Apple's developer tools has an old Tkinter that can show a blank window.

### Step 3. Check that Tkinter works

Run `python -m tkinter` (`py -m tkinter` on Windows, `python3 -m tkinter` on macOS and Linux). A small window should open; close it. If you get an error instead:

| System | Install Tkinter |
|---|---|
| Windows, or macOS with the python.org installer | Already included. If it is missing, rerun the installer, choose **Modify**, tick **tcl/tk and IDLE** |
| macOS with Homebrew Python | `brew install python-tk` |
| Ubuntu / Debian / Kali | `sudo apt install python3-tk` |

Parts 1 to 3 print to the terminal only. Part 4 opens the game window.

### Step 4. Do not run the lab inside a virtual environment

| How you run it | What you get |
|---|---|
| **Not in a virtual environment** (normal terminal) | The game window opens. **This is the way to run the lab.** |
| **Inside a virtual environment** (your prompt starts with `(.venv)` or similar) | Usually **no game window**: Part 4 stops with `Could not open the game window`. A venv often uses a Python without Tkinter. |

If your prompt starts with `(.venv)`, type `deactivate` and run the part again. In VS Code, the **Run** button uses the interpreter shown in the bottom-right corner, which may be a venv; typing the commands in the terminal avoids that.

(If you really want to use a venv: Tkinter must be installed for the venv's Python version. With the venv active, run `python --version`; if it says 3.13, install `sudo apt install python3.13-tk`.)

### Step 5. Check that everything is ready

```
python part1_tables.py
python autograder.py
```

Before you write any code this is what you should see:

- `part1_tables.py`: the logged table, then `Not written yet: normalize() in part1_tables.py, line 126  (Task 1.1).` That is expected: it means Python and the lab files work, and it tells you exactly where your first task is.
- `autograder.py`: a list of unchecked boxes ending in `Auto-graded points: 0/77`.

If Part 4 stops with `Could not open the game window`, Tkinter is missing for the Python you used. The message prints the exact command to install it; do that and run the part again.

## How to work

Do the parts in order, and the tasks inside each part in order. Each part is one file:

| Part | File | AIMA 4e | Questions | Points |
|---|---|---|---|---|
| 1 | `part1_tables.py` | §12.2 to 12.3 full joint table, marginalizing, normalizing | Q1, Q2 | 16 |
| 2 | `part2_network.py` | §13.1 to 13.2 Bayes net, joint probability, parameters, independence | Q3, Q4 | 23 |
| 3 | `part3_inference.py` | §13.3 enumeration, variable elimination, explaining away | Q5, Q6 | 32 |
| 4 | `part4_ghost_hunt.py` | §13.2 to 13.3 sensor model, Bayes' rule over the whole maze | Q7, Q8 | 29 |

### What a part file looks like

Every part file is laid out the same way, from top to bottom:

1. **Your TODO list for this part.** A checklist of the tasks (Task 1.1, Task 1.2, ...) with their points.
2. **NOTES.** The ideas and formulas the tasks need, with worked examples. Read these first. They end with **WHY THIS MATTERS IN AI**: where the idea of this part is used in real AI systems.
3. **A box for each task**, titled `TODO Task 1.1` and so on. It says **WHAT IT DOES**, gives an **EXAMPLE** of the right answer, lists the **STEPS**, tells you how to **CHECK IT**, and explains **WHY IT MATTERS**: what the function you are about to write is really doing.
4. **The function you write.** The steps are repeated inside it, right where you type, above this line:
   ```python
   raise NotImplementedError   # <-- TODO: delete this line and write your code here
   ```
   Delete that line and write your code in its place, below the step comments (you can keep the comments).
5. **A box for the written answer** (Parts 2 to 4), then the `ANSWER_Q...` string with empty `(a)`, `(b)`, ... lines for you to fill in.
6. **The demo** at the bottom. You run it, but you do not change it. Its output ends with **What to notice**: read it, because the written questions build on it.

To jump to your next job, search the file for `TODO Task` (Ctrl+F, or Cmd+F on a Mac).

### The routine for every task

1. Read the task's box: WHAT IT DOES and the EXAMPLE.
2. Go to the function, follow the STEPS, and replace the `raise NotImplementedError` line with your code.
3. Check that one question: `python autograder.py -q q1` (the box tells you which question).
4. A `[ ]` means a check failed; the line under it says what went wrong. Fix it and check again until every box is `[x]`.
5. Tick the task in the TODO list at the top of the file and move to the next one.

When all the code tasks of a part pass, run the part (`python part1_tables.py`), check the whole part (`python autograder.py -p 1`), and then do the written task using the numbers the part printed.

## Your TODO list for the whole lab

Copy this list somewhere and tick each task as you finish it.

**Part 1: `part1_tables.py`** (16 points)
- [ ] Task 1.1  write `normalize()` (Q1, 6 points). Check: `python autograder.py -q q1`
- [ ] Task 1.2  write `conditional()` (Q2, 10 points). Check: `python autograder.py -q q2`
- [ ] Task 1.3  run `python part1_tables.py`, then `python autograder.py -p 1` (goal: 16/16)

**Part 2: `part2_network.py`** (23 points)
- [ ] Task 2.1  write `node_probability()` (Q3, with Task 2.2: 12 points)
- [ ] Task 2.2  write `joint_probability()`. Check: `python autograder.py -q q3`
- [ ] Task 2.3  write `count_parameters()` (Q4, 5 points). Check: `python autograder.py -q q4`
- [ ] Task 2.4  run `python part2_network.py`, then `python autograder.py -p 2` (goal: 17/17)
- [ ] Task 2.5  write your answers in `ANSWER_Q4` (6 points, written)

**Part 3: `part3_inference.py`** (32 points). It uses your Part 2 `joint_probability()`, so finish Part 2 first.
- [ ] Task 3.1  write `enumeration_ask()` (Q5, 14 points). Check: `python autograder.py -q q5`
- [ ] Task 3.2  write `multiply()` (Q6, with Task 3.3: 10 points)
- [ ] Task 3.3  write `sum_out()`. Check: `python autograder.py -q q6`
- [ ] Task 3.4  run `python part3_inference.py`, then `python autograder.py -p 3` (goal: 24/24)
- [ ] Task 3.5  write your answers in `ANSWER_Q6` (8 points, written)

**Part 4: `part4_ghost_hunt.py`** (29 points)
- [ ] Task 4.1  write `sensor_likelihood()` (Q7, 8 points). Check: `python autograder.py -q q7`
- [ ] Task 4.2  write `observe()` (Q8, 12 points). Check: `python autograder.py -q q8`
- [ ] Task 4.3  run `python part4_ghost_hunt.py` (the game window opens), then `python autograder.py -p 4` (goal: 20/20)
- [ ] Task 4.4  write your answers in `ANSWER_Q8` (9 points, written)

**Finish:** run `python autograder.py`. It should say `Auto-graded points: 77/77` and `Written answers filled in: 3 of 3`. Then submit the four `part*.py` files.

## The game (Part 4)

Pac-Man has eaten a power pellet and an invisible ghost is frozen somewhere in the maze. Catching it is worth +200 and each move costs 1. After every move Pac-Man reads its sensors, and your `observe()` updates its belief about every square. Pac-Man walks toward the square most likely to hide the ghost.

Two Pac-Men hunt the same ghosts side by side: on the left one that uses its sensors (your code), on the right one without sensors, which only learns that the ghost is not on the squares it has walked over.

## The game window

**Belief overlay** (on by default): every square is colored by Pac-Man's belief that the ghost hides there. Black means ruled out, dark red unlikely, bright yellow 20% or more. Squares with 3% or more show the chance in %. Under each board are the sensor readings of the last move and a chart of the moves Pac-Man needed in each game.

**Guide** (on by default): the strip under the boards explains the screen in three columns:

- **What you see:** the color scale and what the board shows.
- **Pac-Man's sensors:** the numbers in the detector network.
- **The math:** Bayes' rule, the formula your `observe()` uses.

Once you know it, press G to hide the guide and make the window smaller.

| Button | Key | What it does |
|---|---|---|
| Pause / Resume | Space | |
| Slower / Faster | Left / Right | Speed of the moves |
| Fast-forward / Watch every move | F | Play whole games at once, or every move |
| Beliefs: on/off | B | The belief overlay |
| Ghost: hidden/shown | H | Draw the real ghost (cyan outline). Pac-Man never sees it. |
| Guide: on/off | G | The explanation strip under the boards |
| Skip phase >> | S | Finish all remaining games at full speed |
| Quit | Q or Esc | |

Watch a few games move by move, then press F. The numbers printed in the terminal do not depend on what you do in the window: watching, fast-forwarding, skipping or closing the window gives the same results.

Command-line options for Part 4:

```
python part4_ghost_hunt.py --speed 5        # start faster (0 = very slow ... 7 = no delay)
python part4_ghost_hunt.py --no-graphics    # no window: just print the results (a few seconds)
python part4_ghost_hunt.py --text           # draw the board in the terminal
```

## Files

| File | What it is | Edit? |
|---|---|---|
| `part1_tables.py` ... `part4_ghost_hunt.py` | Notes, your code and your written answers | **Yes, these are what you submit** |
| `autograder.py` | Checks your code | No |
| `pacman/` | The game, the detector network, the window and the tests | No (but `pacman/network.py` is worth a look in Part 2) |

## Grading

| Question | Part | Auto-graded | Written | Total |
|---|---|---|---|---|
| Q1 Normalize | 1 | 6 | | 6 |
| Q2 Conditional probability from a joint table | 1 | 10 | | 10 |
| Q3 Joint probability from a Bayes net | 2 | 12 | | 12 |
| Q4 Parameters and independence | 2 | 5 | 6 | 11 |
| Q5 Inference by enumeration | 3 | 14 | | 14 |
| Q6 Variable elimination | 3 | 10 | 8 | 18 |
| Q7 The sensor model | 4 | 8 | | 8 |
| Q8 Tracking the ghost | 4 | 12 | 9 | 21 |
| **Total** | | **77** | **23** | **100** |

Your instructor grades with an untouched copy of the autograder, so editing it does not change your grade. Written answers: 2 to 5 sentences per letter, and full credit needs the reason **and** a number from your own output.

## Debugging tips

- `Not written yet: observe() in part4_ghost_hunt.py, line ...  (Task 4.2)` means that function still has `raise NotImplementedError`. Go to that line and follow the steps above it.
- Run one question at a time: `python autograder.py -q q5`. A failed check shows the file and line where your code raised an error.
- Probabilities that do not add up to 1: did you normalize? Check with `sum(dist.values())`.
- `KeyError` in Part 2 or 3: a CPT key is a tuple of the parents' values in the order of `net[var]["parents"]`, even with one parent: `(True,)`, not `True`. A node with no parents uses the key `()`.
- In Part 4, the whole maze slowly goes black: you probably forgot to normalize, so every number shrinks a little after each reading. Check that `sum(new_belief.values())` is 1.
- In Part 4, squares light up far from where Pac-Man heard a rattle, or Pac-Man wanders away from the ghost: you probably flipped `near`. It must be `True` when `env.maze_distance(pacman, square) <= NEAR_DISTANCE`, and that exact value is what you pass to `sensor_likelihood`.
- To try a function by hand, open Python in the lab folder and import it:
  ```
  python
  >>> from part1_tables import normalize
  >>> normalize({"a": 1, "b": 3})
  ```
- The demos and the autograder seed the random number generators, so the same code always gives the same numbers.

## Going further (optional, not graded)

These experiments change `pacman/network.py`. The autograder expects the original numbers, so **write down the original values first and put them back before you run the autograder or submit**. (Your instructor grades with an untouched copy of `pacman/`, so a changed file only confuses your own checks.)

- **A better sensor.** Change the Whiskers numbers in `pacman/network.py` (for example 0.9 and 0.01). How many moves does the hunt take now? What is a better sensor worth in moves?
- **A closer or farther "near".** Change `NEAR_DISTANCE` in `pacman/network.py` from 2 to 1 or 3. Does Pac-Man find the ghost faster or slower, and why?
