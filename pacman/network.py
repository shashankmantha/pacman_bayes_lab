"""
Pac-Man's ghost detector: the Bayes net used in every part. You do not need to edit this file.

        Ghost          Fruit             Ghost:    a ghost is within 2 steps of Pac-Man
             \\        /                  Fruit:    a bonus fruit is bouncing nearby
              Rattle                     Rattle:   the maze walls rattle
             /      \\                    Ear:      Pac-Man hears a rattle
          Ear      Whiskers              Whiskers: Pac-Man's whiskers feel a rattle

Every variable is True or False. A network is a dict:

    DETECTOR["Rattle"]["parents"]          ['Ghost', 'Fruit']
    DETECTOR["Rattle"]["cpt"][(True, False)]   0.90   = P(Rattle = True | Ghost = True, Fruit = False)

The cpt stores the chance that the variable is TRUE for each combination of its parents' values
(in the same order as "parents"). The chance that it is False is 1 minus that number.
A variable with no parents has one row, under the key () (an empty tuple).
"""

NEAR_DISTANCE = 2      # "Ghost" means: a ghost is at most this many maze steps away

ORDER = ["Ghost", "Fruit", "Rattle", "Ear", "Whiskers"]      # parents always come before children

DETECTOR = {
    "Ghost":    {"parents": [],                 "cpt": {(): 0.10}},
    "Fruit":    {"parents": [],                 "cpt": {(): 0.20}},
    "Rattle":   {"parents": ["Ghost", "Fruit"], "cpt": {(True, True): 0.95, (True, False): 0.90,
                                                         (False, True): 0.30, (False, False): 0.01}},
    "Ear":      {"parents": ["Rattle"],         "cpt": {(True,): 0.90, (False,): 0.05}},
    "Whiskers": {"parents": ["Rattle"],         "cpt": {(True,): 0.70, (False,): 0.01}},
}


def topological_order(net):
    """The variables of `net` with every parent before its children."""
    order, placed = [], set()
    while len(order) < len(net):
        progress = False
        for var in sorted(net):
            if var not in placed and all(p in placed for p in net[var]["parents"]):
                order.append(var)
                placed.add(var)
                progress = True
        if not progress:
            raise ValueError("the network has a loop")
    return order


def sample(net, rng, fixed=None):
    """One random assignment drawn from the network (parents first). Variables in `fixed` are not
    sampled: they keep the given value. Used by the game to produce Pac-Man's sensor readings."""
    values = dict(fixed or {})
    for var in topological_order(net):
        if var in values:
            continue
        row = tuple(values[p] for p in net[var]["parents"])
        values[var] = rng.random() < net[var]["cpt"][row]
    return values


def energizer_network(n):
    """A network for Part 3's elimination-order experiment: one Energizer pulse makes each of n
    pellets glow (Glow1 ... Glown), and each glowing pellet may be Seen by Pac-Man."""
    net = {"Energizer": {"parents": [], "cpt": {(): 0.3}}}
    for i in range(1, n + 1):
        net[f"Glow{i}"] = {"parents": ["Energizer"], "cpt": {(True,): 0.8, (False,): 0.1}}
        net[f"Seen{i}"] = {"parents": [f"Glow{i}"], "cpt": {(True,): 0.9, (False,): 0.2}}
    return net
