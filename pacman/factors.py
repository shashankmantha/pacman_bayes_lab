"""Factors for variable elimination (Part 3). You do not need to edit this file."""
import itertools


class Factor:
    """A table over some yes/no variables.

    variables  a tuple of names, e.g. ("Ghost", "Fruit")
    table      {tuple of values, in the order of variables: number}
    """

    def __init__(self, variables, table):
        self.variables = tuple(variables)
        self.table = dict(table)

    def __repr__(self):
        rows = ", ".join(f"{k}: {v:.4g}" for k, v in self.table.items())
        return f"Factor({self.variables}, {{{rows}}})"


def cpt_factor(net, var, evidence):
    """The table of `var` as a factor over var and its parents, with the evidence variables fixed
    (they are dropped from the factor, only the rows that agree with the evidence are kept)."""
    names = [var] + list(net[var]["parents"])
    free = tuple(n for n in names if n not in evidence)
    table = {}
    for values in itertools.product([True, False], repeat=len(free)):
        a = dict(evidence)
        a.update(zip(free, values))
        p_true = net[var]["cpt"][tuple(a[p] for p in net[var]["parents"])]
        table[values] = p_true if a[var] else 1 - p_true
    return Factor(free, table)
