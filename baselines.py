"""
baselines.py  --  Agents we compare against.

ReflexAgent : simple reflex agent with hand-written condition-action rules.
              It uses ONLY the current percept (no model, no planning, no
              knowledge of the slip probability).
RandomAgent : picks any action uniformly (sanity-check lower bound).
"""
import random
from environment import ACTIONS, DELTAS


class ReflexAgent:
    name = "Reflex (hand-written rules)"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def act(self, percept):
        pos, goal, nb = percept["pos"], percept["goal"], percept["neighbors"]

        # Rule 1: goal is next to me -> step onto it.
        for a in ACTIONS:
            if nb[a] == "goal":
                return a

        # Rule 2: never step onto a hazard or into a wall.
        safe = [a for a in ACTIONS if nb[a] == "free"]
        if not safe:
            return self.rng.choice(ACTIONS)

        # Rule 3: among safe moves, take the one that gets closest to the goal
        # (Manhattan distance); break ties randomly.
        def dist_after(a):
            dr, dc = DELTAS[a]
            return abs(pos[0] + dr - goal[0]) + abs(pos[1] + dc - goal[1])

        best = min(dist_after(a) for a in safe)
        return self.rng.choice([a for a in safe if dist_after(a) == best])


class RandomAgent:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def act(self, percept):
        return self.rng.choice(ACTIONS)
