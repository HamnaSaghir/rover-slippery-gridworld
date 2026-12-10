"""
environment.py  --  The Slippery Gridworld (the "world" the rover lives in).

The world is a small MDP:
  * states   : (row, col) cells of a rows x cols grid (max 6x6)
  * actions  : UP, RIGHT, DOWN, LEFT
  * slip     : the move goes as intended with prob 1 - slip, and to each
               side (perpendicular) with prob slip / 2  (default 0.8/0.1/0.1)
  * rewards  : living_reward on every step, +goal_reward when entering the
               goal, hazard_reward when entering a hazard
  * terminal : goal and hazard cells end the episode

The environment exposes TWO things:
  1. a simulator   -> reset(), step(action)           (used by the app/experiments)
  2. a model       -> transitions(state, action)      (used by value iteration)
"""
import random
from collections import deque

# ---- actions ---------------------------------------------------------------
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTIONS = (UP, RIGHT, DOWN, LEFT)
ACTION_NAMES = {UP: "UP", RIGHT: "RIGHT", DOWN: "DOWN", LEFT: "LEFT"}
ARROWS = {UP: "\u2191", RIGHT: "\u2192", DOWN: "\u2193", LEFT: "\u2190"}
DELTAS = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


class GridWorld:
    def __init__(self, rows=5, cols=5, slip=0.2, living_reward=-0.1,
                 goal_reward=10.0, hazard_reward=-10.0, hazard_density=0.2,
                 layout_seed=0, max_steps=100):
        assert 2 <= rows <= 6 and 2 <= cols <= 6, "grid must be between 2x2 and 6x6"
        self.rows, self.cols = rows, cols
        self.slip = slip
        self.living_reward = living_reward
        self.goal_reward = goal_reward
        self.hazard_reward = hazard_reward
        self.hazard_density = hazard_density
        self.layout_seed = layout_seed
        self.max_steps = max_steps

        self.start = (rows - 1, 0)          # bottom-left
        self.goal = (0, cols - 1)           # top-right
        self.hazards = self._generate_hazards()
        self.reset(seed=0)

    # ------------------------------------------------------------------
    # layout generation
    # ------------------------------------------------------------------
    def _generate_hazards(self):
        """Pick random hazard cells, but guarantee the goal is still
        reachable from the start without crossing a hazard (BFS check)."""
        rng = random.Random(self.layout_seed)
        cells = [(r, c) for r in range(self.rows) for c in range(self.cols)
                 if (r, c) not in (self.start, self.goal)]
        k = round(self.hazard_density * len(cells))
        while k >= 0:
            for _ in range(200):
                hazards = set(rng.sample(cells, k))
                if self._reachable(hazards):
                    return hazards
            k -= 1                          # too crowded -> try fewer hazards
        return set()

    def _reachable(self, hazards):
        seen, queue = {self.start}, deque([self.start])
        while queue:
            s = queue.popleft()
            if s == self.goal:
                return True
            for a in ACTIONS:
                n = self._move(s, a)
                if n not in seen and n not in hazards:
                    seen.add(n)
                    queue.append(n)
        return False

    # ------------------------------------------------------------------
    # model of the world (used by the planner)
    # ------------------------------------------------------------------
    def states(self):
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def is_terminal(self, s):
        return s == self.goal or s in self.hazards

    def _move(self, s, direction):
        """Deterministic move; bumping into the border leaves you in place."""
        dr, dc = DELTAS[direction]
        r, c = s[0] + dr, s[1] + dc
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return (r, c)
        return s

    def _reward(self, s2):
        """Reward for ENTERING cell s2."""
        r = self.living_reward
        if s2 == self.goal:
            r += self.goal_reward
        elif s2 in self.hazards:
            r += self.hazard_reward
        return r

    def _direction_probs(self, action):
        """(probability, actual direction) pairs for an intended action."""
        if self.slip <= 0:
            return [(1.0, action)]
        return [(1 - self.slip, action),
                (self.slip / 2, (action - 1) % 4),    # slip to the left side
                (self.slip / 2, (action + 1) % 4)]    # slip to the right side

    def transitions(self, s, action):
        """List of (prob, next_state, reward). Terminal states are absorbing."""
        if self.is_terminal(s):
            return [(1.0, s, 0.0)]
        merged = {}
        for p, d in self._direction_probs(action):
            s2 = self._move(s, d)
            merged[s2] = merged.get(s2, 0.0) + p
        return [(p, s2, self._reward(s2)) for s2, p in merged.items()]

    # ------------------------------------------------------------------
    # simulator
    # ------------------------------------------------------------------
    def reset(self, seed=None):
        """Put the rover on the start cell. Same seed -> same slips."""
        self.rng = random.Random(seed)
        self.pos = self.start
        self.steps = 0
        self.total_reward = 0.0
        self.done = False
        self.history = []                   # list of dicts, one per step
        return self.percept()

    def cell_type(self, s):
        if s == self.goal:
            return "goal"
        if s in self.hazards:
            return "hazard"
        return "free"

    def percept(self):
        """What the agent sees: its position, the goal location and the type
        of each neighbouring cell ('wall' = border of the grid)."""
        neighbours = {}
        for a in ACTIONS:
            dr, dc = DELTAS[a]
            r, c = self.pos[0] + dr, self.pos[1] + dc
            if 0 <= r < self.rows and 0 <= c < self.cols:
                neighbours[a] = self.cell_type((r, c))
            else:
                neighbours[a] = "wall"
        return {"pos": self.pos, "goal": self.goal, "neighbors": neighbours,
                "terminal": self.is_terminal(self.pos)}

    def step(self, action):
        """Execute one action. Returns (percept, reward, done, info)."""
        if self.done:
            raise RuntimeError("Episode finished - call reset().")
        u = self.rng.random()
        if u < 1 - self.slip:
            actual = action
        elif u < 1 - self.slip / 2:
            actual = (action - 1) % 4
        else:
            actual = (action + 1) % 4

        old = self.pos
        self.pos = self._move(old, actual)
        reward = self._reward(self.pos)
        self.total_reward += reward
        self.steps += 1
        terminal = self.is_terminal(self.pos)
        truncated = (not terminal) and self.steps >= self.max_steps
        self.done = terminal or truncated

        info = {"intended": action, "actual": actual, "slipped": actual != action,
                "from": old, "to": self.pos, "reward": reward,
                "reached_goal": self.pos == self.goal,
                "hit_hazard": self.pos in self.hazards, "truncated": truncated}
        self.history.append(info)
        return self.percept(), reward, self.done, info
