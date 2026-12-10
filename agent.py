"""
agent.py  --  The utility-based agent: value iteration, written from scratch.

Idea: every state s has a utility V(s) = expected discounted total reward when
acting optimally from s. Value iteration repeats the Bellman update

    V(s) <- max_a  sum_{s'} P(s'|s,a) * [ R(s,a,s') + gamma * V(s') ]

until V stops changing. The policy is then "pick the action with the best
Q-value in each state". The agent knows the model (transition probabilities)
and only needs the rover's position at run time (percept in -> action out).
"""
from environment import ACTIONS


class ValueIterationAgent:
    name = "Value Iteration (utility-based)"

    def __init__(self, gamma=0.95, theta=1e-6, max_iters=1000):
        self.gamma = gamma          # discount factor
        self.theta = theta          # stop when the biggest change < theta
        self.max_iters = max_iters
        self.V = {}                 # state -> utility
        self.Q = {}                 # state -> {action: q-value}
        self.policy = {}            # state -> best action
        self.deltas = []            # biggest change per sweep (for convergence plot)

    def q_value(self, env, V, s, a):
        """Expected return of taking action a in s, then following V."""
        return sum(p * (r + self.gamma * V[s2])
                   for p, s2, r in env.transitions(s, a))

    def plan(self, env):
        """Run value iteration on the environment's model, then extract the policy."""
        states = env.states()
        V = {s: 0.0 for s in states}
        self.deltas = []
        for _ in range(self.max_iters):
            new_V, delta = {}, 0.0
            for s in states:
                if env.is_terminal(s):
                    new_V[s] = 0.0              # reward is paid on ENTERING terminals
                else:
                    new_V[s] = max(self.q_value(env, V, s, a) for a in ACTIONS)
                delta = max(delta, abs(new_V[s] - V[s]))
            V = new_V
            self.deltas.append(delta)
            if delta < self.theta:
                break

        self.V = V
        self.Q = {s: {a: self.q_value(env, V, s, a) for a in ACTIONS}
                  for s in states if not env.is_terminal(s)}
        self.policy = {s: max(q, key=q.get) for s, q in self.Q.items()}
        return self.policy

    def reset(self):
        pass                                    # nothing to clear between episodes

    def act(self, percept):
        """Percept in, action out: look the position up in the policy."""
        return self.policy.get(percept["pos"])
