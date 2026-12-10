"""
experiments.py  --  Measure agents over many runs (no Streamlit in here).

evaluate()      : run one agent for n episodes, return summary statistics
compare_agents(): VI vs Reflex vs Random on the same layout and the same seeds
slip_sweep()    : repeat the comparison for several slip probabilities and
                  keep each VI policy so the app can show how it changes
"""
import statistics
from environment import GridWorld
from agent import ValueIterationAgent
from baselines import ReflexAgent, RandomAgent


def run_episode(env, agent, seed):
    """Play one full episode; returns the finished env (has total_reward etc.)."""
    percept = env.reset(seed=seed)
    agent.reset()
    while not env.done:
        percept, _, _, _ = env.step(agent.act(percept))
    return env


def evaluate(env, agent, n_runs=100, seed0=0):
    """Average total reward over n_runs episodes (seeds seed0 .. seed0+n-1).
    Using the same seeds for every agent makes the comparison fair."""
    returns, goals, hazards, steps = [], 0, 0, []
    for i in range(n_runs):
        run_episode(env, agent, seed0 + i)
        returns.append(env.total_reward)
        steps.append(env.steps)
        goals += env.pos == env.goal
        hazards += env.pos in env.hazards
    return {"agent": agent.name,
            "mean_reward": statistics.mean(returns),
            "std_reward": statistics.pstdev(returns),
            "goal_rate": goals / n_runs,
            "hazard_rate": hazards / n_runs,
            "avg_steps": statistics.mean(steps),
            "returns": returns}


def compare_agents(env, gamma=0.95, n_runs=100):
    """Evaluate VI, Reflex and Random on this environment."""
    vi = ValueIterationAgent(gamma=gamma)
    vi.plan(env)
    return [evaluate(env, vi, n_runs),
            evaluate(env, ReflexAgent(seed=1), n_runs),
            evaluate(env, RandomAgent(seed=2), n_runs)]


def slip_sweep(env_params, slips, gamma=0.95, n_runs=100):
    """For every slip value: build the env, plan with VI, evaluate VI and Reflex.
    env_params is a dict of GridWorld kwargs WITHOUT 'slip'."""
    out = []
    for slip in slips:
        env = GridWorld(slip=slip, **env_params)
        vi = ValueIterationAgent(gamma=gamma)
        vi.plan(env)
        res_vi = evaluate(env, vi, n_runs)
        res_rx = evaluate(env, ReflexAgent(seed=1), n_runs)
        out.append({"slip": slip, "env": env, "agent": vi,
                    "vi_reward": res_vi["mean_reward"],
                    "reflex_reward": res_rx["mean_reward"],
                    "vi_goal": res_vi["goal_rate"],
                    "reflex_goal": res_rx["goal_rate"]})
    return out


def policy_difference(policy_a, policy_b):
    """Number of states where two policies choose different actions."""
    return sum(policy_a[s] != policy_b[s] for s in policy_a if s in policy_b)


if __name__ == "__main__":                      # quick command-line check
    env = GridWorld(rows=5, cols=5, slip=0.2, layout_seed=3)
    for r in compare_agents(env):
        print(f"{r['agent']:34s} reward {r['mean_reward']:7.2f}  "
              f"goal {r['goal_rate']:.0%}  hazard {r['hazard_rate']:.0%}")
