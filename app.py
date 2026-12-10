"""
app.py  --  Streamlit interface. Run with:  streamlit run app.py

This file only DRAWS things and calls the environment / agents / experiments.
There is no agent logic in here.
"""
import time
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib import colors

from environment import GridWorld, ACTIONS, ACTION_NAMES, ARROWS
from agent import ValueIterationAgent
from baselines import ReflexAgent
from experiments import compare_agents, slip_sweep, policy_difference

st.set_page_config(page_title="Rover in a Slippery Gridworld", layout="wide")


# ----------------------------------------------------------------------------
# drawing helper
# ----------------------------------------------------------------------------
def draw_grid(env, V=None, policy=None, pos=None, show_values=True,
              show_policy=True, title=None, scale=0.95):
    """Draw the grid: cells coloured by value, value text, policy arrows,
    hazards (red), goal (green), start (S) and the rover (blue dot)."""
    fig, ax = plt.subplots(figsize=(env.cols * scale, env.rows * scale))
    free_vals = [V[s] for s in env.states() if V and not env.is_terminal(s)]
    norm = colors.Normalize(min(free_vals), max(free_vals) + 1e-9) if free_vals else None
    cmap = plt.get_cmap("YlGn")

    for (r, c) in env.states():
        s = (r, c)
        if s == env.goal:
            face = "#2e9e4f"
        elif s in env.hazards:
            face = "#d9534f"
        elif V and norm:
            face = cmap(0.15 + 0.6 * norm(V[s]))
        else:
            face = "#f4f4f4"
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=face, edgecolor="white", lw=2))

        if s == env.goal:
            ax.text(c + .5, r + .5, f"GOAL\n+{env.goal_reward:g}", ha="center", va="center",
                    color="white", fontsize=8, weight="bold")
        elif s in env.hazards:
            ax.text(c + .5, r + .5, f"HAZARD\n{env.hazard_reward:g}", ha="center",
                    va="center", color="white", fontsize=7, weight="bold")
        else:
            if show_values and V:
                ax.text(c + .5, r + .85, f"{V[s]:.2f}", ha="center", va="center",
                        fontsize=7, color="#333")
            if show_policy and policy and s in policy:
                ax.text(c + .5, r + .42, ARROWS[policy[s]], ha="center", va="center",
                        fontsize=18, color="#1a3c6e")
            if s == env.start:
                ax.text(c + .08, r + .18, "S", fontsize=8, color="#555", weight="bold")

    if pos is not None:
        ax.add_patch(plt.Circle((pos[1] + .5, pos[0] + .5), 0.2, color="#1f77b4", zorder=5))
    ax.set_xlim(0, env.cols)
    ax.set_ylim(env.rows, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# sidebar: set up a run
# ----------------------------------------------------------------------------
st.sidebar.header("Setup")
rows = st.sidebar.slider("Rows", 2, 6, 5)
cols = st.sidebar.slider("Columns", 2, 6, 5)
layout_seed = st.sidebar.number_input("Layout seed (hazard placement)", 0, 9999, 3)
density = st.sidebar.slider("Hazard density", 0.0, 0.4, 0.2, 0.05)
slip = st.sidebar.slider("Slip probability", 0.0, 0.9, 0.2, 0.05,
                         help="0.2 means 80% intended, 10% to each side")
living = st.sidebar.slider("Living reward (per step)", -1.0, 0.0, -0.1, 0.05)
gamma = st.sidebar.slider("Discount factor (gamma)", 0.5, 0.99, 0.95, 0.01)
run_seed = st.sidebar.number_input("Run seed (random slips)", 0, 9999, 0)
speed = st.sidebar.slider("Run speed (seconds per step)", 0.0, 1.0, 0.3, 0.1)
show_values = st.sidebar.checkbox("Show cell values V(s)", True)
show_policy = st.sidebar.checkbox("Show policy arrows", True)

env_params = dict(rows=rows, cols=cols, hazard_density=density,
                  layout_seed=int(layout_seed), living_reward=living)
signature = (slip, gamma, int(run_seed), tuple(sorted(env_params.items())))

# (Re)build env + agent whenever a setting changes; otherwise keep them in
# session_state, because Streamlit re-runs this script on every click.
if st.session_state.get("signature") != signature:
    env = GridWorld(slip=slip, **env_params)
    agent = ValueIterationAgent(gamma=gamma)
    agent.plan(env)
    env.reset(seed=int(run_seed))
    st.session_state.update(signature=signature, env=env, agent=agent,
                            percept=env.percept(), last_info=None, results=None,
                            sweep=None)

env = st.session_state.env
agent = st.session_state.agent


def do_step():
    """One agent-environment interaction."""
    if env.done:
        return
    percept = st.session_state.percept
    action = agent.act(percept)
    st.session_state.percept, _, _, info = env.step(action)
    st.session_state.last_info = info


# ----------------------------------------------------------------------------
# main page
# ----------------------------------------------------------------------------
st.title("Rover in a Slippery Gridworld")
st.caption("Utility-based agent: value iteration  |  CS-272 Artificial Intelligence")
tab_live, tab_results, tab_slip = st.tabs(
    ["Live run", "Agent vs baseline", "Effect of slip probability"])

# ---------------------------- live run -------------------------------------
with tab_live:
    b1, b2, b3, _ = st.columns([1, 1, 1, 4])
    reset_clicked = b1.button("Reset")
    step_clicked = b2.button("Step")
    run_clicked = b3.button("Run")

    if reset_clicked:
        st.session_state.percept = env.reset(seed=int(run_seed))
        st.session_state.last_info = None
    if step_clicked:
        do_step()

    col_grid, col_info = st.columns([3, 2])
    grid_slot = col_grid.empty()

    def render_grid():
        fig = draw_grid(env, agent.V, agent.policy, env.pos, show_values, show_policy)
        grid_slot.pyplot(fig)
        plt.close(fig)

    if run_clicked:                                # animate until the episode ends
        while not env.done:
            do_step()
            render_grid()
            time.sleep(speed)
    render_grid()

    with col_info:
        st.subheader("What the agent is doing")
        p = st.session_state.percept
        st.write(f"**Percept:** position = {p['pos']}, goal = {p['goal']}")
        st.write("**Neighbours:** " + ", ".join(
            f"{ACTION_NAMES[a]}: {p['neighbors'][a]}" for a in ACTIONS))
        if env.done:
            msg = ("reached the GOAL" if env.pos == env.goal else
                   "fell into a HAZARD" if env.pos in env.hazards else "ran out of steps")
            st.success(f"Episode over: rover {msg}.")
        else:
            st.write(f"**Chosen action:** {ACTION_NAMES[agent.act(p)]}")
            st.write("**Q-values here:**")
            st.table({ACTION_NAMES[a]: [round(agent.Q[env.pos][a], 3)]
                      for a in ACTIONS})
        info = st.session_state.last_info
        if info:
            st.write(f"**Last move:** intended {ACTION_NAMES[info['intended']]}, "
                     f"actual {ACTION_NAMES[info['actual']]} "
                     f"({'SLIPPED' if info['slipped'] else 'as intended'}), "
                     f"reward {info['reward']:.2f}")
        st.metric("Steps", env.steps)
        st.metric("Total reward", f"{env.total_reward:.2f}")
        if env.history:
            with st.expander("Move log"):
                st.dataframe([{"from": str(h["from"]), "intended": ACTION_NAMES[h["intended"]],
                               "actual": ACTION_NAMES[h["actual"]], "to": str(h["to"]),
                               "reward": round(h["reward"], 2)} for h in env.history])
        with st.expander("Value iteration convergence"):
            st.write(f"Converged after **{len(agent.deltas)}** sweeps.")
            fig, ax = plt.subplots(figsize=(4, 2.2))
            ax.semilogy(agent.deltas)
            ax.set_xlabel("sweep")
            ax.set_ylabel("max change")
            st.pyplot(fig)
            plt.close(fig)

# ---------------------------- agent vs baseline ----------------------------
with tab_results:
    n_runs = st.slider("Number of runs", 20, 500, 100, 20, key="n_runs")
    if st.button("Run comparison"):
        with st.spinner("Running episodes..."):
            st.session_state.results = compare_agents(env, gamma, n_runs)
    res = st.session_state.results
    if res:
        st.dataframe([{"Agent": r["agent"],
                       "Mean reward": round(r["mean_reward"], 2),
                       "Std": round(r["std_reward"], 2),
                       "Goal rate": f"{r['goal_rate']:.0%}",
                       "Hazard rate": f"{r['hazard_rate']:.0%}",
                       "Avg steps": round(r["avg_steps"], 1)} for r in res],
                     hide_index=True)
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar([r["agent"].split(" (")[0] for r in res], [r["mean_reward"] for r in res],
               yerr=[r["std_reward"] / len(r["returns"]) ** 0.5 for r in res], capsize=4,
               color=["#2e9e4f", "#f0ad4e", "#999999"])
        ax.set_ylabel("average total reward")
        ax.set_title(f"Average over {n_runs} runs (error bar = std. error)")
        c1.pyplot(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 3))
        for r in res[:2]:
            ax.hist(r["returns"], bins=15, alpha=0.6, label=r["agent"].split(" (")[0])
        ax.set_xlabel("total reward of an episode")
        ax.set_ylabel("episodes")
        ax.legend()
        c2.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Press 'Run comparison' to compare the agents on the current grid.")

# ---------------------------- slip sweep -----------------------------------
with tab_slip:
    st.write("The grid layout is kept fixed while the slip probability changes. "
             "The agent re-plans with value iteration each time.")
    sweep_runs = st.slider("Runs per slip value", 20, 300, 100, 20, key="sweep_runs")
    if st.button("Run slip sweep"):
        with st.spinner("Planning and evaluating..."):
            st.session_state.sweep = slip_sweep(
                env_params, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], gamma, sweep_runs)
    sweep = st.session_state.sweep
    if sweep:
        fig, ax = plt.subplots(figsize=(6, 3))
        xs = [s["slip"] for s in sweep]
        ax.plot(xs, [s["vi_reward"] for s in sweep], "o-", label="Value iteration")
        ax.plot(xs, [s["reflex_reward"] for s in sweep], "s--", label="Reflex")
        ax.set_xlabel("slip probability")
        ax.set_ylabel("average total reward")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        st.write("**Optimal policy for different slip probabilities**")
        picks = [s for s in sweep if s["slip"] in (0.0, 0.2, 0.4, 0.6)]
        cols_ui = st.columns(len(picks))
        base = picks[0]["agent"].policy
        for col, s in zip(cols_ui, picks):
            diff = policy_difference(base, s["agent"].policy)
            fig = draw_grid(s["env"], s["agent"].V, s["agent"].policy,
                            show_values=False,
                            title=f"slip = {s['slip']}  ({diff} cells differ from slip 0)",
                            scale=0.7)
            col.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Press 'Run slip sweep' to see the policy change with slip probability.")
