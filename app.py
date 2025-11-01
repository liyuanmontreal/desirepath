import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from desire_path_env import EnvConfig, DesirePathEnv

st.set_page_config(page_title="DesirePath Simulator ", layout="wide")
st.title("DesirePath — Emergent Desire Lines ")
st.write("Record per-round frames and scrub through them to watch paths emerge.")

with st.sidebar:
    st.header("Parameters")
    grid_size = st.slider("Grid Size", 20, 120, 60, step=2)
    n_rounds = st.slider("Rounds", 1, 200, 40, step=1)
    agents_per_round = st.slider("Agents per Round", 10, 1000, 300, step=10)
    wear_rate = st.slider("Wear Rate", 0.0, 0.2, 0.03, step=0.005)
    epsilon = st.slider("Exploration (ε)", 0.0, 0.5, 0.05, step=0.01)
    pavement_cost = st.slider("Pavement Cost", 0.5, 5.0, 1.0, step=0.1)
    grass_cost_init = st.slider("Grass Initial Cost", 1.0, 10.0, 3.0, step=0.1)
    grass_cost_min = st.slider("Grass Min Cost", 1.0, 5.0, 1.2, step=0.1)
    seed = st.number_input("Seed", value=42, step=1)
    add_diag = st.checkbox("Add diagonal pavement hint", value=True)
    record = st.checkbox("Record frames for animation", value=True)
    run_button = st.button("Run Simulation / Record")

cfg = EnvConfig(
    grid_size=grid_size,
    pavement_cost=pavement_cost,
    grass_cost_init=grass_cost_init,
    grass_cost_min=grass_cost_min,
    wear_rate=wear_rate,
    epsilon=epsilon,
    agents_per_round=agents_per_round,
    n_rounds=n_rounds,
    seed=int(seed),
    add_diagonal_pavement=add_diag,
)
env = DesirePathEnv(cfg)

if run_button:
    if record:
        frames = env.run_recorded(n_rounds)
        st.success(f"Recorded {len(frames)} frames.")
        idx = st.slider("Frame", 1, len(frames), len(frames)) - 1
        frame = frames[idx]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Cost Map — Selected Frame")
            fig1 = plt.figure()
            plt.imshow(frame["cost_map"], interpolation='nearest')
            plt.title("Traversal Cost (lower = easier)")
            plt.colorbar()
            st.pyplot(fig1)

        with col2:
            st.subheader("Traffic Heatmap — Selected Frame")
            fig2 = plt.figure()
            show = np.log1p(frame["traffic"])
            plt.imshow(show, interpolation='nearest')
            plt.title("log(1 + Traffic)")
            plt.colorbar()
            st.pyplot(fig2)

        st.subheader("Path Overlay (Selected Frame)")
        fig3 = plt.figure()
        plt.imshow(frame["cost_map"], interpolation='nearest')
        for path in frame["paths"]:
            if not path:
                continue
            rr = [p[0] for p in path]
            cc = [p[1] for p in path]
            plt.plot(cc, rr, linewidth=0.8)
        plt.title("Paths taken in this round")
        st.pyplot(fig3)

        st.markdown("**Summary (selected frame)**")
        st.write({
            "frame_index": int(idx+1),
            "total_traffic": float(frame["traffic"].sum()),
            "min_cost": float(frame["cost_map"].min()),
            "mean_cost": float(frame["cost_map"].mean()),
            "max_cost": float(frame["cost_map"].max()),
        })
    else:
        env.run(n_rounds)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Current Cost Map")
            fig1 = plt.figure()
            plt.imshow(env.cost_map, interpolation='nearest')
            plt.title("Traversal Cost (lower = easier)")
            plt.colorbar()
            st.pyplot(fig1)
        with col2:
            st.subheader("Traffic Heatmap")
            fig2 = plt.figure()
            show = np.log1p(env.traffic)
            plt.imshow(show, interpolation='nearest')
            plt.title("log(1 + Traffic)")
            plt.colorbar()
            st.pyplot(fig2)
        st.markdown("**Summary**")
        st.write({
            "total_traffic": float(env.traffic.sum()),
            "min_cost": float(env.cost_map.min()),
            "mean_cost": float(env.cost_map.mean()),
            "max_cost": float(env.cost_map.max()),
        })
else:
    st.info("Set parameters in the sidebar and click **Run Simulation / Record**.")