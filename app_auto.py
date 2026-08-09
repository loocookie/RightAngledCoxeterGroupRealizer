import os

import streamlit as st
import torch
import numpy as np
import plotly.express as px
from core import Graph, graph_from_text
from auto_optimize import AutoOptimize, format_elapsed
from export import build_archive, sanitize_name


@st.cache_data(max_entries=8)
def load_and_rename_graph(text):
    G, vertices = graph_from_text(text)
    return G.n, G.graph, vertices


@st.cache_data(max_entries=4, show_spinner=False)
def cached_archive(key, _payload):
    return build_archive(**_payload)


st.title("Right Angled Coxeter Group Realizer — Auto")

if "dvcs" not in st.session_state:
    dvcs = ["cpu"]
    if torch.cuda.is_available():
        dvcs.append("cuda")
    st.session_state["dvcs"] = dvcs

dvcs = st.session_state["dvcs"]
MAX_THREADS = os.cpu_count() or 1

exp = st.expander("Settings", expanded=True)
col_dev1, col_dev2, col_thr, _ = exp.columns((2, 2, 2, 2))
ro_dvc_menu = col_dev1.selectbox("RO device", dvcs, key="ro_dvc_select")
admm_dvc_menu = col_dev2.selectbox("ADMM device", dvcs, key="admm_dvc_select")
threads = col_thr.number_input("Threads", min_value=1, max_value=MAX_THREADS,
                               value=min(4, MAX_THREADS), step=1, key="threads")
torch.set_num_threads(int(threads))
g_text = exp.text_area("Graph", value="1: 2\n2: 1, 3\n3: 2, 4\n4: 3", key="g_text")

n, graph, vertices = load_and_rename_graph(g_text)
G = Graph(n, graph)
num_edges = sum(len(neighbors) for neighbors in graph.values()) // 2

dim = exp.number_input("Dimension", min_value=2, max_value=G.n - 1, key="dim_slider")

current_settings = (g_text, dim, ro_dvc_menu, admm_dvc_menu, int(threads))
if st.session_state.get("auto_settings") != current_settings:
    st.session_state.pop("auto_result", None)
    st.session_state["auto_settings"] = current_settings

col_k, col_seed, _ = st.columns((2, 3, 7), vertical_alignment="bottom")
num_seeds = col_k.number_input("Num seeds", min_value=1, value=10, step=1, key="num_seeds")
seed_val = col_seed.number_input("Seed", min_value=0, value=0, step=1, key="seed_input")

adv = st.expander("Advanced")

adv.subheader("RO", divider="gray")
ro1, ro2, ro3 = adv.columns((2, 2, 2))
chunk = ro1.number_input("Chunk size", min_value=100, value=1000, step=100, key="chunk")
max_chunks = ro2.number_input("Max chunks", min_value=1, value=20, step=1, key="max_chunks")
edge_tol = ro3.number_input("Edge tol", min_value=0.0, value=1e-3, format="%.2e", key="edge_tol")

ro4, ro5, _ = adv.columns((2, 2, 2))
tol = ro4.number_input("Loss tol", min_value=0.0, value=5e-4, format="%.2e", key="tol")
max_stalls = ro5.number_input("Max stalls", min_value=1, value=3, step=1, key="max_stalls")

adv.subheader("ADMM", divider="gray")
ad1, ad2, ad3 = adv.columns((2, 2, 2))
prelude = ad1.number_input("Prelude blocks", min_value=0, value=0, step=1, key="prelude")
admm_iters = ad2.number_input("ADMM iters", min_value=1, value=250, step=50, key="admm_iters")
verify_every = ad3.number_input("Verify every", min_value=1, value=4, step=1, key="verify_every")

adv.subheader("Verification", divider="gray")
vf1, vf2, _ = adv.columns((2, 2, 2))
max_attempts = vf1.number_input("Max attempts", min_value=1, value=10, step=1, key="max_attempts")
prec = vf2.number_input("Precision (bits)", min_value=64, value=256, step=64, key="prec")

if st.button("Run"):
    AO = AutoOptimize(G, int(dim))
    status_box = st.empty()

    def on_status(msg):
        status_box.write(msg)

    outcome = AO.check(
        num_seeds=int(num_seeds),
        seed=int(seed_val),
        ro_device=ro_dvc_menu,
        admm_device=admm_dvc_menu,
        chunk=int(chunk),
        max_chunks=int(max_chunks),
        tol=float(tol),
        max_stalls=int(max_stalls),
        edge_tol=float(edge_tol),
        prelude=int(prelude),
        admm_iters=int(admm_iters),
        verify_every=int(verify_every),
        max_attempts=int(max_attempts),
        prec=int(prec),
        on_status=on_status,
    )
    status_box.empty()
    V_np, Q_np, verify_result, stats = outcome
    if V_np is None:
        st.session_state["auto_result"] = None
        st.session_state["auto_failed"] = stats
    else:
        st.session_state["auto_result"] = {"V_np": V_np, "Q_np": Q_np, "verify": verify_result, "stats": stats}

if "auto_result" in st.session_state:
    res = st.session_state["auto_result"]
    if res is None:
        st.write("No solution found.")
        f = st.session_state.get("auto_failed")
        if f is not None:
            msg = f"Failed: {f['ro_failed']} in RO, {f['admm_failed']} in ADMM"
            if f["admm_failed_seeds"]:
                msg += " (seeds " + ", ".join(str(x) for x in f["admm_failed_seeds"]) + ")"
            st.write(msg)
    else:
        st.write("**Verified.**")
        st.write(res["verify"])
        s = res["stats"]
        st.write(
            f"Seed: {s['seed']} (master {s['master_seed']}, "
            f"#{s['seed_index']} of {s['config']['num_seeds']}) | schedule: {s['schedule']}"
        )

        st.write(
            f"Time: {format_elapsed(s['seed_seconds'])} on this seed, "
            f"{format_elapsed(s['total_seconds'])} in total"
        )

        V_np = res["V_np"]
        Q_np = res["Q_np"]

        st.toggle("Show Data", disabled=(n > 100), value=(False if n > 100 else st.session_state.get("show_data", False)), key="show_data")

        if st.session_state.get("show_data") and n <= 100:
            alpha = 10
            fig = px.imshow(
                np.tanh(alpha * Q_np) / np.tanh(alpha),
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
            )
            tick_vals = np.linspace(-1, 1, 9)
            tick_text = [f"{np.arctanh(v * np.tanh(alpha)) / alpha:.2f}" for v in tick_vals]
            fig.update_coloraxes(
                cmid=0,
                colorbar=dict(tickvals=tick_vals, ticktext=tick_text),
            )
            st.plotly_chart(fig)

            with np.printoptions(threshold=np.inf, linewidth=1000000, precision=15, suppress=True):
                st.text_area("V", value=str(V_np))
                st.text_area("Q", value=str(Q_np))

        st.subheader("Download")

        export_name = st.text_input("Name", value="graph", key="export_name")
        safe_name = sanitize_name(export_name)

        fname, data = cached_archive(
            key=(safe_name, int(dim), s["seed"], s["ro_iters"], s["admm_iters"],
                 ro_dvc_menu, admm_dvc_menu, int(threads)),
            _payload={
                "name": safe_name,
                "graph_text": g_text,
                "vertices": vertices,
                "d": int(dim),
                "num_edges": num_edges,
                "V_np": V_np,
                "Q_np": Q_np,
                "verification": res["verify"],
                "search": {"mode": "auto", **s},
                "ro_device": ro_dvc_menu,
                "admm_device": admm_dvc_menu,
                "threads": int(threads),
            },
        )

        st.download_button(
            f"Download {fname}",
            data=data,
            file_name=fname,
            mime="application/zip",
        )
