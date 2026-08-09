import os

import streamlit as st
import torch
import numpy as np
import plotly.express as px
from core import Graph, Optimize, graph_from_text, random_start
from verify import verify
from export import build_archive, format_schedule, sanitize_name


@st.cache_data(max_entries=8)
def load_and_rename_graph(text):
    G, vertices = graph_from_text(text)
    return G.n, G.graph, vertices


@st.cache_data(max_entries=4, show_spinner=False)
def cached_archive(key, _payload):
    return build_archive(**_payload)


def get_rnd_V(G, d, device, seed=None):
    V, seed = random_start(G.n, d, seed)
    return V.to(device), seed


st.title("Right Angled Coxeter Group Realizer")

if "sk" not in st.session_state:
    st.session_state["sk"] = 0

if "ops" not in st.session_state:
    st.session_state["ops"] = []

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

dim_slider = exp.number_input("Dimension", min_value=2, max_value=G.n - 1, key="dim_slider")
dim = st.session_state.get("dim_slider", 2)

current_settings = (g_text, dim, ro_dvc_menu)
settings_changed = st.session_state.get("settings") != current_settings or "O" not in st.session_state

if settings_changed:
    cached_V = st.session_state.get("V")
    if cached_V is not None and cached_V.shape == (G.n, dim + 1):
        V = cached_V.to(ro_dvc_menu)
    else:
        V, seed = get_rnd_V(G, dim, ro_dvc_menu)
        st.session_state["last_seed"] = seed
        st.session_state["V"] = V.cpu()

    O = Optimize(G, dim, V, ro_dvc_menu)
    st.session_state["O"] = O
    st.session_state["opt_state"] = None
    st.session_state["ops"] = []
    st.session_state["settings"] = current_settings
    st.session_state["sk"] += 1
else:
    O = st.session_state["O"]


def click_fixed():
    seed = st.session_state["seed_input"]
    V, seed = get_rnd_V(G, dim, ro_dvc_menu, seed=seed)
    st.session_state["last_seed"] = seed
    st.session_state["V"] = V.cpu()
    st.session_state["O"] = Optimize(G, dim, V, ro_dvc_menu)
    st.session_state["opt_state"] = None
    st.session_state["ops"] = []
    st.session_state["sk"] += 1


def click_rnd():
    V, seed = get_rnd_V(G, dim, ro_dvc_menu)
    st.session_state["last_seed"] = seed
    st.session_state["V"] = V.cpu()
    st.session_state["O"] = Optimize(G, dim, V, ro_dvc_menu)
    st.session_state["opt_state"] = None
    st.session_state["ops"] = []
    st.session_state["sk"] += 1


st.write("Current seed:", st.session_state.get("last_seed", "N/A"))
st.write("Current dimension:", dim)

col1, col0, col05, _ = st.columns((4.5, 3.5, 4, 10), vertical_alignment="bottom")
col2, col225, _, col3, col35, col36, col4, _ = st.columns((2, 3, 1, 3, 3, 3, 5, 1.5), vertical_alignment="bottom")

f64 = col4.toggle("Force float64", value=st.session_state.get("f64", False))
st.session_state["f64"] = f64

fixbtn = col0.button("Fixed seed", on_click=click_fixed, disabled=f64)
seed_input = col05.number_input("Seed", value=st.session_state.get("last_seed", 0), min_value=0, step=1, key="seed_input")
rndbtn = col1.button("Random seed", on_click=click_rnd, disabled=f64)

fitbtn = col2.button("Fit", disabled=f64)
iter_input = col225.number_input("Iterations", value=1000, min_value=1, step=1, key="iter_input")

if fitbtn:
    bar = st.progress(0, text="Fitting...")

    def on_fit_progress(current, total):
        bar.progress(current / total, text=f"Fitting... {current}/{total}")

    opt_state = O.ro(
        st.session_state["iter_input"],
        opt_state=st.session_state.get("opt_state"),
        on_progress=on_fit_progress,
    )
    bar.empty()
    st.session_state["opt_state"] = opt_state
    st.session_state["ops"].append(("ro", int(st.session_state["iter_input"])))
    st.session_state["V"] = O.V.detach().cpu().clone()
    st.session_state["sk"] += 1

rfnbtn = col3.button("Refine")
iter2_input = col35.number_input("Iterations", value=20, min_value=1, step=1, key="iter2_input")
blocks_input = col36.number_input("Blocks", value=1, min_value=1, step=1, key="blocks_input")

if rfnbtn:
    iters = int(st.session_state["iter2_input"])
    blocks = int(st.session_state["blocks_input"])
    dtype = torch.float64 if f64 else torch.float32
    bar = st.progress(0, text="Refining...")

    for b in range(blocks):
        def on_refine_progress(current, total, b=b):
            bar.progress(
                (b + current / total) / blocks,
                text=f"Refining... block {b+1}/{blocks}, {current}/{total}",
            )

        O.admm(iters, dtype=dtype, device=admm_dvc_menu, on_progress=on_refine_progress)
        st.session_state["ops"].append(("admm", iters))

    bar.empty()
    st.session_state["opt_state"] = None
    st.session_state["V"] = O.V.detach().cpu().clone()
    st.session_state["sk"] += 1

@st.cache_data(max_entries=4, show_spinner=False)
def cached_evaluate(sk, _O):
    return _O.evaluate()

cntd, discntd = cached_evaluate(st.session_state["sk"], O)
st.write("\n")
st.write("edge:", cntd)
st.write("nonedge:", discntd)
st.write("Schedule:", format_schedule(st.session_state["ops"]) or "N/A")

col_v, col_prec, _ = st.columns((2, 3, 10), vertical_alignment="bottom")
prec = col_prec.number_input("Precision (bits)", min_value=64, value=256, step=64, key="prec")

if col_v.button("Verify"):
    result = verify(
        O.V.detach().cpu().to(torch.float64).clone().numpy(),
        O.adj_mask.cpu().numpy(),
        O.G.n,
        O.d,
        prec=int(prec),
    )
    st.session_state["verify_result"] = result
    st.session_state["verify_key"] = (st.session_state["sk"], int(prec))

if "verify_result" in st.session_state and st.session_state.get("verify_key") == (st.session_state["sk"], int(prec)):
    st.write(st.session_state["verify_result"])

st.toggle("Show Data", disabled=(O.G.n > 100), value=(False if O.G.n > 100 else st.session_state.get("show_data", False)), key="show_data")

if st.session_state.get("show_data") and O.G.n <= 100:
    alpha = 10
    fig = px.imshow(
        np.tanh(alpha * O.get_gram(O.V, O.L_diag).cpu().detach().numpy()) / np.tanh(alpha),
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1
    )

    tick_vals = np.linspace(-1, 1, 9)
    tick_text = [f"{np.arctanh(v * np.tanh(alpha)) / alpha:.2f}" for v in tick_vals]

    fig.update_coloraxes(
        cmid=0,
        colorbar=dict(
            tickvals=tick_vals,
            ticktext=tick_text
        )
    )

    st.plotly_chart(fig)

    if f64:
        VV = O.V.detach().to(ro_dvc_menu, dtype=torch.float64)
        LL = O.L_diag.detach().to(ro_dvc_menu, dtype=torch.float64)
    else:
        VV = O.V.detach().to(ro_dvc_menu, dtype=torch.float32)
        LL = O.L_diag.detach().to(ro_dvc_menu, dtype=torch.float32)

    Q_tensor = O.get_gram(VV, LL)

    V_numpy = VV.cpu().numpy()
    Q_numpy = Q_tensor.cpu().numpy()

    with np.printoptions(threshold=np.inf, linewidth=1000000, precision=15, suppress=True):
        V_str = str(V_numpy)
        Q_str = str(Q_numpy)

    st.text_area("V", value=V_str)
    st.text_area("Q", value=Q_str)

st.subheader("Download")

verify_result = st.session_state.get("verify_result")
verify_fresh = st.session_state.get("verify_key") == (st.session_state["sk"], int(prec))

if verify_fresh and verify_result is not None and verify_result["result"] == "Verified":
    export_name = st.text_input("Name", value="graph", key="export_name")
    safe_name = sanitize_name(export_name)
    ops = st.session_state["ops"]

    with torch.no_grad():
        V_npy = O.V.detach().cpu().to(torch.float64).numpy()
        Q_npy = O.get_gram(O.V.detach().to(torch.float64), O.L_diag.to(torch.float64)).cpu().numpy()

    fname, data = cached_archive(
        key=(safe_name, dim, st.session_state["sk"], int(prec), int(threads)),
        _payload={
            "name": safe_name,
            "graph_text": g_text,
            "vertices": vertices,
            "d": dim,
            "num_edges": num_edges,
            "V_np": V_npy,
            "Q_np": Q_npy,
            "verification": verify_result,
            "search": {
                "mode": "manual",
                "seed": st.session_state.get("last_seed"),
                "ro_iters": sum(k for s, k in ops if s == "ro"),
                "admm_iters": sum(k for s, k in ops if s == "admm"),
                "schedule": format_schedule(ops),
            },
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
else:
    st.write("Available once the current embedding is **Verified**.")
