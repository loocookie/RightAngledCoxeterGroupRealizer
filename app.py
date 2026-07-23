import streamlit as st
import torch
import numpy as np
import io
import random
import plotly.express as px
from core import manifold, Graph, Optimize
from verify import verify


def text_to_graph(text):
    lines = text.split("\n")
    graph = dict()
    for line in lines:
        new_line = line.replace(" ", "")
        v, adjs = new_line.split(":")
        graph[v] = set()
        for w in adjs.split(","):
            if len(w) >= 1:
                graph[v].add(w)
    return Graph(len(graph), graph)


@st.cache_data(max_entries=8)
def load_and_rename_graph(text):
    G = text_to_graph(text)
    G, _ = G.rename()
    return G.n, G.graph


def get_rnd_V(G, d, device, seed=None):
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    V = torch.randn(G.n, d + 1, device=device) * 2
    V[:, 0] = torch.randn(G.n, device=device) * 0.1
    return manifold.projx(V), seed


st.title("Right Angled Coxeter Group Realizer")

if "sk" not in st.session_state:
    st.session_state["sk"] = 0

if "dvcs" not in st.session_state:
    dvcs = ["cpu"]
    if torch.cuda.is_available():
        dvcs.append("cuda")
    st.session_state["dvcs"] = dvcs

dvcs = st.session_state["dvcs"]

exp = st.expander("Settings", expanded=True)
dvc_menu = exp.selectbox("Device", dvcs, key="dvc_select")
g_text = exp.text_area("Graph", value="1: 2\n2: 1, 3\n3: 2, 4\n4: 3", key="g_text")

n, graph = load_and_rename_graph(g_text)
G = Graph(n, graph)

dim_slider = exp.number_input("Dimension", min_value=2, max_value=G.n - 1, key="dim_slider")
dim = st.session_state.get("dim_slider", 2)

# (g_text, dim, dvc_menu) 튜플 하나로 모든 설정 변화를 감지
current_settings = (g_text, dim, dvc_menu)
settings_changed = st.session_state.get("settings") != current_settings or "O" not in st.session_state

if settings_changed:
    cached_V = st.session_state.get("V")
    if cached_V is not None and cached_V.shape == (G.n, dim + 1):
        V = cached_V.to(dvc_menu)
    else:
        V, seed = get_rnd_V(G, dim, dvc_menu)
        st.session_state["last_seed"] = seed
        st.session_state["V"] = V.cpu()

    O = Optimize(G, dim, V, dvc_menu)
    st.session_state["O"] = O
    st.session_state["opt_state"] = None
    st.session_state["settings"] = current_settings
    st.session_state["sk"] += 1
else:
    O = st.session_state["O"]


def click_fixed():
    seed = st.session_state["seed_input"]
    V, seed = get_rnd_V(G, dim, dvc_menu, seed=seed)
    st.session_state["last_seed"] = seed
    st.session_state["V"] = V.cpu()
    st.session_state["O"] = Optimize(G, dim, V, dvc_menu)
    st.session_state["opt_state"] = None
    st.session_state["sk"] += 1


def click_rnd():
    V, seed = get_rnd_V(G, dim, dvc_menu)
    st.session_state["last_seed"] = seed
    st.session_state["V"] = V.cpu()
    st.session_state["O"] = Optimize(G, dim, V, dvc_menu)
    st.session_state["opt_state"] = None
    st.session_state["sk"] += 1


st.write("Current seed:", st.session_state.get("last_seed", "N/A"))
st.write("Current dimension:", dim)

col1, col0, col05, _ = st.columns((4.5, 3.5, 4, 10), vertical_alignment="bottom")
col2, col225, _, col3, col35, col4, _ = st.columns((2, 3, 1, 3, 3, 5, 5), vertical_alignment="bottom")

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

    opt_state = O.learn(
        st.session_state["iter_input"],
        opt_state=st.session_state.get("opt_state"),
        on_progress=on_fit_progress,
    )
    bar.empty()
    st.session_state["opt_state"] = opt_state
    st.session_state["V"] = O.V.detach().cpu().clone()
    st.session_state["sk"] += 1

rfnbtn = col3.button("Refine")
iter2_input = col35.number_input("Iterations", value=20, min_value=1, step=1, key="iter2_input")

if rfnbtn:
    bar = st.progress(0, text="Refining...")

    def on_refine_progress(current, total):
        bar.progress(current / total, text=f"Refining... {current}/{total}")

    dtype = torch.float64 if f64 else torch.float32
    O.refine(
        st.session_state["iter2_input"],
        dtype=dtype,
        on_progress=on_refine_progress,
    )
    bar.empty()
    st.session_state["opt_state"] = None
    st.session_state["V"] = O.V.detach().cpu().clone()
    st.session_state["sk"] += 1

@st.cache_data(max_entries=4, show_spinner=False)
def cached_evaluate(sk, _O):
    return _O.evaluate()

cntd, discntd = cached_evaluate(st.session_state["sk"], O)
st.write("\n")
st.write("Maximum orthogonality error:", cntd)
st.write("Maximum hyperparallel inner product:", discntd)

# if st.button("Compute minimum eigenvalue (slow, O(N³))"):
    # mineigv = O.evaluate_mineig()
    # st.write("Minimum eigenvalue:", mineigv)

if st.button("Verify"):
    result = verify(O.V.detach().cpu().to(torch.float64).clone().numpy(), O.adj_mask.cpu().numpy(), O.G.n, O.d)
    st.session_state["verify_result"] = result
    st.session_state["verify_sk"] = st.session_state["sk"]

if "verify_result" in st.session_state and st.session_state.get("verify_sk") == st.session_state["sk"]:
    st.write(st.session_state["verify_result"])

# if st.button("Show Data", disabled=(O.G.n > 100)):
#     st.session_state["show_data"] = not st.session_state.get("show_data", False)
st.toggle("Show Data", disabled=(O.G.n > 100), value=(False if O.G.n > 100 else st.session_state.get("show_data", False)), key="show_data")

if st.session_state.get("show_data") and O.G.n <= 100:
    alpha = 10  # 클수록 0 근처 더 강조
    fig = px.imshow(
        np.tanh(alpha * O.get_vjvt(O.V, O.J).cpu().detach().numpy()) / np.tanh(alpha),
        color_continuous_scale="RdBu",  # 빨강-흰-파랑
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
        VV = O.V.detach().to(dvc_menu, dtype=torch.float64)
        JJ = O.J.detach().to(dvc_menu, dtype=torch.float64)
    else:
        VV = O.V.detach().to(dvc_menu, dtype=torch.float32)
        JJ = O.J.detach().to(dvc_menu, dtype=torch.float32)

    A_tensor = O.get_vjvt(VV, JJ)

    V_numpy = VV.cpu().numpy()
    A_numpy = A_tensor.cpu().numpy()

    with np.printoptions(threshold=np.inf, linewidth=1000000, precision=15, suppress=True):
        V_str = str(V_numpy)
        A_str = str(A_numpy)

    st.text_area("V", value=V_str)
    st.text_area("A", value=A_str)

st.subheader("Data Download (.npy format)")

if st.button("Prepare download"):
    with torch.no_grad():
        V_npy = O.V.detach().cpu().numpy()
        A_npy = O.get_vjvt(O.V.detach(), O.J).cpu().numpy()
    v_buf = io.BytesIO()
    np.save(v_buf, V_npy)
    v_buf.seek(0)
    a_buf = io.BytesIO()
    np.save(a_buf, A_npy)
    a_buf.seek(0)
    st.session_state["v_bytes"] = v_buf.getvalue()
    st.session_state["a_bytes"] = a_buf.getvalue()

if "v_bytes" in st.session_state:
    st.download_button(
        "Download V Matrix (.npy)",
        data=st.session_state["v_bytes"],
        file_name="V_matrix.npy",
        mime="application/octet-stream",
    )
    st.download_button(
        "Download A Matrix (.npy)",
        data=st.session_state["a_bytes"],
        file_name="A_matrix.npy",
        mime="application/octet-stream",
    )
