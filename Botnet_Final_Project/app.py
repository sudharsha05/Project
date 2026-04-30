

import os, json, pickle, warnings, io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"



_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_BUNDLE_DIR = os.path.join(_SCRIPT_DIR, "outputs_bundle")

# Auto-detect: if outputs_bundle/ exists as subfolder, use it.
# Otherwise fall back to same folder as app.py (flexible).
BASE = _BUNDLE_DIR if os.path.isdir(_BUNDLE_DIR) else _SCRIPT_DIR

def fp(name): return os.path.join(BASE, name)

# ── PATH DIAGNOSTICS (shown once at startup in terminal) ─────────
_REQUIRED = ["best_model.h5", "hybrid_model.h5",
             "label_encoder.pkl", "scaler.pkl",
             "variance_selector.pkl", "meta.json"]
print("\n" + "="*60)
print("BOTNET APP — PATH DIAGNOSTICS")
print(f"  Script dir  : {_SCRIPT_DIR}")
print(f"  Bundle dir  : {_BUNDLE_DIR}")
print(f"  Bundle exists: {os.path.isdir(_BUNDLE_DIR)}")
print(f"  BASE in use : {BASE}")
print("  Key files:")
for _f in _REQUIRED:
    _p = fp(_f)
    print(f"    {'OK' if os.path.exists(_p) else 'MISSING':7s} {_p}")
print("="*60 + "\n")

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="IoT Botnet Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background:#0a0f1a; }
[data-testid="stSidebar"] * { color:#c8d0e0 !important; }
.kpi-row { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px; }
.kpi-card {
    flex:1; min-width:120px;
    background:#111827; border:1px solid #1e2d45;
    border-radius:12px; padding:16px 10px; text-align:center;
}
.kpi-val { font-size:1.65rem; font-weight:700; color:#4da6e8; line-height:1.1; }
.kpi-lbl { font-size:0.7rem; color:#7a8899; margin-top:5px;
           text-transform:uppercase; letter-spacing:.05em; }
.sec { font-size:1.05rem; font-weight:600; color:#e0e8f4;
       border-left:3px solid #4da6e8; padding-left:10px;
       margin:22px 0 10px; }
.badge { display:inline-block; padding:3px 12px; border-radius:16px;
         font-weight:600; font-size:0.8rem; margin:2px; }
.b-benign { background:#0b2d1e; color:#4cdb8c; border:1px solid #1a5c3a; }
.b-mirai  { background:#1d0f35; color:#c07ef0; border:1px solid #4a2a7a; }
.b-gafgyt { background:#2d1010; color:#f07070; border:1px solid #6a2525; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  LOAD ASSETS
# ════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading model and encoders…")
def load_assets():
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    out = {}

    # ── Model loader — handles Keras version mismatch ────────────
    # Models saved in Colab (TF 2.15 / Keras 2.x) must be loaded
    # with the legacy h5 loader when running locally with newer Keras.
    def safe_load_model(path):
        """Try three loaders in order — returns model or None."""
        # Loader 1: standard (works if local Keras matches Colab)
        try:
            return tf.keras.models.load_model(path)
        except Exception:
            pass
        # Loader 2: tf-keras legacy loader (pip install tf-keras)
        try:
            import tf_keras
            return tf_keras.models.load_model(path)
        except Exception:
            pass
        # Loader 3: compile=False + custom_objects bypass
        try:
            return tf.keras.models.load_model(
                path,
                compile=False,
                custom_objects={"InputLayer": tf.keras.layers.InputLayer}
            )
        except Exception:
            pass
        # Loader 4: rebuild architecture then load weights only
        try:
            from tensorflow.keras.models import model_from_json
            import h5py
            with h5py.File(path, "r") as hf:
                model_config = hf.attrs.get("model_config")
                if model_config:
                    import json as _json
                    cfg = _json.loads(model_config)
                    # Patch batch_shape → shape, remove optional
                    cfg_str = _json.dumps(cfg)
                    cfg_str = cfg_str.replace('"batch_shape"', '"shape"')
                    cfg_str = cfg_str.replace(',"optional":false', "")
                    cfg_str = cfg_str.replace(',"optional":true', "")
                    cfg_str = cfg_str.replace('"optional":false,', "")
                    cfg_str = cfg_str.replace('"optional":true,', "")
                    rebuilt = tf.keras.models.model_from_json(cfg_str)
                    rebuilt.load_weights(path)
                    return rebuilt
        except Exception:
            pass
        return None

    for mname in ["best_model.h5", "hybrid_model.h5"]:
        mp = fp(mname)
        if os.path.exists(mp):
            loaded = safe_load_model(mp)
            if loaded is not None:
                out["model"]      = loaded
                out["model_file"] = mname
                break
            else:
                out["model"]      = None
                out["model_file"] = f"{mname} (load FAILED — see fix below)"
                break
    else:
        out["model"] = None; out["model_file"] = "NOT FOUND"

    for key, fname in [("le",       "label_encoder.pkl"),
                       ("scaler",   "scaler.pkl"),
                       ("selector", "variance_selector.pkl")]:
        pth = fp(fname)
        if not os.path.exists(pth):
            out[key] = None
            continue
        try:
            out[key] = pickle.load(open(pth, "rb"))
        except ModuleNotFoundError as e:
            # numpy._core error = numpy version mismatch between Colab and local
            out[key]  = None
            out["_pickle_error"] = (
                f"pickle load failed for {fname}: {e}\n"
                "FIX: pip uninstall numpy -y && pip install numpy==2.0.2"
            )
        except Exception as e:
            out[key] = None
            out["_pickle_error"] = f"pickle load failed for {fname}: {e}"

    mj = fp("meta.json")
    out["meta"] = json.load(open(mj)) if os.path.exists(mj) else {}
    return out

assets   = load_assets()
model    = assets["model"]
le       = assets["le"]
scaler   = assets["scaler"]
selector = assets["selector"]
meta     = assets["meta"]

CLASSES      = meta.get("classes", le.classes_.tolist() if le else [])
FEATURE_COLS = meta.get("feature_cols", [])
SEL_COLS     = meta.get("selected_feature_cols", FEATURE_COLS)
NUM_CLASSES  = len(CLASSES)
NUM_FEATURES = len(FEATURE_COLS)
MODEL_READY  = all([model, le, scaler, FEATURE_COLS])

# ── Early exit with fix instructions if pickle failed ───────────
if assets.get("_pickle_error"):
    st.error(
        "**Pickle load failed — numpy version mismatch between Colab and local**\n\n"
        f"Error: `{assets.get('_pickle_error','')}`\n\n"
        "**Paste these commands in your terminal and press Enter after each:**\n\n"
        "```\n"
        "pip uninstall numpy scikit-learn keras tf-keras tensorflow -y\n"
        "pip install numpy==2.0.2\n"
        "pip install tensorflow==2.15.0 keras==2.15.0 tf-keras==2.15.0\n"
        "pip install scikit-learn==1.3.2 streamlit==1.32.2 shap==0.44.1\n"
        "pip install pandas==2.1.4 matplotlib==3.8.2 seaborn==0.13.1 Pillow==10.2.0 h5py==3.10.0\n"
        "```\n\n"
        "After installing, restart the app: `streamlit run app.py`"
    )
    st.stop()


# ════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════
def run_predict(X_raw: np.ndarray):
    X = scaler.transform(X_raw).astype(np.float32)
    if selector is not None:
        X = selector.transform(X).astype(np.float32)
    X = np.nan_to_num(X)
    probs  = model.predict(X.reshape(-1,1,X.shape[1]), batch_size=256, verbose=0)
    preds  = np.argmax(probs, axis=1)
    return le.inverse_transform(preds), probs.max(axis=1)*100, probs

def badge(label: str) -> str:
    l = label.lower()
    c = "b-benign" if "benign" in l else "b-mirai" if "mirai" in l else "b-gafgyt"
    return f'<span class="badge {c}">{label}</span>'

def safe_img(name):
    p = fp(name)
    return Image.open(p) if os.path.exists(p) else None

def normalise_shap(sv_raw, n_cls):
    """Always returns list of (n, n_feat) arrays, one per class."""
    if isinstance(sv_raw, list):
        return [s if s.ndim==2 else s[:,:,0] for s in sv_raw]
    if sv_raw.ndim == 3:
        return [sv_raw[:,:,i] for i in range(sv_raw.shape[2])]
    return [sv_raw]   # single class fallback


# ════════════════════════════════════════════════════════════════
#  SAMPLE CSV GENERATOR
# ════════════════════════════════════════════════════════════════
@st.cache_data
def make_sample_csv() -> bytes:
    rng   = np.random.default_rng(99)
    n_feat= NUM_FEATURES or 115
    cols  = FEATURE_COLS or [f"feat_{i}" for i in range(n_feat)]

    # Traffic fingerprints — tuned to produce realistic N-BaIoT values
    FP = {
        "benign":         (1.5,  0.5,  []),
        "mirai_udp":      (8.0,  3.0,  [0,3,6,15,30,60,85]),
        "mirai_syn":      (7.0,  2.5,  [1,4,7,16,31,61,86]),
        "mirai_ack":      (7.5,  2.5,  [2,5,8,17,32,62,87]),
        "mirai_scan":     (5.0,  2.0,  [0,1,2,18,33]),
        "mirai_udpplain": (9.0,  3.5,  [0,3,6,19,34]),
        "gafgyt_udp":     (8.5,  3.0,  [9,10,11,20,35]),
        "gafgyt_tcp":     (7.5,  2.8,  [12,13,14,21,36]),
        "gafgyt_combo":   (10.0, 4.0,  [0,9,18,27,37]),
        "gafgyt_junk":    (6.0,  2.0,  [5,14,23,32,41]),
        "gafgyt_scan":    (4.5,  1.8,  [1,10,19,28,42]),
    }
    rows = []
    for cls in CLASSES:
        key = next((k for k in FP if k in cls.lower()), "benign")
        base, scale, hot = FP[key]
        for _ in range(5):
            row = rng.uniform(max(0.0, base-scale), base+scale,
                              size=n_feat).astype(np.float64)
            for hi in hot:
                if hi < n_feat:
                    row[hi] = rng.uniform(base*8, base*20)
            rows.append(list(row) + [cls])

    df = pd.DataFrame(rows, columns=cols+["true_label"])
    return df.sample(frac=1, random_state=7).reset_index(drop=True)\
             .to_csv(index=False).encode("utf-8")


# ════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛡️ IoT Botnet Detector")
    st.markdown(f"**Model:** `{assets['model_file']}`")
    st.markdown(f"**Classes:** {NUM_CLASSES}  |  **Features:** {NUM_FEATURES}")
    st.markdown("---")
    for name, ok in [("Keras model",       model    is not None),
                     ("Label encoder",     le       is not None),
                     ("Scaler",            scaler   is not None),
                     ("Var. selector",     selector is not None),
                     ("Meta JSON",         bool(meta))]:
        st.markdown(f"{'🟢' if ok else '🔴'} {name}")
    with st.expander("🔎 Path diagnostics"):
        st.code(
            f"Script : {_SCRIPT_DIR}\n"
            f"Bundle : {_BUNDLE_DIR}\n"
            f"Bundle exists: {os.path.isdir(_BUNDLE_DIR)}\n"
            f"BASE   : {BASE}",
            language="text"
        )
        for _chk in ["best_model.h5","label_encoder.pkl",
                     "scaler.pkl","variance_selector.pkl","meta.json"]:
            _e = os.path.exists(fp(_chk))
            st.markdown(f"{'🟢' if _e else '🔴'} `{_chk}`")
    st.markdown("---")
    page = st.radio("Navigate", [
        "📊  Dashboard",
        "🔍  Live Prediction",
        "📁  Batch Upload ",
        "📈  Training Results",
        "🔥  SHAP Analysis",
        "ℹ️   About",
    ])
    st.markdown("---")
    st.caption("N-BaIoT · 9 IoT devices · Mirai + Gafgyt")


# ════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD
# ════════════════════════════════════════════════════════════════
if page == "📊  Dashboard":
    st.title("🛡️ Hybrid Double DQN and LSTM — IoT Botnet Detection")
    st.markdown("**N-BaIoT dataset · 115 features · 11 traffic classes · "
                "Mirai , Gafgyt , Benign**")
    st.markdown("---")

    kpis = [
        (f"{meta.get('test_accuracy',0)*100:.2f}%",  "Test Accuracy"),
        (f"{meta.get('test_f1',0)*100:.2f}%",         "Weighted F1"),
        (f"{meta.get('test_precision',0)*100:.2f}%",  "Precision"),
        (f"{meta.get('test_recall',0)*100:.2f}%",     "Recall"),
        (f"{meta.get('macro_auc',0):.4f}",            "Macro AUC"),
        (str(NUM_CLASSES),                             "Classes"),
        (str(NUM_FEATURES),                            "Input Features"),
        (str(meta.get('num_features_filtered','—')),   "After Selection"),
    ]
    html = '<div class="kpi-row">'
    for v,l in kpis:
        html += (f'<div class="kpi-card">'
                 f'<div class="kpi-val">{v}</div>'
                 f'<div class="kpi-lbl">{l}</div></div>')
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

    st.markdown('<div class="sec">Traffic Classes Detected</div>',
                unsafe_allow_html=True)
    cols4 = st.columns(4)
    for i, cls in enumerate(CLASSES):
        cols4[i%4].markdown(badge(cls)+"&nbsp;", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="sec">Architecture at a Glance</div>',
                unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.markdown("**LSTM Branch**")
    c1.code("Input(1, 115)\n→ LSTM(128, seq=True)+BN+Drop\n"
            "→ LSTM(64)+BN+Drop\n→ 64-D vector", language="text")
    c2.markdown("**Double DQN Branch**")
    c2.code("Input(1,115)→Flatten\n→ Dense(256,ReLU)+BN+Drop\n"
            "→ Dense(128,ReLU)+BN+Drop\n→ 128-D vector\n"
            "Online + Target  τ=0.01", language="text")
    c3.markdown("**Hybrid Merge → Head**")
    c3.code("Concat([64,128])→192-D\n→ Dense(256)+BN+Drop(0.4)\n"
            "→ Dense(128)+Drop(0.3)\n→ Softmax(11)", language="text")

    st.markdown("---")
    st.markdown('<div class="sec">Results Preview</div>',
                unsafe_allow_html=True)
    ca, cb = st.columns(2)
    img_cm = safe_img("confusion_matrix.png")
    img_f1 = safe_img("metrics_per_class.png")
    if img_cm: ca.image(img_cm, caption="Confusion Matrix",      use_column_width=True)
    else:       ca.info("confusion_matrix.png not found")
    if img_f1: cb.image(img_f1, caption="F1/Precision/Recall",   use_column_width=True)
    else:       cb.info("metrics_per_class.png not found")


# ════════════════════════════════════════════════════════════════
#  PAGE 2 — LIVE PREDICTION
# ════════════════════════════════════════════════════════════════
elif page == "🔍  Live Prediction":
    st.title("🔍 Live Single-Row Prediction")
    st.markdown("Pick a traffic preset → adjust sliders → click **Predict**.")
    if not MODEL_READY:
        st.error("Model not ready. Check sidebar."); st.stop()

    presets = {
        "Custom (all zeros)":    [0.0]*10,
        "Normal benign traffic": [1.5,1.2,0.8,1.0,0.5, 1.1,0.9,0.7,1.3,0.6],
        "Mirai UDP flood":       [180,95,220,160,140,  75, 88,110,200,130],
        "Mirai SYN flood":       [150,88,190,140,120,  68, 80, 95,170,115],
        "Gafgyt combo attack":   [130,75,160,120,100,  60, 72, 85,150,100],
        "Gafgyt UDP flood":      [140,80,175,130,110,  65, 78, 90,160,108],
    }
    profile = st.selectbox("Traffic profile preset:", list(presets.keys()))
    pvals   = presets[profile]

    shap_top  = meta.get("shap_top20_features", SEL_COLS[:20])
    sliders_f = shap_top[:10] if len(shap_top)>=10 else (FEATURE_COLS[:10])

    st.markdown('<div class="sec">Top-10 SHAP Features (raw scale 0–500)</div>',
                unsafe_allow_html=True)
    cols2 = st.columns(2)
    uvals = {}
    for i, feat in enumerate(sliders_f):
        default = float(min(pvals[i], 500.0)) if i < len(pvals) else 0.0
        uvals[feat] = cols2[i%2].slider(
            f"`{feat}`", 0.0, 500.0, default, 0.5, key=f"sl{i}"
        )

    if st.button("🚀 Predict Now", use_container_width=True, type="primary"):
        fvec = np.zeros((1, NUM_FEATURES), dtype=np.float32)
        for feat, val in uvals.items():
            if feat in FEATURE_COLS:
                fvec[0, FEATURE_COLS.index(feat)] = val
        try:
            labels, conf, probs = run_predict(fvec)
            pl, pc, pp = labels[0], conf[0], probs[0]
            st.markdown("---")
            r1, r2 = st.columns([1,2])
            r1.markdown("**Prediction:**")
            r1.markdown(badge(pl), unsafe_allow_html=True)
            r1.metric("Confidence", f"{pc:.2f}%")
            r2.markdown("**Top-6 class probabilities:**")
            for ci in np.argsort(pp)[::-1][:6]:
                r2.progress(int(pp[ci]*100),
                            text=f"{CLASSES[ci]:26s} {pp[ci]*100:.3f}%")
            fig, ax = plt.subplots(figsize=(11,3))
            clrs = ["#4cdb8c" if "benign" in c.lower()
                    else "#c07ef0" if "mirai" in c.lower()
                    else "#f07070" for c in CLASSES]
            ax.bar(CLASSES, pp*100, color=clrs, edgecolor="none")
            ax.set_ylabel("Probability (%)"); plt.xticks(rotation=42, ha="right", fontsize=8)
            ax.set_title("Full class probability distribution", fontsize=10)
            plt.tight_layout(); st.pyplot(fig); plt.close()
        except Exception as e:
            st.error(f"Prediction error: {e}"); st.exception(e)


# ════════════════════════════════════════════════════════════════
#  PAGE 3 — BATCH UPLOAD + LIVE SHAP
# ════════════════════════════════════════════════════════════════
elif page == "📁  Batch Upload ":
    st.title("📁 Batch Upload — Predict and SHAP")
    if not MODEL_READY:
        st.error("Model not ready. Check sidebar."); st.stop()

    # ── Step 1: Download sample ──────────────────────────────────
    st.markdown('<div class="sec">Step 1 — Download Sample CSV</div>',
                unsafe_allow_html=True)

    with st.expander("What is in the sample CSV?"):
        st.markdown(f"""
The sample has **{NUM_CLASSES*5} rows** (5 per class) with realistic
N-BaIoT-like feature values matching your trained model's exact
{NUM_FEATURES} feature columns.

- **Benign rows** → very low feature values (~1–5 raw)
- **Mirai rows** → high values + spikes on UDP/SYN/ACK features
- **Gafgyt rows** → high values + spikes on combo/junk/scan features
- **`true_label` column** → enables upload accuracy display

Download → upload back → see predictions + SHAP in one click.
        """)

    sample_bytes = make_sample_csv()
    st.download_button(
        label=(f"⬇️  Download  sample_traffic.csv  "
               f"({NUM_CLASSES*5} rows · {NUM_CLASSES} classes · "
               f"{NUM_FEATURES} features)"),
        data=sample_bytes, file_name="sample_traffic.csv",
        mime="text/csv", use_container_width=True, type="primary"
    )
    with st.expander("Preview sample (top 11 rows, key features only)"):
        prev = pd.read_csv(io.BytesIO(sample_bytes))
        show_cols = (meta.get("shap_top20_features",[])[:6] + ["true_label"])
        show_cols = [c for c in show_cols if c in prev.columns]
        st.dataframe(prev[show_cols].head(11), use_container_width=True)
        st.caption(f"Full file: {NUM_FEATURES+1} columns "
                   f"({NUM_FEATURES} features + true_label)")

    st.markdown("---")

    # ── Step 2: Upload ───────────────────────────────────────────
    st.markdown('<div class="sec">Step 2 — Upload CSV</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload traffic CSV (115 feature columns)",
                                type=["csv"])
    if uploaded is None:
        st.info("⬆️ Upload a CSV above to start. "
                "Download the sample above if you don't have one yet.")
        st.stop()

    try:
        df_up = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read CSV: {e}"); st.stop()
    st.success(f"Loaded **{len(df_up):,} rows** × {df_up.shape[1]} columns")

    true_labels = None
    if "true_label" in df_up.columns:
        true_labels = df_up["true_label"].values
        df_up = df_up.drop(columns=["true_label"])
        st.info("✅ `true_label` column detected — accuracy will be shown.")

    for mc in [c for c in FEATURE_COLS if c not in df_up.columns]:
        df_up[mc] = 0.0
    df_up = df_up[FEATURE_COLS]
    X_up  = np.nan_to_num(df_up.values.astype(np.float32))

    # ── Step 3: Predict ──────────────────────────────────────────
    st.markdown('<div class="sec">Step 3 — Predictions</div>',
                unsafe_allow_html=True)
    with st.spinner("Predicting…"):
        pred_labels, confidence, prob_matrix = run_predict(X_up)

    result = pd.DataFrame({
        "Row":            range(1, len(pred_labels)+1),
        "Predicted":      pred_labels,
        "Confidence (%)": np.round(confidence, 3),
        "Type":           ["Benign" if "benign" in l.lower()
                           else "Attack" for l in pred_labels],
    })
    if true_labels is not None:
        result["True Label"] = true_labels
        result["Correct"]    = pred_labels == true_labels
        acc = (pred_labels == true_labels).mean() * 100
        st.metric("Upload Accuracy", f"{acc:.2f}%",
                  delta=f"{acc - meta.get('test_accuracy',0)*100:+.2f}% vs test")

    st.dataframe(result, use_container_width=True, height=280)

    counts = pd.Series(pred_labels).value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
                colors=plt.cm.tab20(np.linspace(0,1,len(counts))),
                startangle=140)
    axes[0].set_title("Prediction distribution")
    bclrs = ["#4cdb8c" if "benign" in c.lower()
             else "#c07ef0" if "mirai" in c.lower()
             else "#f07070" for c in counts.index]
    axes[1].barh(counts.index, counts.values, color=bclrs)
    axes[1].set_xlabel("Count"); axes[1].set_title("Class counts")
    plt.tight_layout(); st.pyplot(fig); plt.close()

    fig2, ax2 = plt.subplots(figsize=(9, 3))
    ax2.hist(confidence, bins=30, color="#4da6e8", edgecolor="none", alpha=0.85)
    ax2.axvline(confidence.mean(), color="#f0c040", linestyle="--",
                linewidth=1.5, label=f"Mean {confidence.mean():.1f}%")
    ax2.set_xlabel("Confidence (%)"); ax2.set_ylabel("Frequency")
    ax2.set_title("Confidence distribution"); ax2.legend()
    plt.tight_layout(); st.pyplot(fig2); plt.close()

    st.download_button("⬇️ Download predictions.csv",
                       result.to_csv(index=False).encode(),
                       "predictions.csv", "text/csv")

    # ── Step 4: Live SHAP ────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="sec">Step 4 — Live SHAP Explanation</div>',
                unsafe_allow_html=True)

    c_s1, c_s2 = st.columns(2)
    max_shap  = c_s1.slider("Rows to explain", 10, min(80, len(X_up)),
                             min(30, len(X_up)), 5)
    shap_cls  = c_s2.selectbox("Explain class:", CLASSES, index=0)

    if st.button("🔥 Run SHAP Analysis", use_container_width=True, type="primary"):
        try:
            import shap as shap_lib

            X_sc = scaler.transform(X_up[:max_shap]).astype(np.float32)
            if selector is not None:
                X_sc = selector.transform(X_sc).astype(np.float32)
            X_sc = np.nan_to_num(X_sc)
            feat_names = SEL_COLS if SEL_COLS else FEATURE_COLS

            def pred_shap(X_2d):
                X_2d = np.array(X_2d, dtype=np.float32)
                return model.predict(X_2d.reshape(-1,1,X_2d.shape[1]), verbose=0)

            with st.spinner(f"Computing SHAP for {max_shap} rows (~1–3 min)…"):
                bg      = shap_lib.kmeans(X_sc, min(30, len(X_sc)))
                exp_obj = shap_lib.KernelExplainer(pred_shap, bg)
                sv_raw  = exp_obj.shap_values(X_sc, nsamples=80)

            sv_list  = normalise_shap(sv_raw, NUM_CLASSES)
            cls_idx  = CLASSES.index(shap_cls) if shap_cls in CLASSES else 0
            sv       = sv_list[cls_idx]

            mean_abs_all = np.mean([np.abs(s).mean(0) for s in sv_list], axis=0)
            top15_idx    = np.argsort(mean_abs_all)[-15:][::-1]
            top15_feats  = [feat_names[i] for i in top15_idx]
            top15_vals   = mean_abs_all[top15_idx]
            top10_idx    = top15_idx[:10]
            top10_feats  = [feat_names[i] for i in top10_idx]

            # Plot 1: Beeswarm
            st.markdown(f"**SHAP Beeswarm — class: `{shap_cls}`**")
            fig1, _ = plt.subplots(figsize=(10,6))
            shap_lib.summary_plot(sv, X_sc, feature_names=feat_names,
                                  show=False, max_display=15)
            plt.title(f"Beeswarm — {shap_cls}", fontsize=10)
            plt.tight_layout(); st.pyplot(fig1); plt.close()

            # Plot 2: Global bar
            st.markdown("**Global Feature Importance (mean |SHAP|, all classes)**")
            fig2, ax2 = plt.subplots(figsize=(9,6))
            bars = ax2.barh(top15_feats[::-1], top15_vals[::-1], color="#5c85d6")
            ax2.bar_label(bars, fmt="%.5f", padding=2, fontsize=8)
            ax2.set_xlabel("Mean |SHAP value|")
            ax2.set_title("Top 15 features — global SHAP")
            ax2.grid(axis="x", alpha=0.3)
            plt.tight_layout(); st.pyplot(fig2); plt.close()

            # Plot 3: Waterfall for row 1
            st.markdown("**SHAP Waterfall — Row 1 (how prediction was built)**")
            ev = exp_obj.expected_value
            base_val = (float(ev[cls_idx])
                        if isinstance(ev, (list,np.ndarray)) else float(ev))
            shap_exp = shap_lib.Explanation(
                values=sv[0], base_values=base_val,
                data=X_sc[0], feature_names=feat_names
            )
            fig3, _ = plt.subplots(figsize=(10,6))
            shap_lib.waterfall_plot(shap_exp, max_display=15, show=False)
            plt.title(f"Waterfall (Row 1) — {shap_cls}", fontsize=10)
            plt.tight_layout(); st.pyplot(fig3); plt.close()

            # Plot 4: Heatmap
            st.markdown("**SHAP Heatmap — all classes × top-10 features**")
            heat_mat = np.array([
                np.abs(sv_list[c]).mean(0)[top10_idx]
                for c in range(len(sv_list))
            ])
            fig4, ax4 = plt.subplots(figsize=(14,6))
            sns.heatmap(heat_mat, xticklabels=top10_feats,
                        yticklabels=CLASSES[:len(sv_list)],
                        cmap="YlOrRd", annot=True, fmt=".4f",
                        linewidths=0.3, ax=ax4)
            ax4.set_title("Mean |SHAP| per class × top-10 features", fontsize=10)
            ax4.set_xlabel("Feature"); ax4.set_ylabel("Class")
            plt.xticks(rotation=40, ha="right", fontsize=8)
            plt.tight_layout(); st.pyplot(fig4); plt.close()

            # Raw SHAP table
            with st.expander("Raw SHAP values (first 5 rows, top-15 features)"):
                sdf = pd.DataFrame(sv, columns=feat_names)
                sdf.insert(0, "Predicted", pred_labels[:max_shap])
                st.dataframe(sdf[["Predicted"]+top15_feats].head(5),
                             use_container_width=True)

            st.success("✅ SHAP analysis complete — 4 plots generated.")

        except Exception as e:
            st.error(f"SHAP error: {e}"); st.exception(e)


# ════════════════════════════════════════════════════════════════
#  PAGE 4 — TRAINING RESULTS
# ════════════════════════════════════════════════════════════════
elif page == "📈  Training Results":
    st.title("📈 Training Results")
    st.markdown("All charts generated from the Google Colab training run.")
    st.markdown("---")

    if meta:
        st.markdown('<div class="sec">Numeric Summary</div>',
                    unsafe_allow_html=True)
        sm = {"Test Accuracy": f"{meta.get('test_accuracy',0)*100:.4f}%",
              "Weighted F1":   f"{meta.get('test_f1',0)*100:.4f}%",
              "Precision":     f"{meta.get('test_precision',0)*100:.4f}%",
              "Recall":        f"{meta.get('test_recall',0)*100:.4f}%",
              "Macro AUC":     f"{meta.get('macro_auc',0):.6f}",
              "Rows/class":    f"{meta.get('rows_per_label',0):,}",
              "Raw feats":     str(meta.get('num_features_raw','—')),
              "After sel.":    str(meta.get('num_features_filtered','—'))}
        sc = st.columns(4)
        for i,(k,v) in enumerate(sm.items()):
            sc[i%4].metric(k, v)

    st.markdown("---")
    img_tc = safe_img("training_curves.png")
    if img_tc:
        st.markdown('<div class="sec">Training & Validation Curves</div>',
                    unsafe_allow_html=True)
        st.image(img_tc, use_column_width=True)
        st.caption("Blue=train, Orange dashed=validation. "
                   "Early stop fires when val_accuracy stops improving for 8 epochs.")

    st.markdown("---")
    col1, col2 = st.columns(2)
    img_cm = safe_img("confusion_matrix.png")
    img_f1 = safe_img("metrics_per_class.png")
    with col1:
        if img_cm:
            st.markdown('<div class="sec">Confusion Matrix</div>',
                        unsafe_allow_html=True)
            st.image(img_cm, use_column_width=True)
            st.caption("Diagonal = correct predictions. "
                       "Off-diagonal = misclassifications.")
    with col2:
        if img_f1:
            st.markdown('<div class="sec">F1 / Precision / Recall</div>',
                        unsafe_allow_html=True)
            st.image(img_f1, use_column_width=True)
            st.caption("Blue=F1, Green=Precision, Orange=Recall per class.")

    st.markdown("---")
    img_roc = safe_img("roc_curves.png")
    if img_roc:
        st.markdown('<div class="sec">ROC Curves (one-vs-rest)</div>',
                    unsafe_allow_html=True)
        st.image(img_roc, use_column_width=True)
        st.caption("AUC→1.0 = perfect class separation.")

    if meta.get("auc_per_class"):
        st.markdown("---")
        st.markdown('<div class="sec">AUC per Class</div>',
                    unsafe_allow_html=True)
        auc_df = pd.DataFrame({
            "Class": list(meta["auc_per_class"].keys()),
            "AUC":   [round(v,6) for v in meta["auc_per_class"].values()]
        }).sort_values("AUC", ascending=False).reset_index(drop=True)
        auc_df.index += 1
        st.dataframe(auc_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════
#  PAGE 5 — PRE-COMPUTED SHAP
# ════════════════════════════════════════════════════════════════
elif page == "🔥  SHAP Analysis":
    st.title("🔥 SHAP Explainability Analysis")
    st.markdown("Pre-computed from Colab — 110 test samples, "
                "165 background rows, 80 perturbations per sample.")
    st.markdown("---")

    for fname, title, cap in [
        ("shap_summary_benign.png",
         "SHAP Beeswarm — Benign Class",
         "Each dot = one test sample. Red=high feature value, Blue=low. "
         "Horizontal position = impact on benign class prediction."),
        ("shap_top20_global.png",
         "Top 20 Features — Global Importance",
         "Mean |SHAP| averaged across ALL 11 classes. "
         "Longer bar = more globally important."),
        ("shap_attack_bar.png",
         "SHAP Bar — Attack Class",
         "Mean |SHAP| for one specific attack class. "
         "Shows which features detect that attack."),
        ("shap_class_feature_heatmap.png",
         "Heatmap — Per Class × Top-10 Features",
         "Strongest output for your project report. "
         "Each cell = mean |SHAP| for that class-feature pair."),
    ]:
        img = safe_img(fname)
        if img:
            st.markdown(f'<div class="sec">{title}</div>',
                        unsafe_allow_html=True)
            st.image(img, use_column_width=True)
            st.caption(cap)
            st.markdown("---")
        else:
            st.info(f"`{fname}` not found.")

    if meta.get("shap_top20_features"):
        st.markdown('<div class="sec">Top 20 Features Table</div>',
                    unsafe_allow_html=True)
        tbl = pd.DataFrame({
            "Rank":         range(1, len(meta["shap_top20_features"])+1),
            "Feature Name": meta["shap_top20_features"],
            "Mean |SHAP|":  [round(v,8)
                             for v in meta.get("shap_top20_values",[])]
        })
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        st.markdown("""
**Feature name guide:**
- `MI_dir_*` — Mutual information of traffic direction over a time window
- `HH_*` — Host-to-host packet statistics (size mean, variance, covariance)
- `HpHp_*` — Port-pair statistics (covariance, PCC) — key for scan detection
- `HH_jit_*` — Jitter between host pairs — near-zero in floods, high in benign
        """)


# ════════════════════════════════════════════════════════════════
#  PAGE 6 — ABOUT
# ════════════════════════════════════════════════════════════════
elif page == "ℹ️   About":
    st.title("ℹ️ About This Project")
    st.markdown("---")
    st.markdown(f"""
### Hybrid Double DQN LSTM Model for Intelligent Botnet Detection with SHAP-Based Analysis

---
### Dataset — N-BaIoT
| Property | Detail |
|---|---|
| IoT devices | 9 real devices (doorbells, baby monitors, webcams, thermostats) |
| Total samples | ~7.06 million traffic records |
| Features | 115 statistical network traffic features |
| Attack families | Mirai (5 subtypes) + Gafgyt/Bashlite (5 subtypes) + Benign |
| Classes used | {NUM_CLASSES} |
| Loaded per class | {meta.get('rows_per_label',10000):,} rows |

---
### Why This Architecture
| Component | Purpose |
|---|---|
| LSTM (128→64) | Temporal traffic pattern extraction |
| Double DQN (256→128) | Stable Q-value feature learning |
| Concatenate merge | 192-D fused representation |
| Classifier head | Dense(256)→Dense(128)→Softmax(11) |
| Soft target update τ=0.01 | Prevents Q-value overestimation |

---
### References
| Paper | Venue |
|---|---|
| N-BaIoT — Meidan et al. | IEEE Pervasive Computing 2018 |
| Double DQN — Van Hasselt et al. | AAAI 2016 |
| LSTM — Hochreiter & Schmidhuber | Neural Computation 1997 |
| SHAP — Lundberg & Lee | NeurIPS 2017 |
    """)