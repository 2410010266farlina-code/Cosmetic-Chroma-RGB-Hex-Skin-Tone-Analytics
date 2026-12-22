import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Konfirmasi Shade",
    page_icon="💄",
    layout="centered"
)

# Tampilan sederhana: warna lembut, tanpa mengubah alur prediksi
st.markdown("""
<style>
    .stApp {
        background-color: #fffaf7;
    }
    h1, h2, h3 {
        color: #594443;
    }
    .subtitle {
        color: #8a7772;
        font-size: 0.95rem;
        margin-top: -12px;
        margin-bottom: 18px;
    }
    .stAlert {
        border-radius: 10px;
    }
    div[data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #eaded8;
        border-radius: 12px;
        padding: 20px;
    }
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #b98282;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #986767;
        color: white;
        border: none;
    }
    div[data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #eee1dc;
        border-radius: 10px;
        padding: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load("model.joblib")


try:
    b = load()
except Exception as e:
    st.error("Model belum berhasil dimuat. Pastikan model.joblib berada di folder yang sama dengan app.py.")
    st.exception(e)
    st.stop()

d, rng, opt = b["defaults"], b["ranges"], b["options"]

st.title("💄 Prediksi Konfirmasi Shade")
st.markdown(
    '<p class="subtitle">Klasifikasi konfirmasi shade berdasarkan karakteristik warna kulit.</p>',
    unsafe_allow_html=True
)

h, m = b["holdout"], b["metrics"]
st.caption(
    f"Model: {b['name']}  |  Data uji: balanced accuracy {h['balanced_accuracy']:.2f}, "
    f"ROC-AUC {h['roc_auc']:.2f}  |  Rata-rata CV ulang: "
    f"{m['balanced_accuracy']:.2f}, {m['roc_auc']:.2f}"
)
st.caption("Isi nilai analisis sesuai keluaran sistem pemindaian wajah. Nilai awal hanyalah median data latih.")

if not b["metrics"]["layak"]:
    st.warning("Akurasi model masih rendah. Hasil ini hanya untuk demo, bukan dasar keputusan.")

labels = {
    "undertoneConfidence": "Keyakinan undertone (%)",
    "faceWidth": "Lebar wajah (piksel)",
    "pixelsAnalyzed": "Piksel dianalisis",
    "pixelsFiltered": "Piksel lolos filter",
    "clusterConfidence": "Keyakinan klaster (%)",
    "colorDistance": "Jarak warna",
    "matchConfidence": "Keyakinan kecocokan (%)",
    "dist1": "Jarak shade terdekat ke-1",
    "dist2": "Jarak shade terdekat ke-2",
    "dist3": "Jarak shade terdekat ke-3",
    "skinTone": "Skin tone",
    "undertone": "Undertone kulit",
    "matchUndertone": "Undertone shade",
    "shadeCode": "Kode shade",
}

st.subheader("Masukkan Data Analisis")
st.write("Pilih warna kulit dominan, kemudian lengkapi informasi di bawah ini.")

with st.form("input"):
    hex_color = st.color_picker(
        "Warna kulit dominan",
        "#{:02x}{:02x}{:02x}".format(int(d["R"]), int(d["G"]), int(d["B"]))
    )
    row = {k: int(hex_color[i:i+2], 16) for k, i in zip("RGB", (1, 3, 5))}

    st.markdown("**Karakteristik kulit dan shade**")
    cols = st.columns(2)
    for i, c in enumerate([c for c in b["columns"] if c not in row]):
        with cols[i % 2]:
            if c in opt:
                row[c] = st.selectbox(
                    labels[c], opt[c], index=opt[c].index(d[c])
                )
            else:
                row[c] = st.number_input(
                    labels[c], min_value=0.0, value=float(d[c])
                )

    ok = st.form_submit_button("Prediksi Shade", use_container_width=True)

if ok:
    X = pd.DataFrame([row])[b["columns"]]
    pred = int(b["model"].predict(X)[0])
    prob = float(b["model"].predict_proba(X)[0, 1])

    st.divider()
    st.subheader("Hasil Prediksi")

    if pred == 1:
        st.success("Prediksi: shade akan DIKONFIRMASI")
    else:
        st.error("Prediksi: shade TIDAK dikonfirmasi")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Skor model untuk konfirmasi", f"{prob:.0%}")
    with col2:
        st.markdown("**Warna yang dipilih**")
        st.markdown(
            f'<div style="height:38px; width:100%; border-radius:7px; '
            f'background:{hex_color}; border:1px solid #ddd;"></div>'
            f'<small>{hex_color.upper()}</small>',
            unsafe_allow_html=True
        )

    st.caption("Skor belum dikalibrasi, jadi bukan peluang yang akurat.")

    outside = [
        labels.get(c, c)
        for c, (lo, hi) in rng.items()
        if c in row and not lo <= row[c] <= hi
    ]
    if outside:
        st.info("Di luar rentang data latih: " + ", ".join(outside))
