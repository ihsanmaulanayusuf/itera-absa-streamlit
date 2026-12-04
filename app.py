import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer

# Konfigurasi Halaman
st.set_page_config(
    page_title="ABSA Ulasan ITERA",
    page_icon="🎓",
    layout="centered",
)

ASPEK_INFO = {
    "lingkungan_aksesibilitas": {
        "nama": "Lingkungan & Aksesibilitas",
        "deskripsi": "Kondisi cuaca, penghijauan, akses jalan, transportasi, dan area parkir kampus.",
    },
    "fasilitas_infrastruktur": {
        "nama": "Fasilitas & Infrastruktur",
        "deskripsi": "Gedung kuliah, laboratorium, Wi-Fi, kantin, tempat ibadah, dan sarana penunjang.",
    },
    "akademik_layanan_reputasi": {
        "nama": "Akademik, Layanan & Reputasi",
        "deskripsi": "Kualitas dosen, proses perkuliahan, layanan administrasi, dan citra institusi.",
    },
}

INV_LABEL = {0: "Negatif", 1: "Netral", 2: "Positif"}
WARNA_BADGE = {
    "Positif": "🟢 **Positif**",
    "Netral": "🟡 **Netral**",
    "Negatif": "🔴 **Negatif**",
}


@st.cache_resource
def load_models():
    bert_name = "indolem/indobertweet-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    bert_model = AutoModel.from_pretrained(bert_name)
    bert_model.eval()

    xgb_models = {
        aspek: [
            joblib.load(f"saved_models/{aspek}_hybrid_fold{f}.joblib")
            for f in range(1, 6)
        ]
        for aspek in ASPEK_INFO.keys()
    }
    return tokenizer, bert_model, xgb_models


def get_embedding(text: str, tokenizer, bert_model):
    inputs = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].numpy()
    return cls_emb


# --- TAMPILAN UTAMA ---
st.title("🎓 Analisis Sentimen Berbasis Aspek (ABSA)")
st.subheader("Ulasan Institut Teknologi Sumatera (ITERA)")
st.caption("Arsitektur: Hybrid IndoBERTweet Embedding + Ensemble 5-Fold XGBoost")

with st.spinner("Memuat model IndoBERTweet & XGBoost..."):
    tokenizer, bert_model, xgb_models = load_models()

# Contoh ulasan cepat untuk demo pameran
contoh_ulasan = st.selectbox(
    "Pilih contoh ulasan untuk demo cepat (atau ketik sendiri di bawah):",
    [
        "-- Ketik ulasan manual --",
        "Dosennya ramah dan kompeten, tapi parkiran motor sering penuh dan panas banget pas siang.",
        "Kampusnya luas dan asri, gedung kuliah baru juga sudah nyaman ber-AC.",
        "Pelayanan administrasi akademik lumayan membantu, cuma akses jalan menuju gerbang belakang masih rusak.",
    ],
)

default_text = "" if contoh_ulasan == "-- Ketik ulasan manual --" else contoh_ulasan
ulasan_input = st.text_area(
    "Masukkan teks ulasan mengenai ITERA:",
    value=default_text,
    height=120,
    placeholder="Tulis ulasan kampus ITERA di sini...",
)

if st.button("🔍 Analisis Sentimen", type="primary", use_container_width=True):
    if not ulasan_input.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        with st.spinner("Mengekstrak fitur semantik & memprediksi..."):
            emb = get_embedding(ulasan_input, tokenizer, bert_model)

            st.markdown("---")
            st.markdown("### 📊 Hasil Prediksi per Aspek")

            for aspek_key, info in ASPEK_INFO.items():
                # Soft voting dari 5 fold
                probs_list = [
                    m.predict_proba(emb)[0] for m in xgb_models[aspek_key]
                ]
                avg_probs = np.mean(probs_list, axis=0)
                pred_idx = int(np.argmax(avg_probs))
                pred_label = INV_LABEL[pred_idx]

                with st.container(border=True):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{info['nama']}**")
                        st.caption(info["deskripsi"])
                    with col2:
                        st.markdown(f"### {WARNA_BADGE[pred_label]}")

                    # Bar probabilitas tiap kelas
                    df_prob = pd.DataFrame(
                        {
                            "Sentimen": ["Negatif", "Netral", "Positif"],
                            "Probabilitas (%)": [
                                round(float(avg_probs[0]) * 100, 1),
                                round(float(avg_probs[1]) * 100, 1),
                                round(float(avg_probs[2]) * 100, 1),
                            ],
                        }
                    )
                    st.bar_chart(
                        df_prob.set_index("Sentimen"),
                        height=140,
                        horizontal=True,
                    )