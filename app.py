import joblib
import numpy as np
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
        "deskripsi": "Cuaca, penghijauan, jalan, transportasi, & parkir.",
    },
    "fasilitas_infrastruktur": {
        "nama": "Fasilitas & Infrastruktur",
        "deskripsi": "Gedung kuliah, lab, Wi-Fi, kantin, & sarana kampus.",
    },
    "akademik_layanan_reputasi": {
        "nama": "Akademik, Layanan & Reputasi",
        "deskripsi": "Dosen, perkuliahan, administrasi, & citra kampus.",
    },
}

INV_LABEL = {0: "Negatif", 1: "Netral", 2: "Positif"}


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
st.title("🎓 Analisis Sentimen Ulasan ITERA")
st.caption("Model: Hybrid IndoBERTweet + Ensemble 5-Fold XGBoost")

with st.spinner("Memuat model..."):
    tokenizer, bert_model, xgb_models = load_models()

contoh_ulasan = st.selectbox(
    "Pilih contoh ulasan (atau ketik sendiri di bawah):",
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
    height=100,
    placeholder="Tulis ulasan kampus ITERA di sini...",
)

if st.button("🔍 Analisis Sentimen", type="primary", use_container_width=True):
    if not ulasan_input.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        with st.spinner("Menganalisis sentimen..."):
            emb = get_embedding(ulasan_input, tokenizer, bert_model)

            st.markdown("---")
            st.subheader("Hasil Sentimen per Aspek")

            cols = st.columns(3)
            for idx, (aspek_key, info) in enumerate(ASPEK_INFO.items()):
                # Tetap pakai soft voting 5 fold di belakang layar agar akurat
                probs_list = [
                    m.predict_proba(emb)[0] for m in xgb_models[aspek_key]
                ]
                avg_probs = np.mean(probs_list, axis=0)
                pred_label = INV_LABEL[int(np.argmax(avg_probs))]

                with cols[idx]:
                    with st.container(border=True):
                        st.markdown(f"**{info['nama']}**")
                        st.caption(info["deskripsi"])
                        if pred_label == "Positif":
                            st.success("🟢 **Positif**")
                        elif pred_label == "Negatif":
                            st.error("🔴 **Negatif**")
                        else:
                            st.warning("🟡 **Netral**")