import os
import subprocess
from collections import Counter
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel
from sklearn.preprocessing import normalize

# --- RUTAS DE BLAST ---
RUTA_BLAST = "./src/blast/"
DB_NAME = os.path.join(RUTA_BLAST, "db_enzimas")
TEMP_QUERY = "temp_query.fasta"
TEMP_RESULT = "resultado_temporal.xml"

# --- ASIGNACIÓN DE PERMISOS INMEDIATA EN EL ARRANQUE DEL CONTENEDOR ---
ejecutable_blast = os.path.join(RUTA_BLAST, "blastp")
if os.path.exists(ejecutable_blast):
    try:
        os.chmod(ejecutable_blast, 0o755)
    except Exception as e:
        print(f"Aviso en arranque: No se pudieron forzar los permisos: {e}")

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Enzyme AI Multi-Material Scanner (ESM-2)",
    page_icon="🧬",
    layout="wide"
)

# --- 2. FORCE LIGHT MODE & CUSTOM STYLING ---
st.markdown("""
    <style>
    .stApp {
        background-color: white;
        color: black;
    }
    h1, h2, h3, p, span, label {
        color: #31333F !important;
    }
    .stButton > button {
        background-color: #ffffff !important;
        color: #31333F !important;
        border: 1px solid #d1d1d1 !important;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #eeeeee !important;
        border-color: #999999 !important;
        color: #000000 !important;
    }
    .stTable {
        background-color: #f8f9fa;
        border-radius: 10px;
    }
    .stTable td, .stTable th {
        color: black !important;
    }
    .footer {
        text-align: center;
        color: #888;
        font-size: 12px;
        margin-top: 50px;
    }
    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #31333F !important;
        border: 1px solid #d1d1d1 !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER WITH LOGOS ---
col_img1, col_img2, col_title = st.columns([1, 1.5, 6])
with col_img1:
    st.image("./src/img/bcam-logo.png", width='stretch')
with col_img2:
    st.image("./src/img/Logo-UPV-EHU.png", width='stretch')
with col_title:
    st.title("Enzyme-Material Interaction Scanner")
    st.write("ESM-2 Protein Language Model & Multi-Model Affinity Analysis for Enzyme Immobilization.")

# --- 3. SUPPORT FUNCTIONS & CARRIERS ---
CARRIER_NAMES = {
    "100000000000000000000": "Gx NaBH4", "010000000000000000000": "Gx PB+G",
    "001000000000000000000": "Gx PB+K", "000100000000000000000": "Gx PB+D",
    "000010000000000000000": "GABloq",   "000001000000000000000": "GARed",
    "000000100000000000000": "Epoxy",    "000000010000000000000": "Epoxy-Ami",
    "000000001000000000000": "Epoxy-SH", "000000000100000000000": "EpoxyCo",
    "000000000010000000000": "AgCoGA",   "000000000001000000000": "AgCoBDG",
    "000000000000100000000": "PAH",      "000000000000010000000": "DEAE",
    "000000000000001000000": "MANAE",    "000000000000000100000": "Carboxy",
    "000000000000000010000": "C8",       "000000000000000001000": "SH",
    "000000000000000000100": "SH-Co",    "000000000000000000010": "AgCo",
    "000000000000000000001": "Plain"
}

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def get_dynamic_color(prob):
    sensibilidad = 2.5
    if prob < 0.5:
        ratio = (prob / 0.5) ** sensibilidad
        r = int(255 * ratio)
        g = int(255 * (1 - ratio))
    else:
        ratio = ((1.0 - prob) / 0.5) ** sensibilidad
        r = int(255 * ratio)
        g = int(255 * (1 - ratio))
    return f"rgb({r}, {g}, 0)"

# --- CACHÉ INTELIGENTE: MODELOS + ESM-2 ---
@st.cache_resource
def load_all_intelligence():
    ruta_pkl = './src/BRAIN_ENZYME_ESM2.pkl'
    brain_data = joblib.load(ruta_pkl)

    model_name = brain_data['INFO_GENERAL'].get('model_name', 'facebook/esm2_t6_8M_UR50D')
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    esm_model = EsmModel.from_pretrained(model_name, output_attentions=True)
    esm_model.eval()
    for param in esm_model.parameters():
        param.requires_grad = False

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    esm_model.to(device_str)

    return brain_data, esm_model, tokenizer, device_str

def extraer_embedding_atencion_l2(secuencia, model, tokenizer, device_str):
    """Extrae el embedding de 320-D con Attention Pooling sin tokens especiales y normalizado L2."""
    inputs = tokenizer(secuencia, return_tensors="pt").to(device_str)
    with torch.no_grad():
        outputs = model(**inputs)

    embeddings = outputs.last_hidden_state.squeeze(0)
    embeddings_aa = embeddings[1:-1, :]

    atenciones_ultima_capa = outputs.attentions[-1].squeeze(0)
    atenciones_aa = atenciones_ultima_capa[:, 1:-1, 1:-1]

    atencion_promedio = atenciones_aa.mean(dim=0)
    pesos_tokens = atencion_promedio.sum(dim=0)
    pesos_normalizados = torch.softmax(pesos_tokens, dim=-1).unsqueeze(-1)

    embedding_final = (embeddings_aa * pesos_normalizados).sum(dim=0).cpu().numpy()
    embedding_l2 = normalize(embedding_final.reshape(1, -1), norm='l2').ravel().astype(np.float32)
    return embedding_l2

def crear_vector_interaccion(emb, mat_bits):
    mat = np.array([int(b) for b in mat_bits], dtype=np.float32)
    interaccion = np.outer(emb, mat).ravel()
    return np.concatenate([emb, mat, interaccion])

def generate_word_histogram(seq, window_size):
    hist = Counter()
    for i in range(len(seq) - window_size + 1):
        hist[''.join(seq[i:i+window_size])] += 1
    return hist

def histogram_to_vector(hist, word_to_idx, vocab_size):
    vec = np.zeros(vocab_size, dtype=np.float32)
    for word, count in hist.items():
        if word in word_to_idx:
            vec[word_to_idx[word]] = count
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

# --- BLAST METRICS ---
def calcular_blast_metrics(seq_clean):
    if not os.path.exists(f"{DB_NAME}.pin"):
        return None

    from Bio import SeqIO
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    from Bio.Blast import NCBIXML
    ejecutable_blast = os.path.join(RUTA_BLAST, "blastp")

    record = SeqRecord(Seq(seq_clean), id="query_enzima", description="Streamlit_Query")
    with open(TEMP_QUERY, "w") as output_handle:
        SeqIO.write(record, output_handle, "fasta")

    try:
        subprocess.run([
            ejecutable_blast, "-query", TEMP_QUERY, "-db", DB_NAME,
            "-evalue", "10", "-outfmt", "5", "-out", TEMP_RESULT
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError:
        if os.path.exists(TEMP_QUERY): os.remove(TEMP_QUERY)
        return None

    distancias = []
    if not os.path.exists(TEMP_RESULT):
        if os.path.exists(TEMP_QUERY): os.remove(TEMP_QUERY)
        return None

    with open(TEMP_RESULT) as result_handle:
        for record in NCBIXML.parse(result_handle):
            for alignment in record.alignments:
                if alignment.hsps:
                    best_hsp = alignment.hsps[0]
                    identidad = best_hsp.identities / best_hsp.align_length
                    distancias.append(1.0 - identidad)

    if os.path.exists(TEMP_QUERY): os.remove(TEMP_QUERY)
    if os.path.exists(TEMP_RESULT): os.remove(TEMP_RESULT)

    if distancias:
        return {
            "min": float(min(distancias)),
            "media": float(sum(distancias) / len(distancias)),
            "mediana": float(np.median(distancias)),
            "max": float(max(distancias)),
            "hits": len(distancias)
        }
    return None

# --- 4. DATA LOADING ---
try:
    brain, esm_model, tokenizer, device_str = load_all_intelligence()
    info = brain['INFO_GENERAL']
    materiales_lista = [str(m).strip() for m in info['materiales']]
except Exception as e:
    st.error(f"❌ Error loading AI Brain / ESM-2: {e}")
    st.stop()

# --- 5. INTERFACE ---
secuencia_raw = st.text_area("Amino Acid Sequence:", height=150, placeholder="Paste your sequence here...")

if st.button("RUN AFFINITY SCAN"):
    if not secuencia_raw or len(secuencia_raw.strip()) < 10:
        st.warning("⚠️ Please enter a valid sequence.")
    else:
        seq_clean = str(secuencia_raw).strip().upper().replace("\n", "").replace("\r", "").replace(" ", "")

        with st.spinner('Extracting ESM-2 Attention Embeddings & Running Multi-Model Inference...'):
            try:
                res_blast = calcular_blast_metrics(seq_clean)

                # Extraer vector 320-D normalizado L2 desde ESM-2
                emb_320 = extraer_embedding_atencion_l2(seq_clean, esm_model, tokenizer, device_str)
                emb_2d = emb_320.reshape(1, -1)

                n_mats = len(materiales_lista)
                probs_matrix = np.zeros((n_mats, 9))

                # Pesos calibrados según el rendimiento en 5-fold CV con ESM-2
                # [KNN, LogReg, RidgeInter, BOSS, RakelD, Chain, Pseudo, MLML, LRMF]
                pesos = np.array([0.10, 0.14, 0.14, 0.05, 0.07, 0.08, 0.16, 0.14, 0.12])

                # 1. KNN COSINE (ESM-2)
                m1_dict = brain['MODELO_1_KNN_ESM2']['modelos_dict']
                for i, mat in enumerate(materiales_lista):
                    if mat in m1_dict:
                        knn_m = m1_dict[mat]['modelo']
                        if hasattr(knn_m, "predict_proba") and len(knn_m.classes_) == 2:
                            probs_matrix[i, 0] = float(knn_m.predict_proba(emb_2d)[0, 1])
                        else:
                            probs_matrix[i, 0] = float(knn_m.predict(emb_2d)[0])

                # 2. LOGISTIC REGRESSION L2 (ESM-2)
                m2_dict = brain['MODELO_2_LOGREG_ESM2']['modelos_dict']
                for i, mat in enumerate(materiales_lista):
                    if mat in m2_dict:
                        entry = m2_dict[mat]
                        if entry['tipo'] == 'constante':
                            probs_matrix[i, 1] = entry['valor']
                        else:
                            probs_matrix[i, 1] = float(entry['modelo'].predict_proba(emb_2d)[0, 1])

                # 3. RIDGE CLASSIFIER + INTERACCIÓN KRONECKER (ESM-2)
                m3 = brain['MODELO_3_RIDGE_INTERACCION']
                X_r3 = np.array([crear_vector_interaccion(emb_320, mat) for mat in materiales_lista])
                scores_r3 = m3['modelo'].decision_function(m3['scaler'].transform(X_r3))
                probs_matrix[:, 2] = sigmoid(scores_r3)

                # 4. BOSS ENSEMBLE
                m4 = brain['MODELO_4_BOSS_ENSEMBLE']
                code_to_letter = m4['code_to_letter']
                for i, mat in enumerate(materiales_lista):
                    letter = code_to_letter.get(mat, 'Z')
                    seq_symbolic = list(seq_clean) + [letter]
                    votos = [
                        m_win['modelo'].predict(
                            histogram_to_vector(
                                generate_word_histogram(seq_symbolic, w),
                                m_win['word_to_idx'],
                                m_win['vocab_size']
                            ).reshape(1, -1)
                        )[0]
                        for w, m_win in m4['ventanas'].items()
                    ]
                    probs_matrix[i, 3] = np.mean(votos)

                # 5. RakelD (ESM-2)
                m5 = brain['MODELO_5_RAKELD']
                probs_matrix[:, 4] = m5['modelo'].predict(emb_2d).toarray()[0]

                # 6. Classifier Chain (ESM-2)
                m6 = brain['MODELO_6_CLASSIFIER_CHAIN']
                probs_matrix[:, 5] = m6['modelo'].predict(emb_2d).toarray()[0]

                # 7. Pseudo-Labeling Dual Weighted (ESM-2)
                m7 = brain['MODELO_7_PSEUDO_LABELING']
                x_ps = m7['scaler'].transform(m7['norm'].transform(emb_2d))
                k_eval = x_ps @ m7['X_train_ref'].T
                probs_matrix[:, 6] = np.clip((m7['intercepts'] + k_eval @ m7['dual_coefs'])[0], 0.0, 1.0)

                # 8. MLML METRIC (ESM-2)
                m8 = brain['MODELO_8_MLML_METRIC']
                x_ml = m8['scaler'].transform(emb_2d)
                logits_ml = (np.dot(x_ml, m8['Theta']) + m8['b'])[0]
                probs_matrix[:, 7] = sigmoid(logits_ml)

                # 9. LRMF-TNR LOWRANK (ESM-2)
                m9 = brain['MODELO_9_LRMF_LOWRANK']
                x_lr = m9['scaler'].transform(emb_2d)
                probs_matrix[:, 8] = sigmoid(np.dot(x_lr, m9['W_dot_H_T'])[0])

                # --- PROCESAMIENTO FINAL ---
                consenso_final = np.dot(probs_matrix, pesos) / np.sum(pesos)
                nombres_legibles = [CARRIER_NAMES.get(m, m) for m in materiales_lista]

                resultados_df = pd.DataFrame({
                    "Carrier (Material)": nombres_legibles,
                    "Affinity (Score)": consenso_final,
                    "Outcome": ["Compatible ✅" if p >= 0.5 else "Incompatible ❌" for p in consenso_final]
                })
                resultados_df = resultados_df.sort_values(by="Affinity (Score)", ascending=False)

                # --- MOSTRAR SECCIÓN BLAST ---
                st.subheader("🧬 Sequence Similarity Analysis (BLAST)")
                if res_blast is not None:
                    col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
                    with col_b1:
                        st.metric(label="Min Distance (Nearest Neighbor)", value=f"{res_blast['min']:.4f}", help="0.0000 means identical match in dataset")
                    with col_b2:
                        st.metric(label="Median Distance", value=f"{res_blast['mediana']:.4f}")
                    with col_b3:
                        st.metric(label="Mean Distance", value=f"{res_blast['media']:.4f}")
                    with col_b4:
                        st.metric(label="Max Distance", value=f"{res_blast['max']:.4f}")
                    with col_b5:
                        st.metric(label="Dataset Matches (Hits)", value=str(res_blast['hits']))
                else:
                    st.info("ℹ️ BLAST local database files not found or no significant alignments detected.")

                st.write("---")

                # --- MOSTRAR RANKING DE MATERIALES ---
                st.subheader("Material Adhesion Ranking")
                st.table(
                    resultados_df.style.format({"Affinity (Score)": "{:.2%}"})
                    .map(lambda val: f'background-color: {get_dynamic_color(val)}; color: black !important; font-weight: bold' if isinstance(val, float) else 'color: black !important')
                )

                # --- DESGLOSE EXPANDIBLE POR MODELO ---
                with st.expander("🔍 View Individual Model Predictions (ESM-2 Suite)"):
                    detalle_df = pd.DataFrame(
                        probs_matrix,
                        index=nombres_legibles,
                        columns=["KNN", "LogReg", "Ridge-Inter", "BOSS", "RakelD", "Chain", "Pseudo-Label", "MLML", "LRMF-TNR"]
                    )
                    st.dataframe(detalle_df.style.format("{:.2f}"), use_container_width=True)

            except Exception as e:
                st.error(f"Inference Error: {e}")

st.markdown('<div class="footer">Enzyme AI Predictor (ESM-2) © 2026</div>', unsafe_allow_html=True)