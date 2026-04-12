import streamlit as st
import pandas as pd
import numpy as np
import pickle
import ast
import os
import speech_recognition as sr
from groq import Groq
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Syne:wght@400;600;700;800&display=swap');

/* ── RESET & BASE ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html {
    font-size: 20px !important;  /* 🔥 increase this (try 20–22px) */
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: #050a14 !important;
    color: #e2e8f0 !important;
    font-size:18px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

[data-testid="stAppViewContainer"] { background: #050a14 !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: #0a1628 !important; border-right: 1px solid #1e3a5f; }

/* ── HIDE STREAMLIT DECORATIONS ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
[data-testid="collapsedControl"] { display: none; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #050a14; }
::-webkit-scrollbar-thumb { background: #1e6fff; border-radius: 3px; }

/* ── NAVBAR ── */
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 2rem;
    background: rgba(5, 10, 20, 0.95);
    backdrop-filter: blur(20px);
    border-bottom: 1px solid rgba(30, 111, 255, 0.2);
    position: sticky;
    top: 0;
    z-index: 999;
    margin-bottom: 0;
}
.navbar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #1e6fff, #00d4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.navbar-logo span { color: #00d4ff; }
.nav-links { display: flex; gap: 0.3rem; align-items: center; }
.nav-btn {
    background: none;
    border: none;
    color: #94a3b8;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.9rem;
    font-weight: 500;
    padding: 0.5rem 1rem;
    border-radius: 8px;
    cursor: pointer;
    transition: all 0.2s ease;
    text-decoration: none;
}
.nav-btn:hover, .nav-btn.active {
    color: #fff;
    background: rgba(30, 111, 255, 0.15);
}

/* ── HERO SECTION ── */
.hero {
    min-height: 88vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 4rem 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at 50% 50%, rgba(30, 111, 255, 0.08) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(0, 212, 255, 0.05) 0%, transparent 40%);
    pointer-events: none;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(30, 111, 255, 0.1);
    border: 1px solid rgba(30, 111, 255, 0.3);
    color: #60a5fa;
    padding: 0.4rem 1rem;
    border-radius: 100px;
    font-size: 0.8rem;
    font-weight: 500;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 2rem;
    animation: fadeInDown 0.6s ease;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.8rem, 6vw, 5.5rem);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -2px;
    margin-bottom: 1.5rem;
    animation: fadeInUp 0.7s ease 0.1s both;
}
.hero-title .gradient-text {
    background: linear-gradient(135deg, #1e6fff 0%, #00d4ff 50%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    display: block;
}
.hero-sub {
    font-size: 1.15rem;
    color: #64748b;
    max-width: 600px;
    line-height: 1.7;
    margin: 0 auto 2.5rem;
    animation: fadeInUp 0.7s ease 0.2s both;
}
.hero-buttons {
    display: flex;
    gap: 1rem;
    justify-content: center;
    flex-wrap: wrap;
    animation: fadeInUp 0.7s ease 0.3s both;
}
.btn-primary {
    background: linear-gradient(135deg, #1e6fff, #0050e6);
    color: white;
    border: none;
    padding: 0.85rem 2rem;
    border-radius: 12px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.3s ease;
    box-shadow: 0 4px 24px rgba(30, 111, 255, 0.4);
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.btn-primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(30, 111, 255, 0.5);
}
.btn-secondary {
    background: rgba(255,255,255,0.04);
    color: #e2e8f0;
    border: 1px solid rgba(255,255,255,0.1);
    padding: 0.85rem 2rem;
    border-radius: 12px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.3s ease;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.btn-secondary:hover {
    background: rgba(255,255,255,0.08);
    border-color: rgba(30, 111, 255, 0.4);
    transform: translateY(-2px);
}

/* ── STATS BAR ── */
.stats-bar {
    display: flex;
    gap: 2rem;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 4rem;
    animation: fadeInUp 0.7s ease 0.4s both;
}
.stat-item { text-align: center; }
.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #1e6fff;
}
.stat-label { font-size: 0.8rem; color: #475569; text-transform: uppercase; letter-spacing: 1px; }

/* ── SECTION HEADERS ── */
.section-header {
    text-align: center;
    margin-bottom: 3rem;
}
.section-tag {
    font-size: 0.75rem;
    font-weight: 600;
    color: #1e6fff;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.75rem;
    display: block;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(1.8rem, 3vw, 2.8rem);
    font-weight: 800;
    letter-spacing: -1px;
    color: #f1f5f9;
}

/* ── FEATURE CARDS ── */
.features-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 1.5rem;
    margin: 0 auto 4rem;
    max-width: 1100px;
}
.feature-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 20px;
    padding: 2rem;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.feature-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 2px;
    background: linear-gradient(90deg, #1e6fff, #00d4ff);
    opacity: 0;
    transition: opacity 0.3s;
}
.feature-card:hover { border-color: rgba(30, 111, 255, 0.3); transform: translateY(-4px); }
.feature-card:hover::before { opacity: 1; }
.feature-icon { font-size: 2rem; margin-bottom: 1rem; display: block; }
.feature-title { font-weight: 700; font-size: 1.1rem; color: #f1f5f9; margin-bottom: 0.5rem; }
.feature-desc { color: #64748b; font-size: 0.9rem; line-height: 1.6; }

/* ── PAGE CONTAINER ── */
.page-container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 3rem 1.5rem;
}

/* ── SYMPTOM PAGE ── */
.symptom-header {
    text-align: center;
    margin-bottom: 3rem;
}
.symptom-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    padding: 2.5rem;
    margin-bottom: 1.5rem;
}
.symptom-card-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.2rem;
    color: #f1f5f9;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.voice-area {
    background: rgba(30, 111, 255, 0.05);
    border: 2px dashed rgba(30, 111, 255, 0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.voice-area-text { color: #64748b; font-size: 0.9rem; margin-top: 0.5rem; }
.selected-symptoms {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 1rem;
    min-height: 40px;
}
.symptom-chip {
    background: rgba(30, 111, 255, 0.15);
    border: 1px solid rgba(30, 111, 255, 0.4);
    color: #93c5fd;
    padding: 0.3rem 0.75rem;
    border-radius: 100px;
    font-size: 0.85rem;
    font-weight: 500;
}

/* ── RESULT PAGE ── */
.result-hero {
    text-align: center;
    padding: 3rem 2rem;
    background: linear-gradient(135deg, rgba(30, 111, 255, 0.08), rgba(0, 212, 255, 0.04));
    border: 1px solid rgba(30, 111, 255, 0.2);
    border-radius: 24px;
    margin-bottom: 2rem;
}
.disease-name {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.2rem, 4vw, 3.5rem);
    font-weight: 800;
    background: linear-gradient(135deg, #1e6fff, #00d4ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    margin-bottom: 0.5rem;
}
.disclaimer {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.3);
    color: #fbbf24;
    padding: 0.4rem 1rem;
    border-radius: 8px;
    font-size: 0.8rem;
    margin-top: 0.75rem;
}
.rec-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 1.5rem;
    margin-top: 2rem;
}
.rec-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 1.75rem;
    transition: border-color 0.3s;
}
.rec-card:hover { border-color: rgba(30, 111, 255, 0.3); }
.rec-card-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.rec-card-icon { font-size: 1.4rem; }
.rec-card-title {
    font-weight: 700;
    font-size: 1rem;
    color: #f1f5f9;
}
.rec-item {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    margin-bottom: 0.6rem;
    color: #94a3b8;
    font-size: 0.9rem;
    line-height: 1.5;
}
.rec-item::before {
    content: '▸';
    color: #1e6fff;
    flex-shrink: 0;
    margin-top: 1px;
}
.description-box {
    background: rgba(30, 111, 255, 0.05);
    border-left: 3px solid #1e6fff;
    padding: 1.25rem 1.5rem;
    border-radius: 0 12px 12px 0;
    color: #94a3b8;
    line-height: 1.7;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

/* ── ABOUT PAGE ── */
.about-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 1.5rem;
    margin-bottom: 3rem;
}
.about-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 2rem;
}
.tech-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
.tech-pill {
    background: rgba(30, 111, 255, 0.1);
    border: 1px solid rgba(30, 111, 255, 0.3);
    color: #60a5fa;
    padding: 0.25rem 0.75rem;
    border-radius: 100px;
    font-size: 0.8rem;
    font-weight: 500;
}

/* ── DEVELOPER PAGE ── */
.dev-card {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    padding: 3rem;
    text-align: center;
    max-width: 800px;
    margin: 0 auto;
}
.dev-avatar {
    width: 100px; height: 100px;
    background: linear-gradient(135deg, #1e6fff, #00d4ff);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 2.5rem;
    margin: 0 auto 1.5rem;
}
.dev-name {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #f1f5f9;
    margin-bottom: 0.3rem;
}
.dev-role { color: #1e6fff; font-size: 1.1rem;font-weight: 600; margin-bottom: 1rem; }
.dev-info {
    color: #94a3b8 !important;
    font-size: 1.3rem !important;   /* 👈 FORCE BIG SIZE */
    line-height: 1.9 !important;
    margin-bottom: 2rem !important;
}
.skills-grid { display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center; }
.skill-badge {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    color: #94a3b8;
    padding: 0.4rem 1rem;
    border-radius: 8px;
    font-size: 0.95rem;
    font-weight: 500;
}

/* ── CONTACT PAGE ── */
.contact-form {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    padding: 3rem;
    max-width: 650px;
    margin: 0 auto;
}
.success-box {
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #34d399;
    padding: 1rem 1.5rem;
    border-radius: 12px;
    text-align: center;
    font-weight: 600;
}

/* ── STREAMLIT OVERRIDES ── */
.stMultiSelect > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
}
.stMultiSelect > div > div:focus-within {
    border-color: rgba(30, 111, 255, 0.5) !important;
    box-shadow: 0 0 0 2px rgba(30, 111, 255, 0.15) !important;
}
.stTextInput > div > div > input {
    background: #ffffff !important;
    color: #000000 !important;   /* 👈 BLACK TEXT */
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #000000 !important;   /* 👈 BLACK TEXT */
    font-family: 'Space Grotesk', sans-serif !important;
}
.stTextInput > div > div > input {
    background: #ffffff !important;
    color: #000000 !important;   /* 👈 BLACK TEXT */
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
.stTextArea > div > div > textarea:focus {
    border-color: rgba(30, 111, 255, 0.5) !important;
    box-shadow: 0 0 0 2px rgba(30, 111, 255, 0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #1e6fff, #0050e6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.7rem 2rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 16px rgba(30, 111, 255, 0.35) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(30, 111, 255, 0.5) !important;
}
label, .stLabel, [data-testid="stWidgetLabel"] {
    color: #94a3b8 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}
div[data-testid="stMarkdownContainer"] p { 
    color: #94a3b8;
    font-size: 1.1rem;   /* 👈 increase all text */
}

/* ── ANIMATIONS ── */
@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-15px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 1; }
    50% { transform: scale(1.05); opacity: 0.8; }
}
.pulse { animation: pulse 2s ease-in-out infinite; }

/* ── DIVIDER ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(30, 111, 255, 0.3), transparent);
    margin: 3rem 0;
}

/* Voice transcript box */
.transcript-box {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(30, 111, 255, 0.2);
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
    color: #93c5fd;
    font-size: 0.9rem;
    min-height: 60px;
}

/* Model accuracy badge */
.accuracy-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.3);
    color: #34d399;
    padding: 0.5rem 1.2rem;
    border-radius: 100px;
    font-weight: 600;
    font-size: 0.85rem;
}
/* GLOBAL TEXT FIX */
p, span, div {
    font-size: 1.15rem !important;
}

/* Streamlit markdown text */
[data-testid="stMarkdownContainer"] p {
    font-size: 1.15rem !important;
}

/* Labels */
label, .stLabel, [data-testid="stWidgetLabel"] {
    font-size: 1.05rem !important;
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
    font-size: 1.05rem !important;
}

/* Buttons */
.stButton button {
    font-size: 1.05rem !important;
}
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE ───────────────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "home"
if "result" not in st.session_state:
    st.session_state.result = None
if "voice_symptoms" not in st.session_state:
    st.session_state.voice_symptoms = []

# ─── LOAD MODELS & DATA ─────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    model    = pickle.load(open("model/disease_model.pkl", "rb"))
    le       = pickle.load(open("model/label_encoder.pkl", "rb"))
    scaler   = pickle.load(open("model/scaler.pkl", "rb"))
    return model, le, scaler

@st.cache_data
def load_datasets():
    df          = pd.read_csv("datasets/Training.csv")
    description = pd.read_csv("datasets/description.csv")
    medications = pd.read_csv("datasets/medications.csv")
    precautions = pd.read_csv("datasets/precautions_df.csv")
    diets       = pd.read_csv("datasets/diets.csv")
    workout     = pd.read_csv("datasets/workout_df.csv")
    if "Unnamed: 0" in precautions.columns:
        precautions = precautions.drop(columns=["Unnamed: 0"])
    return df, description, medications, precautions, diets, workout

try:
    model, le, scaler = load_models()
    df, description, medications, precautions, diets, workout = load_datasets()
    symptom_list  = [c for c in df.columns if c != "prognosis"]
    symptom_index = {s: i for i, s in enumerate(symptom_list)}
    MODEL_LOADED  = True
except Exception as e:
    MODEL_LOADED  = False
    MODEL_ERROR   = str(e)

# ─── HELPER FUNCTIONS ───────────────────────────────────────────────────────────
def chat_with_ai(user_input, disease=None):
    try:
        system_prompt  = f"""
       
        You are an AI Doctor Assistant.

        You must follow TWO RULES STRICTLY:

        RULE 1: FORMAT RULE
        Always use this structure:

        🤖 AI Doctor

        🩺 Condition:
        📖 Definition:
        🤧 Symptoms (ONLY if asked)
        🦠 Causes (ONLY if asked)
        ⚠️ Precautions (ONLY if asked)
        💊 Treatment (ONLY if asked)
        🚨 Important Note:

        RULE 2: SCOPE RULE
        - Answer ONLY what the user asks
        - Do NOT add extra sections
        - Do NOT include symptoms/causes/treatment unless asked
        - Keep response short and focused

        IMPORTANT:
        - Never expand beyond user question
        - Never assume missing parts of question
        - Keep language simple
        If information is not requested, DO NOT mention it even if it is relevant.
        """

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ]
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ Error: {str(e)}"

def symptoms_to_vector(user_symptoms):
    vec = [0] * len(symptom_list)
    for s in user_symptoms:
        key = s.strip().lower().replace(" ", "_")
        if key in symptom_index:
            vec[symptom_index[key]] = 1
    return vec

def predict_disease(user_symptoms):
    vec = symptoms_to_vector(user_symptoms)
    input_df = pd.DataFrame([vec], columns=symptom_list)
    scaled = scaler.transform(input_df)

    # Get probabilities for all diseases
    probs = model.predict_proba(scaled)[0]
    probs = probs + 1e-6
    probs = probs / probs.sum()
    # Get top 3 predictions
    top3_idx = np.argsort(probs)[-3:][::-1]

    top3_diseases = le.inverse_transform(top3_idx)
    top3_probs = probs[top3_idx]

    # Best prediction
    disease = top3_diseases[0]
    confidence = min(top3_probs[0] * 100, 99.5)

    return disease, confidence, list(zip(top3_diseases, top3_probs))

def get_recommendations(disease):
    desc_vals = description[description["Disease"] == disease]["Description"].values
    desc      = desc_vals[0] if len(desc_vals) > 0 else "No description available."

    meds_vals = medications[medications["Disease"] == disease]["Medication"].values
    try:    meds = ast.literal_eval(meds_vals[0]) if len(meds_vals) > 0 else []
    except: meds = []

    prec_rows = precautions[precautions["Disease"] == disease].iloc[:, 1:].values
    prec      = list(prec_rows[0]) if len(prec_rows) > 0 else []

    diet_vals = diets[diets["Disease"] == disease]["Diet"].values
    try:    diet = ast.literal_eval(diet_vals[0]) if len(diet_vals) > 0 else []
    except: diet = []

    work_vals = workout[workout["disease"] == disease]["workout"].values
    work      = list(work_vals) if len(work_vals) > 0 else []

    return desc, meds, prec, diet, work

def extract_symptoms_from_text(text):
    """Match spoken words against known symptom list."""
    text_lower = text.lower()
    found = []
    for symptom in symptom_list:
        readable = symptom.replace("_", " ")
        if readable in text_lower:
            found.append(symptom)
    return found

# ─── NAVBAR ─────────────────────────────────────────────────────────────────────
def render_navbar():
    pages = [("🏠 Home", "home"), ("🔍 Diagnosis", "symptom"),
             ("ℹ️ About", "about"), ("👩‍💻 Developer", "developer"), ("📩 Contact", "contact")]

    cols = st.columns([3] + [1] * len(pages))
    with cols[0]:
        st.markdown('<div class="navbar-logo">🩺 AI<span>Health</span></div>', unsafe_allow_html=True)
    for i, (label, key) in enumerate(pages):
        with cols[i + 1]:
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                st.session_state.page = key
                st.rerun()

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">🤖 AI-Driven Health Insights</div>
        <h1 class="hero-title">
            Know What Your
            <span class="gradient-text">Symptoms Mean</span>
        </h1>
        <p class="hero-sub">
            Enter your symptoms and let our AI analyze them to predict possible conditions — along with personalized medications, diet plans, precautions, and lifestyle guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("🔍 Start Diagnosis", use_container_width=True):
            st.session_state.page = "symptom"
            st.rerun()
    with col2:
        if st.button("🎤 Voice Diagnosis", use_container_width=True):
            st.session_state.page = "symptom"
            st.rerun()
    with col3:
        if st.button("ℹ️ Learn More", use_container_width=True):
            st.session_state.page = "about"
            st.rerun()

    st.markdown("""
    <div class="stats-bar">
        <div class="stat-item"><div class="stat-num">41</div><div class="stat-label">Diseases Covered</div></div>
        <div class="stat-item"><div class="stat-num">132</div><div class="stat-label">Symptoms Analyzed</div></div>
        <div class="stat-item"><div class="stat-num">High</div><div class="stat-label">Prediction Accuracy</div></div>
        <div class="stat-item"><div class="stat-num">6</div><div class="stat-label">Models Evaluated</div></div>
    </div>
    <div class="divider"></div>
    <div class="section-header">
        <span class="section-tag">Features</span>
        <h2 class="section-title">Everything You Need</h2>
    </div>
    <div class="features-grid">
        <div class="feature-card">
            <span class="feature-icon">🧠</span>
            <div class="feature-title">AI Prediction</div>
            <div class="feature-desc">Predicts possible diseases using a trained machine learning model based on your symptoms.</div>
        </div>
        <div class="feature-card">
            <span class="feature-icon">🎤</span>
            <div class="feature-title">Voice Input</div>
            <div class="feature-desc">Describe your symptoms naturally using voice — the system detects and selects them automatically.</div>
        </div>
        <div class="feature-card">
            <span class="feature-icon">💊</span>
            <div class="feature-title">Medications</div>
            <div class="feature-desc">Get a list of commonly used medications based on the predicted diagnosis.</div>
        </div>
        <div class="feature-card">
            <span class="feature-icon">🥗</span>
            <div class="feature-title">Diet & Workout</div>
            <div class="feature-desc">Personalised diet and exercise recommendations to support your recovery.</div>
        </div>
        <div class="feature-card">
            <span class="feature-icon">🛡️</span>
            <div class="feature-title">Precautions</div>
            <div class="feature-desc">Do's and don'ts tailored to the predicted disease to keep you safe.</div>
        </div>
        <div class="feature-card">
            <span class="feature-icon">⚡</span>
            <div class="feature-title">Instant Results</div>
            <div class="feature-desc">Get predictions within seconds — fast, simple, and user-friendly.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SYMPTOM INPUT
# ═══════════════════════════════════════════════════════════════════════════════
def page_symptom():
    st.markdown("""
    <div class="symptom-header">
        <span class="section-tag">Step 1 of 2</span>
        <h2 class="section-title">Select Your Symptoms</h2>
        <p style="color:#64748b;margin-top:0.5rem">Choose from the dropdown or use voice input below</p>
    </div>
    """, unsafe_allow_html=True)

    if not MODEL_LOADED:
        st.error(f"⚠️ Could not load model files. Make sure `model/` folder exists.\n\n`{MODEL_ERROR}`")
        return

    # Readable symptom names for display
    readable_symptoms = [s.replace("_", " ").title() for s in symptom_list]
    symptom_map = {r: s for r, s in zip(readable_symptoms, symptom_list)}

    # ── Method 1: Dropdown ──────────────────────────────────────────────────
    st.markdown('<div class="symptom-card"><div class="symptom-card-title">📋 Method 1 — Select from List</div>', unsafe_allow_html=True)
    selected_readable = st.multiselect(
        "Search and select symptoms:",
        options=readable_symptoms,
        placeholder="Type to search symptoms (e.g. Fever, Headache, Cough)…",
        label_visibility="collapsed"
    )
    selected_from_dropdown = [symptom_map[r] for r in selected_readable]
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Method 2: Voice Input ───────────────────────────────────────────────
    st.markdown('<div class="symptom-card"><div class="symptom-card-title">🎤 Method 2 — Voice Input</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="voice-area">
        <div style="font-size:3rem;" class="pulse">🎙️</div>
        <div style="color:#60a5fa;font-weight:600;margin-top:0.5rem;">Click the button below to record</div>
        <div class="voice-area-text">Say something like: "I have fever, headache and joint pain"</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 🎤 REAL VOICE INPUT BUTTON
    if st.button("🎤 Record Voice"):
        recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("🎙️ Listening... Speak now")
            audio = recognizer.listen(source, timeout=5)

            text = recognizer.recognize_google(audio)
            st.success(f"You said: {text}")

            voice_detected = extract_symptoms_from_text(text)

            # store in session (important)
            st.session_state.voice_symptoms = voice_detected

    except Exception as e:
        st.error(f"Error: {e}")

    voice_text = st.text_area(
        "Or type your symptoms in plain English:",
        placeholder='e.g. "I have fever, headache and body pain"',
        height=80,
        key="voice_text_input"
    )

    voice_detected = st.session_state.get("voice_symptoms", [])
    if voice_text.strip():
        voice_detected = extract_symptoms_from_text(voice_text)
        if voice_detected:
            chips = "".join([f'<span class="symptom-chip">✓ {s.replace("_"," ").title()}</span>' for s in voice_detected])
            st.markdown(f'<div style="margin-top:0.75rem;"><p style="color:#64748b;font-size:0.8rem;margin-bottom:0.5rem;">AUTO-DETECTED SYMPTOMS:</p><div class="selected-symptoms">{chips}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:#f87171;font-size:0.85rem;margin-top:0.5rem;">⚠️ No matching symptoms found. Try different words or use the dropdown above.</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Combine both methods ────────────────────────────────────────────────
    all_symptoms = list(set(selected_from_dropdown + voice_detected))

    if all_symptoms:
        chips = "".join([f'<span class="symptom-chip">✓ {s.replace("_"," ").title()}</span>' for s in all_symptoms])
        st.markdown(f"""
        <div class="symptom-card">
            <div class="symptom-card-title">✅ Symptoms to Analyse ({len(all_symptoms)})</div>
            <div class="selected-symptoms">{chips}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("← Back to Home", use_container_width=True):
            st.session_state.page = "home"
            st.rerun()
    with col2:
        predict_clicked = st.button("🔍 Predict Disease →", use_container_width=True)

    if predict_clicked:
        if not all_symptoms:
            st.error("⚠️ Please select at least one symptom before predicting.")
        else:
            with st.spinner("🧠 **AI is analysing your symptoms...**"):
                disease, confidence, top3 = predict_disease(all_symptoms)
                desc, meds, prec, diet, work = get_recommendations(disease)
                st.session_state.result = {
                    "disease": disease,
                    "confidence": confidence,
                    "top3": top3,
                    "description": desc,
                    "medications": meds,
                    "precautions": prec,
                    "diet": diet,
                    "workout": work,
                    "symptoms_used": all_symptoms
                }
            st.session_state.page = "result"
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — RESULT
# ═══════════════════════════════════════════════════════════════════════════════
def page_result():
    r = st.session_state.result
    if r is None:
        st.warning("No prediction yet. Please go to the Diagnosis page first.")
        if st.button("Go to Diagnosis"):
            st.session_state.page = "symptom"
            st.rerun()
        return

    disease     = r["disease"]
    description = r["description"]
    confidence  = r["confidence"]
    top3        = r["top3"]
    meds        = r["medications"]
    prec        = r["precautions"]
    diet        = r["diet"]
    work        = r["workout"]
    symptoms    = r["symptoms_used"]

    # ── Disease banner ──────────────────────────────────────────────────────
    sym_text = ", ".join([s.replace("_"," ").title() for s in symptoms])
    st.markdown(f"""
    <div class="result-hero">
        <p style="color:#64748b;font-size:0.85rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.5rem;">Predicted Disease</p>
        <div class="disease-name">{disease}</div>
        <div class="accuracy-badge">Confidence: {confidence:.2f}%</div>
        <p style="color:#64748b;font-size:0.9rem;margin-top:0.5rem;">Based on: {sym_text}</p>
        <div class="disclaimer">⚠️ Not a medical diagnosis. Always consult a qualified doctor.</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Description ─────────────────────────────────────────────────────────
    st.markdown(f'<div class="description-box"><strong style="color:#f1f5f9;">About {disease}:</strong><br><br>{description}</div>', unsafe_allow_html=True)
    top3_html = ""
    for d, p in top3:
      if p > 0.01:
        top3_html += f'<div class="rec-item">{d} — {min(p*100, 99.5):.2f}%</div>'
    st.markdown(f"""
      <div class="rec-card" style="margin-bottom:1.5rem;">
            <div class="rec-card-header">
                <span class="rec-card-icon">📊</span>
                <span class="rec-card-title">Top 3 Predictions</span>  
            </div>
            {top3_html}
        </div>
    """, unsafe_allow_html=True) 

    # ── Recommendation cards ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        # Medications
        meds_html = "".join([f'<div class="rec-item">{m}</div>' for m in meds]) if meds else '<div class="rec-item">No data available</div>'
        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-card-header">
                <span class="rec-card-icon">💊</span>
                <span class="rec-card-title">Medications</span>
            </div>
            {meds_html}
        </div>
        """, unsafe_allow_html=True)

        # Diet
        diet_html = "".join([f'<div class="rec-item">{d}</div>' for d in diet]) if diet else '<div class="rec-item">No data available</div>'
        st.markdown(f"""
        <div class="rec-card" style="margin-top:1.5rem;">
            <div class="rec-card-header">
                <span class="rec-card-icon">🥗</span>
                <span class="rec-card-title">Diet Recommendations</span>
            </div>
            {diet_html}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Precautions
        prec_items = [p for p in prec if p and str(p).strip().lower() not in ["nan", "none", ""]]
        prec_html = "".join([f'<div class="rec-item">{p}</div>' for p in prec_items]) if prec_items else '<div class="rec-item">No data available</div>'
        st.markdown(f"""
        <div class="rec-card">
            <div class="rec-card-header">
                <span class="rec-card-icon">🛡️</span>
                <span class="rec-card-title">Precautions</span>
            </div>
            {prec_html}
        </div>
        """, unsafe_allow_html=True)

        # Workout
        work_html = "".join([f'<div class="rec-item">{w}</div>' for w in work]) if work else '<div class="rec-item">No data available</div>'
        st.markdown(f"""
        <div class="rec-card" style="margin-top:1.5rem;">
            <div class="rec-card-header">
                <span class="rec-card-icon">🏋️</span>
                <span class="rec-card-title">Workout & Activity</span>
            </div>
            {work_html}
        </div>
        """, unsafe_allow_html=True)
        
            # ── AI CHATBOT ─────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## 🤖 Ask AI Doctor")

    user_question = st.text_input("Ask anything about your condition:")

    if st.button("💬 Ask"):
        if user_question.strip():
           with st.spinner("🤖 Thinking..."):
             ai_reply = chat_with_ai(user_question, disease)

           st.markdown(f"""
           <div class="rec-card">
             <div class="rec-card-header">
                <span class="rec-card-icon">🤖</span>
                <span class="rec-card-title">AI Doctor</span>
             </div>
            <div style="color:#94a3b8;font-size:0.95rem;">
                {ai_reply}
            </div>
           </div>
           """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Try Again", use_container_width=True):
            st.session_state.result = None
            st.session_state.page   = "symptom"
            st.rerun()
    with col2:
        if st.button("🏠 Back to Home", use_container_width=True):
            st.session_state.result = None
            st.session_state.page   = "home"
            st.rerun()
    
    

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ═══════════════════════════════════════════════════════════════════════════════
def page_about():
    st.markdown("""
    <div class="section-header">
        <span class="section-tag">About the Project</span>
        <h2 class="section-title">AI Health Assistant</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="about-grid">
        <div class="about-card">
            <span style="font-size:2rem;">🎯</span>
            <h3 style="font-family:'Syne',sans-serif;color:#f1f5f9;margin:0.75rem 0 0.5rem;">Problem Statement</h3>
            <p style="color:#64748b;line-height:1.7;font-size:0.9rem;">
                Many people struggle to understand what their symptoms indicate and often lack quick access to reliable health guidance.
                This system aims to bridge that gap using AI by providing fast, accessible, and informative health insights.
            </p>
        </div>
        <div class="about-card">
            <span style="font-size:2rem;">🧠</span>
            <h3 style="font-family:'Syne',sans-serif;color:#f1f5f9;margin:0.75rem 0 0.5rem;">How the AI Works</h3>
            <p style="color:#64748b;line-height:1.7;font-size:0.9rem;">
                Symptoms are converted into a structured input format and processed using a trained machine learning model.
                The system analyzes patterns in the data to predict possible diseases, and then provides relevant recommendations such as medications, precautions, diet, and workout guidance.
            </p>
        </div>
        <div class="about-card">
            <span style="font-size:2rem;">📊</span>
            <h3 style="font-family:'Syne',sans-serif;color:#f1f5f9;margin:0.75rem 0 0.5rem;">Dataset</h3>
            <p style="color:#64748b;line-height:1.7;font-size:0.9rem;">
                The model is trained on a structured dataset containing 41 diseases and 132 symptoms.
                Additional datasets provide information on descriptions, medications, precautions, diet, and workout plans.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="about-card" style="margin-bottom:1.5rem;">
        <h3 style="font-family:'Syne',sans-serif;color:#f1f5f9;margin-bottom:1rem;">⚙️ Model Comparison</h3>
        <p style="color:#64748b;font-size:0.9rem;margin-bottom:1rem;">
            Six machine learning algorithms were evaluated using 3-fold cross-validation on training data:
        </p>
    </div>
    """, unsafe_allow_html=True)

    model_data = {
        "Model": ["Random Forest ⭐", "Decision Tree", "Gradient Boosting", "KNN", "SVM", "AdaBoost"],
        "Performance": ["Best", "Good", "Good", "Good", "Good", "Moderate"],
        "Selected": ["✅ Yes", "—", "—", "—", "—", "—"]
    }
    model_df = pd.DataFrame(model_data)
    st.dataframe(model_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="about-card" style="margin-top:1.5rem;">
        <h3 style="font-family:'Syne',sans-serif;color:#f1f5f9;margin-bottom:1rem;">🛠️ Tech Stack</h3>
        <div class="tech-pills">
            <span class="tech-pill">Python 3.x</span>
            <span class="tech-pill">Scikit-learn</span>
            <span class="tech-pill">Pandas</span>
            <span class="tech-pill">NumPy</span>
            <span class="tech-pill">Matplotlib</span>
            <span class="tech-pill">Seaborn</span>
            <span class="tech-pill">Streamlit</span>
            <span class="tech-pill">Pickle</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — DEVELOPER
# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — DEVELOPER
# ═══════════════════════════════════════════════════════════════════════════════
def page_developer():
    st.markdown("""
    <div class="section-header">
        <span class="section-tag">Meet the Creator</span>
        <h2 class="section-title">Developer Profile</h2>
    </div>
    <div class="dev-card">
        <div class="dev-avatar">👩‍💻</div>
        <div class="dev-name">Vineetha</div>
        <div class="dev-role">AI / ML Developer · BTech Student</div>
        <p class="dev-info">
            I am passionate about building intelligent systems that solve real-world problems.
            This project was built end-to-end from data preprocessing and model training
            to UI design and deployment.
        </p>
        <div style="margin-bottom:1.5rem;">
            <p style="color:#475569;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.75rem;">Project</p>
            <div style="background:rgba(30,111,255,0.08);border:1px solid rgba(30,111,255,0.2);border-radius:12px;padding:1rem;">
                <div style="color:#60a5fa;font-weight:600;font-size:2rem;">🩺 AI Health Assistant</div>
                <div style="color:#64748b;font-size:0.85rem;margin-top:0.3rem;">Disease Prediction & Recommendation System</div>
            </div>
        </div>
        <p style="color:#475569;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:0.75rem;">Technical Skills</p>
        <div class="skills-grid">
            <span class="skill-badge">🐍 Python</span>
            <span class="skill-badge">🤖 Machine Learning</span>
            <span class="skill-badge">📊 Data Analysis</span>
            <span class="skill-badge">🌐 Streamlit</span>
            <span class="skill-badge">🧪 Scikit-learn</span>
            <span class="skill-badge">📈 Matplotlib</span>
            <span class="skill-badge">🗂️ Pandas</span>
            <span class="skill-badge">💡 Feature Engineering</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — CONTACT
# ═══════════════════════════════════════════════════════════════════════════════
def send_email(name, user_email, subject, message):

    my_email = "vineethajakkilinki@gmail.com"
    app_password = os.getenv("EMAIL_PASSWORD")  

    msg = MIMEMultipart()
    msg["From"] = my_email
    msg["To"] = my_email
    msg["Subject"] = f"Contact Form: {subject}"

    # so you can directly reply to user
    msg["Reply-To"] = user_email

    body = f"""
New Contact Form Submission:

Name: {name}
Email: {user_email}

Message:
{message}
"""

    msg.attach(MIMEText(body, "plain"))

    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(my_email, app_password)
    server.send_message(msg)
    server.quit()
def page_contact():
    st.markdown("""
    <div class="section-header">
        <span class="section-tag">Get in Touch</span>
        <h2 class="section-title">Contact Us</h2>
        <p style="color:#64748b;margin-top:0.5rem;">Send feedback, report issues, or just say hello!</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="contact-form">', unsafe_allow_html=True)

        name    = st.text_input("Your Name", placeholder="e.g. Vineetha")
        email   = st.text_input("Email Address", placeholder="e.g. vini@email.com")
        subject = st.text_input("Subject", placeholder="e.g. Feedback on prediction accuracy")
        message = st.text_area("Message", placeholder="Write your message here…", height=140)

        st.markdown("<br>", unsafe_allow_html=True)
        send = st.button("📨 Send Message", use_container_width=True)

        if send:
            if not name.strip():
                st.error("Please enter your name.")
            elif not email.strip() or "@" not in email:
                st.error("Please enter a valid email address.")
            elif not message.strip():
                st.error("Please write a message before sending.")
            else:
             try:
               send_email(name, email, subject, message)

               st.markdown("""
               <div class="success-box">
                 ✅ Message sent successfully! We'll get back to you soon.
               </div>
               """, unsafe_allow_html=True)

             except Exception as e:
               st.error("❌ Failed to send message. Please try again.")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="divider"></div>
    <div style="text-align:center;color:#334155;font-size:0.85rem;padding-bottom:2rem;">
        <strong style="color:#475569;">⚠️ Medical Disclaimer:</strong>
        This tool is for educational purposes only. It does <strong>not</strong> replace professional medical advice.
        Always consult a qualified healthcare provider for diagnosis and treatment.
    </div>
    """, unsafe_allow_html=True)

# ─── ROUTER ─────────────────────────────────────────────────────────────────────
render_navbar()

page = st.session_state.page
if page == "home":
    page_home()
elif page == "symptom":
    page_symptom()
elif page == "result":
    page_result()
elif page == "about":
    page_about()
elif page == "developer":
    page_developer()
elif page == "contact":
    page_contact()