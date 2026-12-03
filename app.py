import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="PawSense AI | Dog Breed Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dog_breed_model.h5"
LABELS_PATH = BASE_DIR / "labels.csv"
IMAGE_SIZE = (224, 224)


# ---------------------------------------------------------
# UI styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 85% 5%, rgba(20,184,166,.12), transparent 27%),
          #0b1220;
        color: #eef2ff;
    }
    header { visibility: hidden; }
    .block-container { max-width: 1400px; padding: 2rem 3.2rem 3rem; }

    .hero {
        padding: 34px 36px;
        border-radius: 22px;
        background: linear-gradient(115deg, #172554 0%, #123047 55%, #115e59 100%);
        border: 1px solid rgba(148, 197, 220, .22);
        margin-bottom: 26px;
    }
    .eyebrow {
        color: #99f6e4; font-size: 12px; font-weight: 800;
        letter-spacing: 1.7px; text-transform: uppercase;
    }
    .hero h1 {
        color: #fff; font-size: clamp(30px, 4vw, 42px);
        line-height: 1.12; margin: 10px 0 9px; font-weight: 800;
    }
    .hero p { color: #dbeafe; margin: 0; font-size: 15px; max-width: 720px; }
    .metric {
        background: #121e30; border: 1px solid #26384f;
        border-radius: 16px; padding: 18px 20px; min-height: 100px;
    }
    .metric-label { color: #94a3b8; font-size: 12px; font-weight: 700; letter-spacing: .7px; }
    .metric-value { color: #f8fafc; font-size: 22px; font-weight: 800; margin-top: 8px; }
    .section-heading { color: #f8fafc; font-size: 21px; font-weight: 800; margin: 26px 0 12px; }
    .muted { color: #9fb0c5; font-size: 13px; }
    .result {
        background: linear-gradient(135deg, #102b35, #13243a);
        border: 1px solid #167c78; border-radius: 17px;
        padding: 22px; margin-top: 12px;
    }
    .result-label { color: #5eead4; font-size: 12px; font-weight: 800; letter-spacing: 1px; }
    .result-name { color: white; font-size: 27px; font-weight: 800; margin-top: 5px; }
    div[data-testid="stFileUploader"] {
        background: #121e30; border: 1px dashed #2dd4bf;
        border-radius: 16px; padding: 16px;
    }
    div[data-testid="stImage"] img { border-radius: 15px; border: 1px solid #334155; }
    .stButton > button {
        width: 100%; border: 0; border-radius: 10px;
        color: white; font-weight: 700; padding: 10px 16px;
        background: linear-gradient(90deg, #0891b2, #0f9f8e);
    }
    .stButton > button:hover { color: white; border: 0; filter: brightness(1.1); }
    .footer { color: #64748b; text-align: center; font-size: 12px; padding-top: 28px; }
    @media(max-width: 760px) {
        .block-container { padding: 1rem; }
        .hero { padding: 25px 22px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
