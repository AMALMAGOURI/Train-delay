"""Application Streamlit de prédiction du risque de retard."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "modele_final.joblib"


@st.cache_resource
def load_model_artifact() -> dict[str, Any]:
    """Load the Part 1 model and its prediction threshold."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}. "
            "Exécute d'abord toutes les cellules de sauvegarde de la Partie 1."
        )

    artifact = joblib.load(MODEL_PATH)
    required_keys = {"pipeline", "threshold", "target", "positive_label", "features"}
    missing_keys = required_keys.difference(artifact)
    if missing_keys:
        raise ValueError(
            "Le fichier du modèle ne contient pas les informations requises : "
            + ", ".join(sorted(missing_keys))
        )
    if artifact["target"] != "class":
        raise ValueError(
            f"Cible inattendue dans le modèle : {artifact['target']!r}."
        )
    return artifact


def get_fitted_categories(
    artifact: dict[str, Any], feature_name: str
) -> list[str]:
    """Return categories learned by the fitted one-hot encoder."""
    preprocessor = artifact["pipeline"].named_steps["pretraitement"]
    categorical_pipeline = preprocessor.named_transformers_["categoriel"]
    encoder = categorical_pipeline.named_steps["encodage"]
    categorical_features = list(
        preprocessor.transformers_[1][2]
    )
    feature_index = categorical_features.index(feature_name)
    return [str(value) for value in encoder.categories_[feature_index]]


st.set_page_config(
    page_title="Risque de retard des trains",
    page_icon="🚆",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
        color: #172b4d;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    .main .block-container {
        max-width: 1080px;
        padding: 2.5rem 2rem 1.5rem;
    }
    .hero {
        margin-bottom: 1.5rem;
        padding: 2.25rem 2.5rem;
        border: 1px solid #dce6f2;
        border-radius: 22px;
        background: linear-gradient(120deg, #ffffff 0%, #edf5ff 100%);
        box-shadow: 0 12px 32px rgba(28, 55, 90, 0.06);
    }
    .hero-label {
        margin: 0 0 0.65rem;
        color: #2864a5;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: #132b4d;
        font-size: clamp(2rem, 4vw, 2.8rem);
        line-height: 1.15;
    }
    .hero-copy {
        max-width: 720px;
        margin: 0.9rem 0 0;
        color: #52657e;
        font-size: 1.05rem;
        line-height: 1.65;
    }
    [data-testid="stAlert"] {
        border-radius: 12px;
    }
    [data-testid="stForm"] {
        padding: 1.5rem 1.75rem 1.25rem;
        border: 1px solid #e0e7f0;
        border-radius: 18px;
        background: #ffffff;
        box-shadow: 0 8px 24px rgba(28, 55, 90, 0.045);
    }
    [data-testid="stForm"] h3 {
        color: #18365d;
    }
    [data-testid="stWidgetLabel"] p {
        color: #344b67;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"] {
        min-height: 3rem;
        border: 0;
        border-radius: 10px;
        background: #1769aa;
        font-weight: 700;
        transition: background 150ms ease, transform 150ms ease;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #10568f;
        transform: translateY(-1px);
    }
    [data-testid="stMetric"] {
        padding: 1rem 1.15rem;
        border: 1px solid #e0e7f0;
        border-radius: 14px;
        background: #ffffff;
    }
    .page-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #dce4ee;
        color: #718096;
        font-size: 0.85rem;
        text-align: center;
    }
    @media (max-width: 640px) {
        .main .block-container {
            padding: 1.25rem 1rem 1rem;
        }
        .hero {
            padding: 1.5rem 1.25rem;
            border-radius: 16px;
        }
        [data-testid="stForm"] {
            padding: 1.1rem 1rem 0.9rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

artifact = load_model_artifact()
pipeline = artifact["pipeline"]
threshold = float(artifact["threshold"])
positive_label = artifact["positive_label"]
features = list(artifact["features"])

st.markdown(
    """
    <header class="hero">
        <p class="hero-label">Assistant de voyage · estimation basée sur les données</p>
        <h1>Anticipez le risque de retard</h1>
        <p class="hero-copy">
            Renseignez les conditions du trajet au départ pour estimer si le
            retard final pourrait atteindre 5 minutes ou plus.
        </p>
    </header>
    """,
    unsafe_allow_html=True,
)
st.info(
    "Une estimation fondée sur les données historiques. "
    "Elle ne prédit pas le nombre exact de minutes de retard et ne remplace "
    "pas les informations officielles du transporteur."
)

train_classes = get_fitted_categories(artifact, "train_class")
origins = get_fitted_categories(artifact, "first_station_name")
destinations = get_fitted_categories(artifact, "final_station_name")
weather_options = get_fitted_categories(artifact, "weather")

with st.form("prediction_form"):
    st.subheader("Informations sur le trajet")

    left, right = st.columns(2)
    with left:
        train_class = st.selectbox("Type de train", train_classes)
        origin = st.selectbox("Gare de départ", origins)
        departure_date = st.date_input("Date de départ", value=date.today())
        initial_delay = st.number_input(
            "Retard initial au départ (minutes)",
            min_value=-120,
            max_value=600,
            value=0,
            step=1,
            help="Utilisez une valeur négative si le train est en avance.",
        )
        temperature_min = st.number_input(
            "Température minimale (°C)",
            min_value=-40.0,
            max_value=55.0,
            value=10.0,
            step=0.5,
        )
        weather = st.selectbox("Météo", weather_options)

    with right:
        destination = st.selectbox("Gare d’arrivée", destinations)
        departure_time = st.time_input("Heure prévue de départ", value=time(8, 0))
        holiday_choice = st.selectbox("Jour férié", ["Non", "Oui"])
        next_day_choice = st.selectbox(
            "Le trajet se poursuit après minuit ?", ["Non", "Oui"]
        )
        temperature_max = st.number_input(
            "Température maximale (°C)",
            min_value=-40.0,
            max_value=55.0,
            value=18.0,
            step=0.5,
        )
        wind_speed = st.number_input(
            "Vitesse du vent (km/h)",
            min_value=0.0,
            max_value=250.0,
            value=10.0,
            step=1.0,
        )

    submitted = st.form_submit_button(
        "Évaluer le risque", type="primary", use_container_width=True
    )

if submitted:
    if temperature_min > temperature_max:
        st.error(
            "La température minimale ne peut pas dépasser la température maximale."
        )
    else:
        observation = {
            "initial_delay_num": float(initial_delay),
            "temperature_min": float(temperature_min),
            "temperature_max": float(temperature_max),
            "wind_speed": float(wind_speed),
            "scheduled_departure_minute": (
                departure_time.hour * 60 + departure_time.minute
            ),
            "month": departure_date.month,
            "day_of_week": departure_date.weekday(),
            "train_class": train_class,
            "first_station_name": origin,
            "final_station_name": destination,
            "holiday": str(holiday_choice == "Oui"),
            "next_day": str(next_day_choice == "Oui"),
            "weather": weather,
        }
        input_data = pd.DataFrame([observation], columns=features)
        probabilities = pipeline.predict_proba(input_data)
        classes = list(pipeline.classes_)
        positive_index = classes.index(positive_label)
        risk_probability = float(probabilities[0, positive_index])

        with st.container(border=True):
            st.subheader("Votre estimation")
            result_column, explanation_column = st.columns([1, 1.4])
            with result_column:
                st.metric("Probabilité estimée", f"{risk_probability:.1%}")
                st.progress(risk_probability)
                st.caption(
                    f"Seuil de décision du modèle : {threshold:.0%}."
                )

            with explanation_column:
                if risk_probability >= threshold:
                    st.error(
                        "Risque de retard détecté : le retard final pourrait "
                        "atteindre au moins 5 minutes."
                    )
                    st.caption(
                        "Prévoyez une marge si votre correspondance ou votre "
                        "arrivée est importante."
                    )
                else:
                    st.success(
                        "Aucun risque élevé détecté selon le seuil choisi."
                    )
                    st.caption(
                        "Cette estimation ne garantit pas l’absence de retard."
                    )

st.markdown(
    """
    <footer class="page-footer">
        Estimation indicative · Consultez les informations officielles du transporteur
    </footer>
    """,
    unsafe_allow_html=True,
)
