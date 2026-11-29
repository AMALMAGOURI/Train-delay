# Prévision du risque de retard des trains

Application Streamlit qui estime, à partir des informations connues au départ,
si le retard final d'un train pourrait atteindre 5 minutes ou plus.

## Lancer l'application

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Le modèle entraîné doit être présent dans `models/modele_final.joblib`.
L'application fournit une estimation indicative et ne remplace pas les
informations officielles du transporteur.
