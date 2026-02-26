---
title: EnergiSight
emoji: 🌱
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 5.20.1
app_file: app.py
pinned: false
license: mit
python_version: "3.11"
---

# 🌱 EnergiSight — GreenSight Lomé

Prédiction de la consommation énergétique et des émissions CO₂  
des bâtiments non résidentiels.

**Projet EnergiSight · Programme D-CLIC / OIF · 2026**

---

### Comment ça marche

Renseignez 6 caractéristiques du bâtiment :
- Surface totale (m²)
- Type d'usage (bureau, hôtel, école...)
- Nombre d'étages
- Année de construction
- Source d'énergie principale
- Part d'électricité dans la consommation

Le modèle prédit instantanément :
- ⚡ Consommation énergétique annuelle (kWh)
- 🌍 Émissions CO₂ annuelles (tonnes)
- 📊 Score de performance DPE (A à G)

---

### Modèles

- **XGBoost Tuné** entraîné sur Seattle Building Energy Benchmarking 2016
- 1 547 bâtiments non résidentiels · 22 features
- R² Énergie = **0.79** · R² CO₂ = **0.86**

---

### Contexte

Développé dans le cadre du projet EnergiSight (GreenSight Lomé, Togo).  
Contribution à l'ODD 13 — Mesures relatives à la lutte contre les changements climatiques.

Phase 2 en cours : recalibrage sur données Lomé avec le facteur d'émission  
de la CEET (0,60 kg CO₂/kWh vs 0,16 kg CO₂/kWh à Seattle).
