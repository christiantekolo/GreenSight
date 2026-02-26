# ════════════════════════════════════════════════════════════════
# EnergiSight — GreenSight Lomé
# Application de prédiction énergétique et CO₂
# Déployée sur Hugging Face Spaces
# ════════════════════════════════════════════════════════════════

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ── Chargement des modèles ────────────────────────────────────────
# Sur Hugging Face, les fichiers .pkl sont dans le même dossier que app.py
model_energie = joblib.load('energisight_model_energie.pkl')
model_co2     = joblib.load('energisight_model_co2.pkl')

print('✅ Modèle ÉNERGIE chargé')
print('✅ Modèle CO₂     chargé')

# ── Configuration ─────────────────────────────────────────────────
DEFAULTS = {
    'PropertyGFAParking':              0.0,
    'SecondLargestPropertyUseTypeGFA': 0.0,
    'NumberofBuildings':               1.0,
    'Latitude':                        47.6,
    'Longitude':                      -122.3,
    'ParkingRatio':                    0.05,
    'ENERGYSTARScore':                 75.0,
    'ENERGYSTARScore_missing':         0.0,
    'LargestPropertyUseType':          'Office',
    'SecondLargestPropertyUseType':    'Office',
    'Neighborhood':                    'DOWNTOWN',
}

TYPES_BATIMENT = [
    'Hotel',
    'Office',
    'K-12 School',
    'University',
    'Hospital',
    'Supermarket / Grocery Store',
    'Restaurant',
    'Warehouse',
    'Medical Office',
    'Other',
]

# ── CSS ───────────────────────────────────────────────────────────
CSS = """
.gradio-container {
    background: linear-gradient(135deg, #0d1f17 0%, #142b20 50%, #1a3828 100%) !important;
    min-height: 100vh;
    font-family: 'Segoe UI', sans-serif !important;
}
.header-block {
    background: linear-gradient(90deg, #1a3828, #2c6e49);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 20px;
    border: 1px solid #52b78830;
}
label span {
    color: #a8d5b5 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}
.predict-btn {
    background: linear-gradient(90deg, #2c6e49, #52b788) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    padding: 14px !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    width: 100% !important;
}
.predict-btn:hover {
    background: linear-gradient(90deg, #52b788, #74c69d) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px #52b78840 !important;
}
"""

# ── Fonction de prédiction ────────────────────────────────────────
def predire(surface_m2, type_batiment, nb_etages,
            annee_construction, source_energie, pct_electricite):

    surface_ft2 = surface_m2 * 10.764
    age         = 2024 - int(annee_construction)
    elec_ratio  = pct_electricite / 100

    if source_energie == 'gas':
        gas_ratio, steam_ratio = 1.0 - elec_ratio, 0.0
    elif source_energie == 'steam':
        gas_ratio, steam_ratio = 0.0, 1.0 - elec_ratio
    else:
        gas_ratio   = max(0, 1.0 - elec_ratio - 0.02)
        steam_ratio = 0.02

    estimated_carbon_intensity = (
        elec_ratio  * 0.16 +
        gas_ratio   * 0.053 +
        steam_ratio * 0.06
    )

    base = {
        'PropertyGFATotal':                surface_ft2,
        'PropertyGFABuilding(s)':          surface_ft2,
        'PropertyGFAParking':              DEFAULTS['PropertyGFAParking'],
        'SecondLargestPropertyUseTypeGFA': DEFAULTS['SecondLargestPropertyUseTypeGFA'],
        'LargestPropertyUseTypeGFA':       surface_ft2 * 0.9,
        'NumberofFloors':                  float(nb_etages),
        'NumberofBuildings':               DEFAULTS['NumberofBuildings'],
        'Latitude':                        DEFAULTS['Latitude'],
        'Longitude':                       DEFAULTS['Longitude'],
        'BuildingAge':                     float(age),
        'ParkingRatio':                    DEFAULTS['ParkingRatio'],
        'ENERGYSTARScore':                 DEFAULTS['ENERGYSTARScore'],
        'ENERGYSTARScore_missing':         DEFAULTS['ENERGYSTARScore_missing'],
        'PrimaryPropertyType':             type_batiment,
        'LargestPropertyUseType':          DEFAULTS['LargestPropertyUseType'],
        'SecondLargestPropertyUseType':    DEFAULTS['SecondLargestPropertyUseType'],
        'Neighborhood':                    DEFAULTS['Neighborhood'],
    }

    X_energie = pd.DataFrame([base])
    X_co2     = pd.DataFrame([{**base,
        'elec_ratio':                 elec_ratio,
        'gas_ratio':                  gas_ratio,
        'steam_ratio':                steam_ratio,
        'estimated_carbon_intensity': estimated_carbon_intensity,
        'dominant_energy':            source_energie,
    }])

    energie_kbtu = np.expm1(model_energie.predict(X_energie)[0])
    co2_tonnes   = np.expm1(model_co2.predict(X_co2)[0])
    energie_kwh  = energie_kbtu * 0.293
    intensite    = energie_kwh / surface_m2
    equiv_voit   = co2_tonnes / 2.0
    equiv_arbres = int(co2_tonnes * 45)

    # Score DPE
    if intensite < 50:
        score, score_color, score_bg = "A", "#ffffff", "#1a7a3a"
    elif intensite < 100:
        score, score_color, score_bg = "B", "#ffffff", "#52b788"
    elif intensite < 200:
        score, score_color, score_bg = "C", "#1a2e22", "#a8e6c0"
    elif intensite < 300:
        score, score_color, score_bg = "D", "#1a2e22", "#f5e642"
    elif intensite < 400:
        score, score_color, score_bg = "E", "#ffffff", "#f5a623"
    elif intensite < 600:
        score, score_color, score_bg = "F", "#ffffff", "#e07b2a"
    else:
        score, score_color, score_bg = "G", "#ffffff", "#c0392b"

    # Niveau CO₂
    if co2_tonnes < 10:
        niveau, niv_color, niv_emoji, conseil = "Faible",     "#52b788", "🟢", "Empreinte carbone maîtrisée."
    elif co2_tonnes < 100:
        niveau, niv_color, niv_emoji, conseil = "Modéré",     "#f5e642", "🟡", "Des améliorations ciblées réduiraient significativement les émissions."
    elif co2_tonnes < 500:
        niveau, niv_color, niv_emoji, conseil = "Élevé",      "#f5a623", "🟠", "Action prioritaire recommandée sur ce bâtiment."
    else:
        niveau, niv_color, niv_emoji, conseil = "Très élevé", "#c0392b", "🔴", "Ce bâtiment doit être en tête des priorités de décarbonation."

    jauge_pct   = min(int((co2_tonnes / 1000) * 100), 100)
    jauge_intens = min(int(intensite / 6), 100)

    out_energie = f"""
<div style="background:linear-gradient(135deg,#0d2818,#1a3828);border:1px solid #52b78850;border-left:4px solid #52b788;border-radius:14px;padding:22px;margin-bottom:8px;">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
    <span style="font-size:28px;">⚡</span>
    <span style="color:#52b788;font-size:18px;font-weight:700;">Consommation Énergétique</span>
    <span style="margin-left:auto;background:{score_bg};color:{score_color};padding:5px 18px;border-radius:20px;font-size:20px;font-weight:900;">{score}</span>
  </div>
  <div style="display:flex;gap:16px;margin-bottom:18px;">
    <div style="flex:1;background:#0d1f1780;border-radius:12px;padding:16px;text-align:center;">
      <div style="color:#a8d5b5;font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">kWh / an</div>
      <div style="color:#ffffff;font-size:26px;font-weight:800;">{energie_kwh:,.0f}</div>
    </div>
    <div style="flex:1;background:#0d1f1780;border-radius:12px;padding:16px;text-align:center;">
      <div style="color:#a8d5b5;font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">kWh / m² / an</div>
      <div style="color:#ffffff;font-size:26px;font-weight:800;">{intensite:,.0f}</div>
    </div>
    <div style="flex:1;background:{score_bg};border-radius:12px;padding:16px;text-align:center;">
      <div style="color:{score_color};font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Score DPE</div>
      <div style="color:{score_color};font-size:36px;font-weight:900;">{score}</div>
    </div>
  </div>
  <div style="background:#0d1f1760;border-radius:10px;padding:12px;">
    <div style="color:#a8d5b5;font-size:11px;margin-bottom:6px;">Intensité — référence bâtiment performant &lt; 100 kWh/m²/an</div>
    <div style="background:#0d1f17;border-radius:6px;height:10px;overflow:hidden;">
      <div style="background:linear-gradient(90deg,#52b788,#f5a623,#c0392b);width:{jauge_intens}%;height:100%;border-radius:6px;"></div>
    </div>
  </div>
</div>
"""

    out_co2 = f"""
<div style="background:linear-gradient(135deg,#1a2510,#243315);border:1px solid #f5a62350;border-left:4px solid #f5a623;border-radius:14px;padding:22px;margin-bottom:8px;">
  <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">
    <span style="font-size:28px;">🌍</span>
    <span style="color:#f5a623;font-size:18px;font-weight:700;">Émissions CO₂</span>
    <span style="margin-left:auto;background:{niv_color}20;border:1px solid {niv_color};color:{niv_color};padding:4px 14px;border-radius:20px;font-size:13px;font-weight:700;">{niv_emoji} {niveau}</span>
  </div>
  <div style="display:flex;gap:16px;margin-bottom:18px;">
    <div style="flex:1;background:#0d1f1780;border-radius:12px;padding:16px;text-align:center;">
      <div style="color:#d4c5a0;font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">tonnes CO₂ / an</div>
      <div style="color:#ffffff;font-size:26px;font-weight:800;">{co2_tonnes:,.1f}</div>
    </div>
    <div style="flex:1;background:#0d1f1780;border-radius:12px;padding:16px;text-align:center;">
      <div style="color:#d4c5a0;font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">🚗 voitures / an</div>
      <div style="color:#ffffff;font-size:26px;font-weight:800;">{equiv_voit:,.0f}</div>
    </div>
    <div style="flex:1;background:#0d1f1780;border-radius:12px;padding:16px;text-align:center;">
      <div style="color:#d4c5a0;font-size:11px;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">🌳 arbres à planter</div>
      <div style="color:#ffffff;font-size:26px;font-weight:800;">{equiv_arbres:,}</div>
    </div>
  </div>
  <div style="background:#0d1f1760;border-radius:10px;padding:12px;margin-bottom:12px;">
    <div style="color:#d4c5a0;font-size:11px;margin-bottom:6px;">Niveau d'émission (0 → 1 000 tonnes)</div>
    <div style="background:#0d1f17;border-radius:6px;height:10px;overflow:hidden;">
      <div style="background:linear-gradient(90deg,#52b788,#f5a623,#c0392b);width:{jauge_pct}%;height:100%;border-radius:6px;"></div>
    </div>
  </div>
  <div style="background:{niv_color}15;border:1px solid {niv_color}40;border-radius:10px;padding:12px;">
    <span style="color:{niv_color};font-size:13px;">💡 {conseil}</span>
  </div>
</div>
<div style="background:#0d1f1760;border:1px solid #2c6e4940;border-radius:12px;padding:14px;margin-top:8px;">
  <div style="color:#5a8a6a;font-size:11px;line-height:1.8;">
    📊 Modèle entraîné sur Seattle 2016 — 1 547 bâtiments<br>
    🎯 R² Énergie = <strong style="color:#52b788;">0.79</strong> &nbsp;|&nbsp; R² CO₂ = <strong style="color:#52b788;">0.86</strong><br>
    ⚠️ Phase 2 : recalibrage CEET Lomé prévu (0,60 kg CO₂/kWh vs 0,16 Seattle)
  </div>
</div>
"""

    return out_energie, out_co2


# ── Interface ─────────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="EnergiSight — GreenSight Lomé") as demo:

    gr.HTML("""
    <div class="header-block">
      <div style="display:flex;align-items:center;gap:16px;">
        <span style="font-size:40px;">🌱</span>
        <div>
          <div style="color:#ffffff;font-size:26px;font-weight:800;">EnergiSight</div>
          <div style="color:#74c69d;font-size:14px;margin-top:2px;">Prédiction de consommation énergétique et d'émissions CO₂</div>
        </div>
        <div style="margin-left:auto;text-align:right;">
          <div style="color:#52b788;font-size:12px;font-weight:600;">GreenSight Lomé · 2026</div>
          <div style="color:#3a6b4a;font-size:11px;margin-top:2px;">Prototype · Seattle 2016 · ODD 13</div>
        </div>
      </div>
      <div style="margin-top:14px;padding-top:14px;border-top:1px solid #2c6e4940;color:#74c69d;font-size:13px;font-style:italic;">
        Renseignez les caractéristiques du bâtiment — la prédiction est instantanée.
      </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        with gr.Column(scale=1):
            gr.HTML('<div style="color:#74c69d;font-size:15px;font-weight:700;margin-bottom:12px;">📋 Caractéristiques du bâtiment</div>')

            surface = gr.Number(
                label="Surface totale (m²)",
                value=1000,
                info="Surface totale en mètres carrés (min. 50 m²)"
            )
            type_bat = gr.Dropdown(
                choices=TYPES_BATIMENT, value="Office",
                label="Type de bâtiment", info="Usage principal"
            )
            with gr.Row():
                nb_etages = gr.Slider(minimum=1, maximum=50, step=1, value=3, label="Nombre d'étages")
                annee     = gr.Slider(minimum=1900, maximum=2024, step=1, value=1990, label="Année de construction")

            source = gr.Radio(
                choices=[
                    ("⚡ Électricité (CEET / solaire)", "electric"),
                    ("🔥 Gaz naturel",                  "gas"),
                    ("💨 Vapeur",                       "steam"),
                ],
                value="electric", label="Source d'énergie principale"
            )
            pct_elec = gr.Slider(
                minimum=0, maximum=100, step=5, value=70,
                label="Part d'électricité (%)",
                info="70% si le bâtiment est essentiellement électrique"
            )
            btn = gr.Button("🔍  Lancer la prédiction", elem_classes=["predict-btn"], size="lg")

        with gr.Column(scale=1):
            gr.HTML('<div style="color:#74c69d;font-size:15px;font-weight:700;margin-bottom:12px;">📊 Résultats</div>')

            out_energie = gr.HTML(value="""
                <div style="background:#1a2e2260;border:1px dashed #2c6e4960;border-radius:14px;padding:40px;text-align:center;">
                  <div style="font-size:40px;margin-bottom:12px;">⚡</div>
                  <div style="color:#3a6b4a;font-size:14px;">La consommation énergétique s'affichera ici</div>
                </div>""")
            out_co2 = gr.HTML(value="""
                <div style="background:#1a2e2260;border:1px dashed #2c6e4960;border-radius:14px;padding:40px;text-align:center;">
                  <div style="font-size:40px;margin-bottom:12px;">🌍</div>
                  <div style="color:#3a6b4a;font-size:14px;">Les émissions CO₂ s'afficheront ici</div>
                </div>""")

    gr.HTML('<div style="color:#74c69d;font-size:14px;font-weight:700;margin:16px 0 8px;">💡 Exemples de bâtiments types — cliquez pour charger</div>')
    gr.Examples(
        examples=[
            [500,   "Office",                     3, 1995, "electric", 80],
            [2000,  "Hotel",                      5, 2005, "electric", 65],
            [800,   "K-12 School",                2, 1985, "electric", 70],
            [5000,  "Hospital",                   4, 2000, "electric", 75],
            [300,   "Restaurant",                 1, 2010, "gas",       30],
            [1500,  "Supermarket / Grocery Store", 1, 2000, "electric", 85],
            [10000, "University",                  6, 1975, "electric", 60],
        ],
        inputs=[surface, type_bat, nb_etages, annee, source, pct_elec],
        label=None
    )

    # Bouton
    btn.click(fn=predire,
              inputs=[surface, type_bat, nb_etages, annee, source, pct_elec],
              outputs=[out_energie, out_co2])

    # Live preview
    for inp in [surface, type_bat, nb_etages, annee, source, pct_elec]:
        inp.change(fn=predire,
                   inputs=[surface, type_bat, nb_etages, annee, source, pct_elec],
                   outputs=[out_energie, out_co2])

demo.launch()
