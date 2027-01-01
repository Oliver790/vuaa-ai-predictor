import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Nastavenie dizajnu stránky
st.set_page_config(page_title="Oliver AI | VUAA & S&P 500 Predictor", page_icon="📈", layout="wide")

st.title("📈 AI Kvantitatívny Analyzátor: S&P 500 & VUAA")
st.markdown("Analýza trhových režimov, makroekonomiky (VIX, Úroky, Zlato, Ropa) a pravdepodobnostných scenárov pomocou modelu **XGBoost**.")

# Cache funkcia: Stiahne dáta a natrénuje model len raz za hodinu (aplikácia bude blesková!)
@st.cache_data(ttl=3600)
def nacitaj_a_natrenuj():
    tickery = {
        'SP500': '^GSPC',
        'VUAA': 'VUAA.DE',
        'VIX': '^VIX',
        'Uroky': '^TNX',
        'Zlato': 'GC=F',
        'Ropa': 'CL=F',
        'Dolar': 'DX-Y.NYB'
    }
    data = {}
    for nazov, symbol in tickery.items():
        stiahnute = yf.download(symbol, start="2000-01-01", progress=False)['Close']
        data[nazov] = stiahnute.squeeze()

    df = pd.DataFrame({k: v for k, v in data.items() if k != 'VUAA'}).ffill().dropna()

    for d in (1, 5, 21, 63):
        df[f'Zmena_{d}d'] = df['SP500'].pct_change(d)

    df['Max_252d'] = df['SP500'].rolling(252).max()
    df['Korekcia_pct'] = (df['SP500'] - df['Max_252d']) / df['Max_252d']
    df['SMA_50'] = df['SP500'].rolling(50).mean()
    df['SMA_200'] = df['SP500'].rolling(200).mean()
    df['Pomer_SMA50'] = df['SP500'] / df['SMA_50']
    df['Pomer_SMA200'] = df['SP500'] / df['SMA_200']

    delta = df['SP500'].diff()
    zisk = (delta.where(delta > 0, 0)).rolling(14).mean()
    strata = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + (zisk / strata)))

    df['VIX_zmena_5d'] = df['VIX'].pct_change(5)
    df['Uroky_zmena_21d'] = df['Uroky'].diff(21)
    df['Zlato_zmena_21d'] = df['Zlato'].pct_change(21)
    df['Ropa_zmena_21d'] = df['Ropa'].pct_change(21)

    df_clean = df.dropna().copy()
    dnes = df_clean.iloc[[-1]]
    vstupy = [c for c in df_clean.columns if c not in ('SP500', 'Max_252d', 'SMA_50', 'SMA_200')]

    horizonty = {'1 týždeň (5 dní)': 5, '1 mesiac (21 dní)': 21, '3 mesiace (63 dní)': 63}
    vysledky = {}

    for nazov, dni in horizonty.items():
        temp = df_clean.copy()
        temp['Buduci_vynos'] = temp['SP500'].shift(-dni) / temp['SP500'] - 1
        temp['Smer_hore'] = (temp['Buduci_vynos'] > 0).astype(int)
        temp = temp.dropna()

        split = int(len(temp) * 0.85)
        xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, random_state=42, eval_metric='logloss')
        xgb.fit(temp[vstupy].iloc[:split], temp['Smer_hore'].iloc[:split])

        presnost = accuracy_score(temp['Smer_hore'].iloc[split:], xgb.predict(temp[vstupy].iloc[split:])) * 100
        sance = xgb.predict_proba(dnes[vstupy])[0]
        pohyby = temp['Buduci_vynos']

        vysledky[nazov] = {
            'dni': dni,
            'presnost': presnost,
            'sanca_rast': sance[1] * 100,
            'sanca_pokles': sance[0] * 100,
            'pes': np.percentile(pohyby, 15),
            'real': np.median(pohyby),
            'opt': np.percentile(pohyby, 85),
            'vahy': dict(zip(vstupy, xgb.feature_importances_))
        }

    # Presný výpočet ročného maxima a korekcie priamo pre VUAA v EUR
    vuaa_vsetko = data['VUAA'].dropna()
    aktualne_vuaa = float(vuaa_vsetko.iloc[-1])
    max_vuaa_rok = float(vuaa_vsetko.tail(252).max())
    korekcia_vuaa_eur = ((aktualne_vuaa - max_vuaa_rok) / max_vuaa_rok) * 100
    posledny_datum_trhu = vuaa_vsetko.index[-1].strftime('%d.%m.%Y')
    historia_vuaa = vuaa_vsetko.tail(90)

    return vysledky, dnes, historia_vuaa, max_vuaa_rok, korekcia_vuaa_eur, posledny_datum_trhu

with st.spinner("🤖 AI sťahuje živé dáta z burzy a trénuje modely..."):
    vysledky, dnes, historia_vuaa, max_vuaa_rok, korekcia_vuaa_eur, posledny_datum_trhu = nacitaj_a_natrenuj()

aktualne_vuaa = float(historia_vuaa.iloc[-1])

# --- BOČNÝ PANEL / VSTUP OD POUŽÍVATEĽA ---
st.sidebar.header("⚙️ Nastavenie simulácie")
zadana_cena = st.sidebar.number_input("Tvoja / Vstupná cena VUAA (€):", min_value=10.0, max_value=1000.0, value=round(aktualne_vuaa, 2), step=0.5)
vybrany_horizont = st.sidebar.selectbox("Časový horizont analýzy:", list(vysledky.keys()), index=1)

# --- HORNÉ METRIKY (MAKRO STAV SVETA) ---
st.subheader(f"🌍 Aktuálny makroekonomický pulz trhu (Dáta k: {posledny_datum_trhu})")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Aktuálna cena VUAA", f"{aktualne_vuaa:.2f} €", f"Ročné max: {max_vuaa_rok:.2f} €")
col2.metric("Korekcia VUAA (EUR)", f"{korekcia_vuaa_eur:.2f} %", f"S&P 500 (USD): {float(dnes['Korekcia_pct'].values[0])*100:.2f} %")
col3.metric("Index strachu (VIX)", f"{float(dnes['VIX'].values[0]):.1f}")
col4.metric("10Y Úrokové sadzby", f"{float(dnes['Uroky'].values[0]):.2f} %")

st.divider()

# --- HLAVNÉ VÝSLEDKY PRE VYBRANÝ HORIZONT ---
res = vysledky[vybrany_horizont]
ciel_datum = (datetime.now() + timedelta(days=int(res['dni'] * 1.4))).strftime('%d.%m.%Y')

st.subheader(f"🎯 Predikcia AI pre horizont: {vybrany_horizont} (cca do {ciel_datum})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Pravdepodobnosť RASTU", f"{res['sanca_rast']:.1f} %", delta="Býčí signál" if res['sanca_rast'] > 55 else "Neutrálne")
c2.metric("Optimistický cieľ (85%)", f"{zadana_cena * (1 + res['opt']):.2f} €", f"{res['opt']*100:+.2f} %")
c3.metric("Realistický cieľ (50%)", f"{zadana_cena * (1 + res['real']):.2f} €", f"{res['real']*100:+.2f} %")
c4.metric("Pesimistický cieľ (15%)", f"{zadana_cena * (1 + res['pes']):.2f} €", f"{res['pes']*100:+.2f} %")

# --- INTERAKTÍVNY GRAF (PLOTLY) ---
fig = go.Figure()
fig.add_trace(go.Scatter(x=historia_vuaa.index, y=historia_vuaa.values, mode='lines', name='História VUAA (90 dní)', line=dict(color='#00CC96', width=2.5)))

buduce_datumy = [historia_vuaa.index[-1] + timedelta(days=int(vysledky[h]['dni']*1.4)) for h in vysledky]
buduce_datumy.insert(0, historia_vuaa.index[-1])

opt_ceny = [zadana_cena] + [zadana_cena * (1 + vysledky[h]['opt']) for h in vysledky]
real_ceny = [zadana_cena] + [zadana_cena * (1 + vysledky[h]['real']) for h in vysledky]
pes_ceny = [zadana_cena] + [zadana_cena * (1 + vysledky[h]['pes']) for h in vysledky]

fig.add_trace(go.Scatter(x=buduce_datumy, y=opt_ceny, mode='lines+markers', name='Optimistický (85%)', line=dict(color='#2ECC71', dash='dash')))
fig.add_trace(go.Scatter(x=buduce_datumy, y=real_ceny, mode='lines+markers', name='Realistický (50%)', line=dict(color='#3498DB', width=3)))
fig.add_trace(go.Scatter(x=buduce_datumy, y=pes_ceny, mode='lines+markers', name='Pesimistický (15%)', line=dict(color='#E74C3C', dash='dash')))

fig.update_layout(title="Interaktívna projekcia vývoja ceny VUAA (€)", xaxis_title="Dátum", yaxis_title="Cena (€)", hovermode="x unified", template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

# --- ČO OVPLYVNILO ROZHODOVANIE AI ---
with st.expander("🔍 Pozri sa do mozgu AI: Čo najviac ovplyvnilo túto predpoveď?"):
    st.write(f"Historická presnosť tohto modelu na testovacích dátach: **{res['presnost']:.2f} %**")
    top_faktory = pd.DataFrame(sorted(res['vahy'].items(), key=lambda x: x[1], reverse=True)[:6], columns=['Faktor', 'Váha'])
    top_faktory['Váha (%)'] = (top_faktory['Váha'] * 100).round(1)
    st.bar_chart(top_faktory.set_index('Faktor')['Váha (%)'])

st.caption("⚠️ Upozornenie: Tento nástroj slúži na vzdelávacie a analytické účely v oblasti dátovej vedy. Nejde o finančné poradenstvo.")
