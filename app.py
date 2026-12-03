import os

import joblib
import pandas as pd
import streamlit as st

folder = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title='Dlug snu', page_icon='😴')

st.title('Czy masz dlug snu?')
st.write('Wpisz swoj profil i wieczorne nawyki, a model oceni ryzyko dlugu snu. '
         'Model korzysta tylko z nawykow, bez czasu snu i zmeczenia.')

klasy = ['Optimal Recovery', 'Mild Deficit', 'Moderate Debt', 'Severe Sleep Debt']


@st.cache_resource
def wczytaj_model():
    return joblib.load(os.path.join(folder, 'model.joblib'))


@st.cache_data
def wczytaj_dane():
    return pd.read_csv(os.path.join(folder, 'bedtime_screentime_sleep_debt.csv'))


if not os.path.exists(os.path.join(folder, 'model.joblib')):
    st.error('Brak pliku model.joblib. Uruchom notebook Przygotowanie_danych_projektowych_i_modelowanie_kod_PART2.ipynb')
    st.stop()

model = wczytaj_model()
df = wczytaj_dane()


def liczba(etykieta, kolumna):
    return st.slider(etykieta, int(df[kolumna].min()), int(df[kolumna].max()), int(df[kolumna].median()))


def lista(etykieta, kolumna):
    opcje = sorted(df[kolumna].unique())
    return st.selectbox(etykieta, opcje, index=opcje.index(df[kolumna].mode()[0]))


st.subheader('Profil')
col1, col2 = st.columns(2)
with col1:
    age = liczba('Wiek', 'age')
    gender = lista('Plec', 'gender')
with col2:
    occupation_type = lista('Rodzaj pracy', 'occupation_type')
    chronotype = lista('Chronotyp', 'chronotype')

st.subheader('Wieczorne nawyki')
col3, col4 = st.columns(2)
with col3:
    bedtime_phone_minutes = liczba('Telefon przed snem (min)', 'bedtime_phone_minutes')
    primary_bedtime_app = lista('Najczesciej uzywana aplikacja', 'primary_bedtime_app')
    screen_brightness_pct = liczba('Jasnosc ekranu (%)', 'screen_brightness_pct')
with col4:
    caffeine_post_5pm_mg = liczba('Kofeina po 17:00 (mg)', 'caffeine_post_5pm_mg')
    physical_activity_min = liczba('Aktywnosc fizyczna (min)', 'physical_activity_min')
    blue_light_filter_active = st.checkbox('Filtr swiatla niebieskiego',
                                           value=bool(df['blue_light_filter_active'].mode()[0]))

x = pd.DataFrame([{
    'age': age,
    'bedtime_phone_minutes': bedtime_phone_minutes,
    'screen_brightness_pct': screen_brightness_pct,
    'blue_light_filter_active': int(blue_light_filter_active),
    'caffeine_post_5pm_mg': caffeine_post_5pm_mg,
    'physical_activity_min': physical_activity_min,
    'gender': gender,
    'occupation_type': occupation_type,
    'chronotype': chronotype,
    'primary_bedtime_app': primary_bedtime_app,
}])

if st.button('Sprawdz'):
    st.subheader('Wynik')

    szanse = pd.Series(model.predict_proba(x)[0], index=klasy)

    st.metric('Przewidywana kategoria', szanse.idxmax())
    st.bar_chart(szanse, sort=False)

    with st.expander('Dane wyslane do modelu'):
        st.dataframe(x)
