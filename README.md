# SUML_sen

Aplikacja w Streamlit, ktora na podstawie profilu i wieczornych nawykow przewiduje kategorie dlugu snu:
Optimal Recovery, Mild Deficit, Moderate Debt, Severe Sleep Debt.

Model korzysta tylko z nawykow (bez czasu snu i zmeczenia), zeby nie bylo przecieku informacji.

## Dane

Zbior z Kaggle: [sleep-debt-and-screen-time-late-night-phone-habits](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits)
(8500 wierszy, 18 kolumn).

Zmienne uzywane przez model:
- age, gender, occupation_type, chronotype
- bedtime_phone_minutes, primary_bedtime_app, screen_brightness_pct, blue_light_filter_active
- caffeine_post_5pm_mg, physical_activity_min

## Pliki

- `app.py` - aplikacja Streamlit
- `Przygotowanie_danych_projektowych_i_modelowanie_kod_PART2.ipynb` - przygotowanie danych, porownanie modeli, zapis najlepszego modelu
- `bedtime_screentime_sleep_debt.csv` - dane
- `model.joblib` - wytrenowany model (Random Forest)
- `requirements.txt` - biblioteki

## Model

Porownane zostaly modele (GridSearchCV, StratifiedKFold 5, f1_macro). Najlepszy wyszedl Random Forest
(n_estimators=400, min_samples_leaf=3, max_depth=None).

Wyniki na zbiorze testowym:
- accuracy: 0.709
- macro F1: 0.677
- balanced accuracy: 0.684

## Uruchomienie

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Model musi byc wczytany ta sama wersja scikit-learn, w ktorej byl zapisany (1.8.0), dlatego jest ona przypieta w `requirements.txt`.

Jezeli nie ma pliku `model.joblib`, trzeba uruchomic notebook - ostatnia komorka zapisuje model.
