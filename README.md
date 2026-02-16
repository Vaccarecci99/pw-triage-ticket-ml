# Triage automatico dei ticket con Machine Learning

Prototipo essenziale e riproducibile per:
- classificare ticket (titolo + descrizione) nella categoria più pertinente: **Amministrazione / Tecnico / Commerciale**
- suggerire una priorità operativa: **bassa / media / alta**
- fornire metriche semplici (accuracy, F1) e una dashboard Streamlit.

## Requisiti
- Python 3.10 (consigliato)
- pip

## Installazione
Da terminale, nella cartella del progetto:

```bash
pip install -r requirements.txt
```

## Esecuzione (workflow completo)
1) Generazione dataset sintetico (400 ticket):
```bash
python src/generate_dataset.py
```

2) Training + valutazione + salvataggio modelli e grafici:
```bash
python src/train_models.py
```

3) Avvio dashboard:
```bash
streamlit run src/dashboard.py
```

La dashboard sarà disponibile su: http://localhost:8501

## Output generati
- `data/tickets_dataset.csv` (dataset sintetico)
- `models/vectorizer.pkl`, `models/model_category.pkl`, `models/model_priority.pkl`
- `results/` contiene confusion matrix, confronto metriche, feature importance e un file `metrics.json`

## Riproducibilità
Tutti gli script impostano seed fissi (`random_state=42`) per risultati ripetibili.
