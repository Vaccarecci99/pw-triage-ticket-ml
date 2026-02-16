"""
Dashboard Streamlit per classificazione ticket:
- input singolo ticket (title + body)
- output: categoria + priorità + confidenza
- 5 parole più influenti (top TF-IDF del ticket)
- batch CSV upload (colonne: title, body) + download risultati
"""
from __future__ import annotations

import json
import string
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

SEED = 42

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

@st.cache_resource
def load_models():
    root = Path(__file__).resolve().parents[1]
    vectorizer = joblib.load(root / "models" / "vectorizer.pkl")
    model_cat = joblib.load(root / "models" / "model_category.pkl")
    model_pri = joblib.load(root / "models" / "model_priority.pkl")
    metrics_path = root / "results" / "metrics.json"
    metrics = None
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return root, vectorizer, model_cat, model_pri, metrics

def top_words_from_tfidf(vectorizer, X_row, k=5):
    feature_names = vectorizer.get_feature_names_out()
    arr = X_row.toarray()[0]
    idx = arr.argsort()[-k:][::-1]
    words = [feature_names[i] for i in idx if arr[i] > 0]
    return words[:k]

def main():
    st.set_page_config(page_title="Sistema Classificazione Ticket", page_icon="🎫", layout="centered")
    st.title("🎫 Sistema di Classificazione Ticket")
    st.caption("Categoria (Amministrazione/Tecnico/Commerciale) + Priorità (bassa/media/alta)")

    try:
        root, vectorizer, model_category, model_priority, metrics = load_models()
    except Exception as e:
        st.error("Modelli non trovati. Esegui prima: `python src/train_models.py`")
        st.exception(e)
        return

    tab1, tab2, tab3 = st.tabs(["Ticket singolo", "Batch CSV", "Metriche"])

    with tab1:
        st.subheader("Inserisci un ticket")
        title = st.text_input("Titolo del ticket")
        body = st.text_area("Descrizione del ticket", height=160)

        if st.button("Classifica Ticket"):
            if not title or not body:
                st.warning("Inserisci sia titolo che descrizione.")
            else:
                text = preprocess_text(f"{title} {body}")
                X = vectorizer.transform([text])

                cat = model_category.predict(X)[0]
                pri = model_priority.predict(X)[0]

                # confidenza
                try:
                    cat_conf = float(np.max(model_category.predict_proba(X)[0]))
                except Exception:
                    cat_conf = None
                try:
                    pri_conf = float(np.max(model_priority.predict_proba(X)[0]))
                except Exception:
                    pri_conf = None

                st.success(f"**Categoria:** {cat}" + (f"  (confidenza: {cat_conf:.1%})" if cat_conf is not None else ""))
                st.info(f"**Priorità:** {pri}" + (f"  (confidenza: {pri_conf:.1%})" if pri_conf is not None else ""))

                words = top_words_from_tfidf(vectorizer, X, k=5)
                st.markdown("**Parole chiave più influenti (top TF-IDF):**")
                if words:
                    st.write(", ".join(words))
                else:
                    st.write("(nessuna parola significativa trovata)")

    with tab2:
        st.subheader("Classificazione Batch (CSV)")
        st.write("Carica un CSV con colonne: `title`, `body`")
        uploaded = st.file_uploader("Carica CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            if not {"title", "body"}.issubset(df.columns):
                st.error("Il CSV deve contenere le colonne `title` e `body`.")
            else:
                df["text"] = (df["title"].astype(str) + " " + df["body"].astype(str)).apply(preprocess_text)
                Xb = vectorizer.transform(df["text"])

                df["categoria_predetta"] = model_category.predict(Xb)
                df["priorita_predetta"] = model_priority.predict(Xb)

                st.dataframe(df[["title", "body", "categoria_predetta", "priorita_predetta"]], use_container_width=True)

                out_csv = df.drop(columns=["text"]).to_csv(index=False).encode("utf-8")
                st.download_button("📥 Scarica risultati", out_csv, file_name="predizioni_ticket.csv", mime="text/csv")

    with tab3:
        st.subheader("Metriche (da training)")
        if metrics is None:
            st.warning("Nessuna metrica trovata. Esegui `python src/train_models.py` per generare results/metrics.json")
        else:
            c = metrics["category"]
            p = metrics["priority"]
            st.write(f"**Categoria** - Accuracy: {c['accuracy']:.3f} | F1 macro: {c['f1_macro']:.3f}")
            st.write(f"**Priorità** - Accuracy: {p['accuracy']:.3f} | F1 macro: {p['f1_macro']:.3f}")

            # Mostra immagini se presenti
            img1 = root / "results" / "confusion_matrix_category.png"
            img2 = root / "results" / "confusion_matrix_priority.png"
            img3 = root / "results" / "metrics_comparison.png"
            if img1.exists():
                st.image(str(img1), caption="Confusion Matrix - Categoria")
            if img2.exists():
                st.image(str(img2), caption="Confusion Matrix - Priorità")
            if img3.exists():
                st.image(str(img3), caption="Confronto metriche")

if __name__ == "__main__":
    main()
