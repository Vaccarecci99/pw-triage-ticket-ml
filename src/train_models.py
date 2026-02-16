"""
Training e valutazione dei modelli:
- Categoria: Multinomial Naive Bayes
- Priorità: Random Forest Classifier

Output:
- models/*.pkl
- results/*.png
- results/metrics.json
"""
from __future__ import annotations

import json
import string
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def save_confusion_matrix(cm: np.ndarray, labels: list[str], out_file: Path, title: str) -> None:
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predetto")
    plt.ylabel("Reale")
    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    plt.close()

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "tickets_dataset.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset non trovato: {data_path}. Esegui prima generate_dataset.py")

    df = pd.read_csv(data_path)
    df["text"] = (df["title"].astype(str) + " " + df["body"].astype(str)).apply(preprocess_text)

    # TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 2),
        min_df=2,
        stop_words=['il', 'lo', 'la', 'i', 'gli', 'le', 'un', 'uno', 'una', 'di', 'a', 'da', 'in', 'su', 'per', 'tra', 'fra', 'e', 'ed', 'o', 'od', 'ma', 'che', 'chi', 'cui', 'come', 'dove', 'quando', 'quanto', 'quale', 'quali', 'mi', 'ti', 'si', 'ci', 'vi', 'ne', 'io', 'tu', 'lui', 'lei', 'noi', 'voi', 'loro', 'mio', 'mia', 'miei', 'mie', 'tuo', 'tua', 'tuoi', 'tue', 'suo', 'sua', 'suoi', 'sue', 'nostro', 'nostra', 'nostri', 'nostre', 'vostro', 'vostra', 'vostri', 'vostre', 'questo', 'questa', 'questi', 'queste', 'quello', 'quella', 'quelli', 'quelle', 'sono', 'sei', 'è', 'sia', 'siamo', 'siete', 'era', 'erano', 'sarà', 'sarei', 'sarebbe', 'ho', 'hai', 'ha', 'abbiamo', 'avete', 'hanno', 'avevo', 'avevi', 'aveva', 'avevano', 'non', 'più', 'meno', 'molto', 'molti', 'molte', 'poco', 'pochi', 'poche', 'anche', 'solo', 'già', 'qui', 'qua', 'lì', 'là', 'ora', 'poi', 'sempre', 'mai', 'ancora', 'perché', 'perche', 'al', 'allo', 'alla', 'ai', 'agli', 'alle', 'del', 'dello', 'della', 'dei', 'degli', 'delle', 'nel', 'nello', 'nella', 'nei', 'negli', 'nelle', 'sul', 'sullo', 'sulla', 'sui', 'sugli', 'sulle'],
    )
    X = vectorizer.fit_transform(df["text"])

    # Split
    X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = train_test_split(
        X, df["category"], df["priority"],
        test_size=0.2,
        random_state=SEED,
        stratify=df["category"],
    )

    # Modello categoria
    model_category = MultinomialNB(alpha=0.1)
    model_category.fit(X_train, y_cat_train)
    y_pred_cat = model_category.predict(X_test)

    # Modello priorità
    model_priority = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=SEED,
    )
    model_priority.fit(X_train, y_pri_train)
    y_pred_pri = model_priority.predict(X_test)

    # Metriche
    metrics = {}

    metrics["category"] = {
        "accuracy": float(accuracy_score(y_cat_test, y_pred_cat)),
        "f1_macro": float(f1_score(y_cat_test, y_pred_cat, average="macro")),
        "f1_weighted": float(f1_score(y_cat_test, y_pred_cat, average="weighted")),
        "report": classification_report(y_cat_test, y_pred_cat, output_dict=True),
        "labels": sorted(df["category"].unique().tolist()),
    }

    metrics["priority"] = {
        "accuracy": float(accuracy_score(y_pri_test, y_pred_pri)),
        "f1_macro": float(f1_score(y_pri_test, y_pred_pri, average="macro")),
        "f1_weighted": float(f1_score(y_pri_test, y_pred_pri, average="weighted")),
        "report": classification_report(y_pri_test, y_pred_pri, output_dict=True),
        "labels": sorted(df["priority"].unique().tolist()),
    }

    # Salvataggi
    models_dir = root / "models"
    results_dir = root / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    joblib.dump(vectorizer, models_dir / "vectorizer.pkl")
    joblib.dump(model_category, models_dir / "model_category.pkl")
    joblib.dump(model_priority, models_dir / "model_priority.pkl")

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Confusion matrices
    cm_cat = confusion_matrix(y_cat_test, y_pred_cat, labels=metrics["category"]["labels"])
    cm_pri = confusion_matrix(y_pri_test, y_pred_pri, labels=metrics["priority"]["labels"])

    save_confusion_matrix(cm_cat, metrics["category"]["labels"], results_dir / "confusion_matrix_category.png",
                          "Confusion Matrix - Categoria")
    save_confusion_matrix(cm_pri, metrics["priority"]["labels"], results_dir / "confusion_matrix_priority.png",
                          "Confusion Matrix - Priorità")

    # Confronto metriche
    plt.figure()
    names = ["Categoria", "Priorità"]
    accs = [metrics["category"]["accuracy"], metrics["priority"]["accuracy"]]
    f1s = [metrics["category"]["f1_macro"], metrics["priority"]["f1_macro"]]
    x = np.arange(len(names))
    width = 0.35
    plt.bar(x - width/2, accs, width, label="Accuracy")
    plt.bar(x + width/2, f1s, width, label="F1 macro")
    plt.xticks(x, names)
    plt.ylim(0, 1.0)
    plt.title("Confronto metriche")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "metrics_comparison.png", dpi=200)
    plt.close()

    # Feature importance (Random Forest) - top 15
    try:
        importances = model_priority.feature_importances_
        feature_names = vectorizer.get_feature_names_out()
        top_idx = np.argsort(importances)[-15:][::-1]
        plt.figure()
        plt.bar(range(len(top_idx)), importances[top_idx])
        plt.xticks(range(len(top_idx)), [feature_names[i] for i in top_idx], rotation=75, ha="right")
        plt.title("Random Forest - Feature importance (top 15)")
        plt.tight_layout()
        plt.savefig(results_dir / "feature_importance_priority.png", dpi=200)
        plt.close()
    except Exception:
        pass

    # Stampa a console (utile per chi corregge)
    print("=== RISULTATI CATEGORIA ===")
    print(classification_report(y_cat_test, y_pred_cat))
    print("=== RISULTATI PRIORITÀ ===")
    print(classification_report(y_pri_test, y_pred_pri))
    print(f"[OK] Modelli salvati in: {models_dir}")
    print(f"[OK] Risultati salvati in: {results_dir}")

if __name__ == "__main__":
    main()
