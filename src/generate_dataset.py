"""
Generazione di un dataset sintetico di ticket aziendali (titolo + body),
con etichette di categoria e priorità (bassa/media/alta).

Output: data/tickets_dataset.csv
"""
from __future__ import annotations

import random
from pathlib import Path
import pandas as pd

SEED = 42
N_TICKETS = 400
CATEGORIES = ["Amministrazione", "Tecnico", "Commerciale"]

def get_templates() -> dict:
    return {
        "Amministrazione": {
            "titles": [
                "Richiesta fattura ordine {order}",
                "Problema pagamento ordine {order}",
                "Verifica stato fattura {order}",
                "Sollecito pagamento fattura {order}",
                "Nota di credito per fattura {order}",
                "Rimborso richiesto per ordine {order}",
            ],
            "bodies": [
                "Non ho ricevuto la fattura relativa all'ordine {order}. Potete rinviarla?",
                "L'importo della fattura {order} sembra errato: risultano {amount} euro invece di quanto previsto.",
                "Richiedo la nota di credito per la fattura {order} perché c'è una contestazione sull'importo.",
                "Il pagamento per l'ordine {order} risulta duplicato. Chiedo verifica e rimborso se necessario.",
                "Gentilmente, potete aggiornare i dati fiscali associati all'ordine {order} (P.IVA e intestazione)?",
                "La fattura dell'ordine {order} risulta scaduta, serve sollecito immediato e aggiornamento stato.",
            ],
            "prio_high": ["urgente", "scaduta", "scaduto", "sollecito immediato", "immediato"],
            "prio_med": ["problema", "errore", "verifica", "contestazione", "duplicato", "rimborso"],
            "prio_low": ["richiesta", "informazione", "gentilmente", "aggiornare", "rinviare"],
        },
        "Tecnico": {
            "titles": [
                "Errore sistema ordini",
                "Login non funzionante",
                "Errore 500 durante checkout",
                "Sito web non carica",
                "Database non risponde",
                "App mobile in crash",
                "Timeout durante pagamento",
            ],
            "bodies": [
                "Il sistema restituisce errore 500 quando provo a confermare l'ordine {order}. È bloccante e urgente.",
                "Il sito web non si carica da stamattina, ricevo timeout continui. Sembra down.",
                "Non riesco ad accedere: login non funzionante, password corretta ma il sistema rifiuta l'accesso.",
                "L'app mobile crasha quando apro lo storico ordini. È un bug che impedisce l'uso.",
                "Database non risponde e le pagine restano in caricamento. Problema critico.",
                "Durante il checkout compare un errore e non posso completare l'acquisto. Impossibile procedere.",
                "Il portale è lento e spesso va in timeout, potete verificare le performance?",
            ],
            "prio_high": ["bloccante", "down", "crash", "errore 500", "database", "critico", "impossibile", "urgente"],
            "prio_med": ["bug", "lentezza", "timeout", "errore", "performance"],
            "prio_low": ["domanda tecnica", "come funziona", "informazioni", "chiarimento"],
        },
        "Commerciale": {
            "titles": [
                "Richiesta preventivo prodotto {product}",
                "Informazioni su disponibilità prodotto {product}",
                "Tempi di consegna ordine {order}",
                "Modifica ordine in corso {order}",
                "Richiesta catalogo aggiornato",
                "Richiesta sconto per quantità",
            ],
            "bodies": [
                "Vorrei ricevere un preventivo per {qty} unità del prodotto codice {product}.",
                "Il prodotto {product} è disponibile? Avrei bisogno di informazioni su prezzi e condizioni di vendita.",
                "Devo modificare l'ordine {order} aggiungendo altri {qty} articoli. È possibile?",
                "Mi servono i tempi di consegna stimati per l'ordine {order}, potete aggiornarmi?",
                "Potete inviarmi il catalogo aggiornato e le offerte attuali? Grazie.",
                "Vorrei cancellare urgentemente l'ordine {order} entro oggi. Serve conferma immediata.",
                "È possibile applicare uno sconto per un ordine di {qty} pezzi del prodotto {product}?",
            ],
            "prio_high": ["cancellare urgentemente", "entro oggi", "immediata", "immediato", "urgente"],
            "prio_med": ["preventivo", "sconto", "modificare", "tempi di consegna", "ordine"],
            "prio_low": ["informazioni", "catalogo", "disponibile", "disponibilità", "offerte"],
        },
    }

def determine_priority(text: str, templates: dict, category: str) -> str:
    t = text.lower()
    conf = templates[category]
    if any(k in t for k in conf["prio_high"]):
        return "alta"
    if any(k in t for k in conf["prio_med"]):
        return "media"
    return "bassa"

def gen_order() -> int:
    return random.randint(1000, 9999)

def gen_qty() -> int:
    return random.choice([10, 20, 50, 100, 200, 500])

def gen_product() -> str:
    return f"ABC{random.randint(100, 999)}"

def gen_amount() -> int:
    return random.randint(100, 5000)

def fill_placeholders(s: str, order: int, qty: int, product: str, amount: int) -> str:
    return s.format(order=order, qty=qty, product=product, amount=amount)

def generate_ticket(ticket_id: int, category: str, templates: dict) -> dict:
    order = gen_order()
    qty = gen_qty()
    product = gen_product()
    amount = gen_amount()

    title_t = random.choice(templates[category]["titles"])
    body_t = random.choice(templates[category]["bodies"])

    title = fill_placeholders(title_t, order, qty, product, amount)
    body = fill_placeholders(body_t, order, qty, product, amount)

    full_text = f"{title} {body}"
    priority = determine_priority(full_text, templates, category)

    return {
        "id": ticket_id,
        "title": title,
        "body": body,
        "category": category,
        "priority": priority,
    }

def main() -> None:
    random.seed(SEED)

    templates = get_templates()

    # distribuzione bilanciata
    per_cat = N_TICKETS // len(CATEGORIES)
    remainder = N_TICKETS % len(CATEGORIES)

    rows = []
    ticket_id = 1
    for i, cat in enumerate(CATEGORIES):
        n = per_cat + (1 if i < remainder else 0)
        for _ in range(n):
            rows.append(generate_ticket(ticket_id, cat, templates))
            ticket_id += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # shuffle

    out_path = Path(__file__).resolve().parents[1] / "data" / "tickets_dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[OK] Dataset salvato in: {out_path}  (righe={len(df)})")

if __name__ == "__main__":
    main()
