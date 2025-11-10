# Modello di Previsione dell'Insolvenza Aziendale

## Sommario

Questo progetto presenta un modello di machine learning avanzato per la previsione dell'insolvenza aziendale basato su dati finanziari. Il sistema utilizza un'architettura ensemble di due modelli "esperti" per bilanciare l'identificazione delle aziende a rischio (alta recall) con la precisione delle previsioni. Il modello finale è stato addestrato, valutato e reso interpretabile tramite l'analisi SHAP.

---

## Metodologia

Il modello finale è il risultato di un processo iterativo di sviluppo che include:
1.  **Feature Engineering:** Una pipeline automatizzata che esegue:
    *   Filtro delle feature altamente correlate.
    *   Selezione delle feature più predittive tramite `RFECV`.
    *   Creazione di feature di clustering con `KMeans` per identificare profili aziendali latenti.
    Il set di dati è stato ridotto da 95 a 33 feature ottimali.
2.  **Architettura Ensemble:**
    *   **Esperto di Recall (Logistic Regression + SMOTE):** Specializzato nell'identificare il maggior numero possibile di aziende a rischio, basandosi principalmente su indicatori di indebitamento.
    *   **Esperto di Precisione (Random Forest):** Specializzato nell'emettere un verdetto di "bancarotta" solo con alta confidenza, basandosi su indicatori di redditività come il ROA.
3.  **Logica di Decisione:** Una regola di ponderazione dinamica combina le probabilità dei due esperti per generare un punteggio di rischio finale.

---

## Performance del Modello Finale

Le performance sono state valutate su un test set tenuto da parte (20% del dataset totale), garantendo una stima imparziale delle capacità di generalizzazione del modello.

| Metrica | Valore sul Test Set |
| :--- | :--- |
| **AUC-ROC** | **0.944** |
| **AUC-PR** | **0.483** |
| **G-Mean** | 0.847 |
| **Balanced Accuracy** | 0.849 |
| **Recall (Sensitivity)** | 0.795 |
| **Specificity (TNR)** | 0.902 |
| **Precision (PPV)** | 0.213 |

![Matrice di Confusione](images/confusion_matrix.png)
![Curve di Valutazione](images/roc_pr_curves.png)

---

## Come Usare il Modello

Per utilizzare il modello e fare previsioni su nuovi dati.

### Prerequisiti
Assicurati di avere Python installato. Clona questo repository e installa le dipendenze:
```bash
git clone https://github.com/grotolo2001-rgb/corporate-bankruptcy-prediction.git
cd previsione_insolvenza
pip install -r requirements.txt
```

### Eseguire una Previsione
La funzione `predict_bankruptcy` nel file `src/predictor.py` carica il modello e fa previsioni. Richiede un DataFrame pandas con le stesse 95 colonne del dataset originale.

**Esempio di codice:**
```python
import pandas as pd
from src.predictor import predict_bankruptcy

# Carica i dati di nuove aziende (deve avere le 95 colonne originali)
nuovi_dati = pd.read_csv('percorso/al/tuo/file.csv')

# Ottieni le previsioni
risultati = predict_bankruptcy(nuovi_dati)

print(risultati)
```

---

## Struttura del Repository
```
├── model/                # Contiene il modello serializzato (.joblib)
├── data/                 # Contiene il dataset originale
├── images/               # Contiene i grafici di valutazione
├── src/                  # Contiene il codice sorgente
│   ├── train_model.py    # Script per addestrare il modello
│   └── predictor.py      # Script per fare previsioni
├── requirements.txt      # Dipendenze del progetto
└── README.md             # Questo file
```
