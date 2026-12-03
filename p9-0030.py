from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier


def generar_dataset_transacciones(ruta_csv: Path, n_muestras: int = 5000, semilla: int = 30) -> pd.DataFrame:
    """Genera un dataset sintético de transacciones bancarias y lo guarda en CSV."""
    rng = np.random.default_rng(semilla)

    # ~4% de fraude real en la población simulada
    es_fraude = rng.binomial(1, 0.04, size=n_muestras)

    # Características de transacción
    monto = np.where(
        es_fraude == 1,
        rng.lognormal(mean=6.2, sigma=0.75, size=n_muestras),
        rng.lognormal(mean=3.8, sigma=0.65, size=n_muestras),
    )
    hora = np.where(
        es_fraude == 1,
        rng.choice([0, 1, 2, 3, 4, 22, 23], size=n_muestras),
        rng.integers(6, 23, size=n_muestras),
    )
    distancia_km = np.where(
        es_fraude == 1,
        rng.exponential(scale=85.0, size=n_muestras) + 15.0,
        rng.exponential(scale=12.0, size=n_muestras),
    )
    tx_ultima_hora = np.where(
        es_fraude == 1,
        rng.poisson(lam=4.2, size=n_muestras),
        rng.poisson(lam=0.9, size=n_muestras),
    )
    antiguedad_dias = rng.integers(5, 2500, size=n_muestras)

    df = pd.DataFrame(
        {
            "monto": np.round(monto, 2),
            "hora": hora,
            "distancia_km": np.round(distancia_km, 2),
            "tx_ultima_hora": tx_ultima_hora,
            "antiguedad_dias": antiguedad_dias,
            "es_fraude": es_fraude,
        }
    )

    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_csv, index=False)
    return df


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    ruta_csv = base_dir / "datos" / "transacciones.csv"

    df = generar_dataset_transacciones(ruta_csv=ruta_csv, n_muestras=5000, semilla=30)

    X = df[["monto", "hora", "distancia_km", "tx_ultima_hora", "antiguedad_dias"]]
    y_real = df["es_fraude"]

    # Separar conjunto de prueba (20%) con etiquetas reales para validar objetivamente
    X_train_pool, X_test, y_pool_real, y_test = train_test_split(
        X, y_real, test_size=0.20, random_state=30, stratify=y_real
    )

    # Simular 5% de transacciones auditadas (etiquetadas) y 95% sin etiquetar (-1)
    rng = np.random.default_rng(30)
    mascara_etiquetada = rng.random(len(y_pool_real)) < 0.05

    y_semi = np.where(mascara_etiquetada, y_pool_real, -1)

    # 1. Modelo puramente supervisado (solo usa el 5% etiquetado)
    X_sup = X_train_pool[mascara_etiquetada]
    y_sup = y_pool_real[mascara_etiquetada]

    modelo_base_sup = HistGradientBoostingClassifier(random_state=30)
    modelo_base_sup.fit(X_sup, y_sup)

    pred_sup = modelo_base_sup.predict(X_test)
    prob_sup = modelo_base_sup.predict_proba(X_test)[:, 1]

    # 2. Modelo semisupervisado (aprovecha el 5% etiquetado + el 95% sin etiquetar)
    modelo_base_semi = HistGradientBoostingClassifier(random_state=30)
    modelo_semi = SelfTrainingClassifier(
        estimator=modelo_base_semi,
        threshold=0.85,
        max_iter=10,
    )
    modelo_semi.fit(X_train_pool, y_semi)

    pred_semi = modelo_semi.predict(X_test)
    prob_semi = modelo_semi.predict_proba(X_test)[:, 1]

    print("=== RESUMEN DEL DATASET (0030) ===")
    print(f"Archivo generado: {ruta_csv}")
    print(f"Total registros: {len(df)} | Fraudes reales: {y_real.sum()} ({y_real.mean():.2%})")
    print(f"Muestras en pool entrenamiento: {len(y_pool_real)}")
    print(f"Etiquetadas (5% aprox.): {(y_semi != -1).sum()} | Sin etiquetar (95% aprox.): {(y_semi == -1).sum()}")

    print("\n=== MODELO SUPERVISADO (SOLO 5% ETIQUETADO) ===")
    print(f"Precision: {precision_score(y_test, pred_sup, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, pred_sup, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, pred_sup, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, prob_sup):.4f}")
    print("Matriz de confusión:\n", confusion_matrix(y_test, pred_sup))
    print(classification_report(y_test, pred_sup, digits=4, zero_division=0))

    print("=== MODELO SEMISUPERVISADO (SELF-TRAINING 5% + 95%) ===")
    print(f"Iteraciones ejecutadas: {modelo_semi.n_iter_}")
    print(f"Precision: {precision_score(y_test, pred_semi, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, pred_semi, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, pred_semi, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, prob_semi):.4f}")
    print("Matriz de confusión:\n", confusion_matrix(y_test, pred_semi))
    print(classification_report(y_test, pred_semi, digits=4, zero_division=0))


if __name__ == "__main__":
    main()