"""Divisão única da coorte em treino (80%) e teste (20%), estratificada pelo rótulo (§12 do Planejamento)."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sqlalchemy import text

SEED = 42          # §12: semente única, fixada antes de qualquer resultado
TEST_SIZE = 0.20


def build_split(engine) -> None:
    """Grava sepsis.split (subject_id, is_test), uma linha por paciente de sepsis.cohort_final.

    Os pacientes são ordenados por subject_id antes do sorteio: o SQL não garante a ordem das linhas,
    e sem ordem fixa a mesma semente poderia dar outra divisão. Nada é exibido; só o banco recebe o resultado.
    """
    with engine.connect() as conn:
        cohort = pd.read_sql(text("SELECT subject_id, y FROM sepsis.cohort_final ORDER BY subject_id"), conn)
    _, test_ids = train_test_split(
        cohort["subject_id"], test_size=TEST_SIZE, stratify=cohort["y"], random_state=SEED
    )
    split = pd.DataFrame({
        "subject_id": cohort["subject_id"],
        "is_test": cohort["subject_id"].isin(test_ids),
    })
    with engine.begin() as conn:
        split.to_sql("split", conn, schema="sepsis", if_exists="replace", index=False)
        conn.exec_driver_sql("ALTER TABLE sepsis.split ADD PRIMARY KEY (subject_id)")
