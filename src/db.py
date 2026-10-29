"""Conexão com o PostgreSQL local do MIMIC-III e execução dos arquivos de sql/."""

import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

# Sem usuário/senha no código: por padrão, conexão local por socket com o usuário do sistema.
# Para outro banco, defina a variável de ambiente MIMIC_DB_URL.
DEFAULT_DB_URL = "postgresql+psycopg2:///mimic"


def get_engine():
    return create_engine(os.environ.get("MIMIC_DB_URL", DEFAULT_DB_URL))


def run_sql_file(engine, path: Path) -> None:
    """Executa um arquivo .sql inteiro (vários comandos) numa única transação."""
    with engine.begin() as conn:
        conn.exec_driver_sql(Path(path).read_text(encoding="utf-8"))


def query_df(engine, sql: str) -> pd.DataFrame:
    """Use só para consultas agregadas: nunca traga linhas de paciente para o notebook."""
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)
