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


def run_sql_file(engine, path: Path, schema_map: dict[str, str] | None = None) -> None:
    """Executa um arquivo .sql inteiro (vários comandos) numa única transação.

    schema_map troca prefixos de schema (por exemplo, {"mimiciii_derived.": "features_test."}), na ordem
    dada; serve para os testes rodarem a mesma consulta sobre tabelas inventadas.
    """
    sql = Path(path).read_text(encoding="utf-8")
    for old, new in (schema_map or {}).items():
        sql = sql.replace(old, new)
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)


def load_csv_table(engine, path: Path, table: str, schema: str = "sepsis") -> int:
    """Carrega um CSV de catálogo (sql/catalogs/) numa tabela do banco, substituindo a anterior.

    Lê tudo como texto, sem converter vazio em nulo (uma via vazia é um valor do catálogo);
    a coluna `include`, quando existe, vira booleano. Devolve o número de linhas carregadas.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "include" in df.columns:
        df["include"] = df["include"].astype(int).astype(bool)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        df.to_sql(table, conn, schema=schema, if_exists="replace", index=False)
    return len(df)


def query_df(engine, sql: str) -> pd.DataFrame:
    """Use só para consultas agregadas: nunca traga linhas de paciente para o notebook."""
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn)
