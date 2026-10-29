# sepsis-prediction

Predição de sepse de início hospitalar no MIMIC-III: XGBoost só com dados estruturados × XGBoost com dados estruturados e notas clínicas.

## Conceitos do mimic-code (`mimiciii_derived`)

O estudo usa os conceitos derivados do mimic-code, construídos no schema `mimiciii_derived` do PostgreSQL (decisão D8). Os scripts estão versionados em `sql/mimic-code/`, copiados sem alterações do commit `303d26c623dcc9c49cc0f204468d4acc2f063797` (01/09/2026) de https://github.com/MIT-LCP/mimic-code (licença MIT).

A origem, os comandos de construção e o registro de cada execução (data, tempo, tabelas) estão em [`sql/mimic-code/VERSAO.md`](sql/mimic-code/VERSAO.md). A seção 3.1 do notebook confere se a construção está completa.

Os scripts só leem o schema `mimiciii` (os dados do MIMIC-III v1.4) e gravam em `mimiciii_derived`.
