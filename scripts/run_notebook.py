"""Executa as células de código do caderno fora do kernel do DataSpell, em ordem, até um título.

Uso (da raiz do projeto, com o .venv ativo):
    nohup setsid python scripts/run_notebook.py --stop-at "### 2.4" > logs/run_notebook.out 2>&1 &

Com --from, roda só as seções 2.1 e 2.2 (bibliotecas e funções de apoio, até o título "### 2.3") e depois as
células do título --from até --stop-at. Serve às etapas que só leem do disco, como o bootstrap (5.11), que não
podem refazer a avaliação no teste:
    python scripts/run_notebook.py --from "**Teste da hipótese da QP1" --stop-at "### 3.3" > logs/bootstrap.out 2>&1

Serve para a execução longa das representações das notas (§13, "Execução em segundo plano"): o processo
não depende do DataSpell e pode ser retomado rodando o mesmo comando. As células são as do próprio
notebooks/estudo.ipynb, sem cópia de código. Nada do que as células devolvem é impresso: só o número de
cada célula, para acompanhar o andamento.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--notebook", default=str(ROOT / "notebooks" / "estudo.ipynb"))
parser.add_argument("--stop-at", required=True, help="início do título de markdown em que a execução para")
parser.add_argument("--from", dest="start_at", help="início do título de markdown em que a execução recomeça, "
                                                     "depois das seções 2.1 e 2.2")
args = parser.parse_args()

cells = json.loads(Path(args.notebook).read_text(encoding="utf-8"))["cells"]
os.chdir(ROOT / "notebooks")          # o caderno acha a raiz a partir da pasta notebooks/
namespace = {"__name__": "__main__"}
start = time.perf_counter()
skipping, found = False, args.start_at is None
for i, cell in enumerate(cells):
    source = "".join(cell["source"]).lstrip()
    if cell["cell_type"] == "markdown":
        if args.start_at and not found and source.startswith("### 2.3"):
            skipping = True
        if args.start_at and source.startswith(args.start_at):
            skipping, found = False, True
        if source.startswith(args.stop_at) and found:
            break
    if cell["cell_type"] != "code" or skipping:
        continue
    t = time.perf_counter()
    exec(compile(source, f"<célula {i}>", "exec"), namespace)
    print(f"célula {i} ok ({time.perf_counter() - t:.0f} s)", flush=True)
else:
    sys.exit(f"título {args.stop_at!r} não encontrado" if found else f"título {args.start_at!r} não encontrado")
print(f"fim: {time.perf_counter() - start:.0f} s", flush=True)
