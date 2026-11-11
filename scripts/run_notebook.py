"""Executa as células de código do caderno fora do kernel do DataSpell, em ordem, até um título.

Uso (da raiz do projeto, com o .venv ativo):
    nohup setsid python scripts/run_notebook.py --stop-at "### 2.4" > logs/run_notebook.out 2>&1 &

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
args = parser.parse_args()

cells = json.loads(Path(args.notebook).read_text(encoding="utf-8"))["cells"]
os.chdir(ROOT / "notebooks")          # o caderno acha a raiz a partir da pasta notebooks/
namespace = {"__name__": "__main__"}
start = time.perf_counter()
for i, cell in enumerate(cells):
    source = "".join(cell["source"])
    if cell["cell_type"] == "markdown" and source.lstrip().startswith(args.stop_at):
        break
    if cell["cell_type"] != "code":
        continue
    t = time.perf_counter()
    exec(compile(source, f"<célula {i}>", "exec"), namespace)
    print(f"célula {i} ok ({time.perf_counter() - t:.0f} s)", flush=True)
else:
    sys.exit(f"título {args.stop_at!r} não encontrado")
print(f"fim: {time.perf_counter() - start:.0f} s", flush=True)
