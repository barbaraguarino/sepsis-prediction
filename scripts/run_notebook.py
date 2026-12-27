"""Executa as células de código do caderno fora do kernel do DataSpell, em ordem, até um título.

Uso (da raiz do projeto, com o .venv ativo):
    nohup setsid python scripts/run_notebook.py --stop-at "### 2.4" > logs/run_notebook.out 2>&1 &

Com --from, roda só as seções 2.1 e 2.2 (bibliotecas e funções de apoio, até o título "### 2.3") e depois as
células do título --from até --stop-at. Serve às etapas que só leem do disco, como o bootstrap do teste da hipótese da QP1, que não
podem refazer a avaliação no teste:
    python scripts/run_notebook.py --from "#### 3.2.4 Teste da hipótese da QP1" --stop-at "### 3.3" > logs/bootstrap.out 2>&1

Com --with-data (só junto com --from), roda também a seção 2.3 inteira (dados, variáveis e representações já
gravadas) e pula da 2.4 até o título --from: a busca, os retreinos e a avaliação no teste não rodam. Serve à
explicabilidade, que precisa das matrizes do teste, mas não pode refazer nada da 3.1 e da 3.2.

Sem --stop-at (só junto com --from), a execução vai até o fim do caderno; serve à seção 3.5, a última. A 3.4 lê só do disco:
    python scripts/run_notebook.py --from "### 3.4" --stop-at "### 3.5" --save-outputs > logs/resumo.out 2>&1

Com --save-outputs, a saída das células do título --from até --stop-at (o que é impresso, o valor da última
expressão e os gráficos) é gravada no próprio caderno, no lugar da saída anterior dessas células. As demais
células não mudam. Só use em seções cuja saída mostra apenas agregados e gráficos.

Com mais de um par --from/--stop-at (na ordem do caderno, um --stop-at para cada --from; o último pode faltar),
rodam as seções 2.1 e 2.2 (e a 2.3, com --with-data) e depois só as células de cada trecho; as do meio são puladas.
Serve à execução única no teste do ajuste fino, que grava na mesma execução, e num só uso do teste, as
células da estatística descritiva e as do ajuste fino:
    python scripts/run_notebook.py --from "#### 3.2.3 Estatística descritiva da coorte" --stop-at "#### 3.2.4 Teste da hipótese da QP1" \
        --from "#### 3.3.9 Modelo com ajuste fino" --stop-at "### 3.4" --with-data --save-outputs > logs/finetune_teste.out 2>&1

Com --no-save-from (só junto com --save-outputs), as células a partir desse título continuam rodando, mas a saída
delas no caderno fica como estava. Serve à execução final, que grava o caderno inteiro sem as saídas
do ajuste fino, que só entram depois do teste único do ajuste fino:
    python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs --no-save-from "#### 3.3.9 Modelo com ajuste fino" \
        --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/execucao_final.out 2>&1

Serve para a execução longa das representações das notas: o processo
não depende do DataSpell e pode ser retomado rodando o mesmo comando. As células são as do próprio
notebooks/estudo.ipynb, sem cópia de código. Sem --save-outputs, nada do que as células devolvem é impresso:
só o número de cada célula, para acompanhar o andamento.
"""
import argparse
import ast
import base64
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--notebook", default=str(ROOT / "notebooks" / "estudo.ipynb"))
parser.add_argument("--stop-at", action="append", default=[], help="início do título de markdown em que a execução para; sem ele (só junto "
                                         "com --from), a execução vai até o fim do caderno; repetível, um para cada --from")
parser.add_argument("--from", dest="start_at", action="append", default=[], help="início do título de markdown em que a execução recomeça, "
                                                     "depois das seções 2.1 e 2.2; repetível, na ordem do caderno")
parser.add_argument("--with-data", action="store_true", help="com --from: roda também a seção 2.3")
parser.add_argument("--save-outputs", action="store_true",
                    help="grava no caderno a saída das células de --from até --stop-at")
parser.add_argument("--no-save-from", help="com --save-outputs: início do título de markdown a partir do qual a "
                                           "saída das células não é gravada (as células continuam rodando)")
args = parser.parse_args()
if args.with_data and not args.start_at:
    parser.error("--with-data só vale junto com --from")
if not args.stop_at and not args.start_at:
    parser.error("sem --stop-at, use --from")
if args.save_outputs and not args.start_at:
    parser.error("--save-outputs só vale junto com --from")
if args.no_save_from and not args.save_outputs:
    parser.error("--no-save-from só vale junto com --save-outputs")
if len(args.start_at) > 1 and len(args.stop_at) not in (len(args.start_at), len(args.start_at) - 1):
    parser.error("com mais de um --from, use um --stop-at para cada --from (o último pode faltar)")
if not args.start_at and len(args.stop_at) > 1:
    parser.error("sem --from, use um só --stop-at")

if args.save_outputs:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None       # os gráficos são gravados no fim de cada célula


class Tee(io.TextIOBase):
    # Escreve no log (para acompanhar o andamento) e guarda o texto para a saída da célula.
    def __init__(self, stream):
        self.stream, self.buffer = stream, io.StringIO()

    def write(self, s):
        self.stream.write(s)
        self.buffer.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()


def run_cell(source: str, name: str, namespace: dict, capture: bool) -> list:
    # Executa a célula; com capture, devolve as saídas no formato do .ipynb (texto, última expressão, gráficos).
    if not capture:
        exec(compile(source, name, "exec"), namespace)
        return []
    tree = ast.parse(source)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    tee = Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        exec(compile(tree, name, "exec"), namespace)
        value = eval(compile(ast.Expression(last.value), name, "eval"), namespace) if last else None
    outputs = []
    if tee.buffer.getvalue():
        outputs.append({"name": "stdout", "output_type": "stream", "text": tee.buffer.getvalue().splitlines(True)})
    if value is not None:
        data = {"text/plain": repr(value).splitlines(True)}
        if hasattr(value, "_repr_html_") and value._repr_html_():
            data["text/html"] = value._repr_html_().splitlines(True)
        outputs.append({"data": data, "execution_count": None, "metadata": {}, "output_type": "execute_result"})
    for num in plt.get_fignums():
        png = io.BytesIO()
        plt.figure(num).savefig(png, format="png", bbox_inches="tight", dpi=100)
        outputs.append({"data": {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": ["<Figure>"]},
                        "metadata": {}, "output_type": "display_data"})
    plt.close("all")
    return outputs


notebook_path = Path(args.notebook)
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
cells = notebook["cells"]
os.chdir(ROOT / "notebooks")          # o caderno acha a raiz a partir da pasta notebooks/
namespace = {"__name__": "__main__"}
start = time.perf_counter()
skip_from = "### 2.4" if args.with_data else "### 2.3"
starts, stops = args.start_at, args.stop_at
r = 0                                  # trecho atual: starts[r] até stops[r]
skipping, found = False, not starts
no_save = False
saved = {}
for i, cell in enumerate(cells):
    source = "".join(cell["source"]).lstrip()
    if cell["cell_type"] == "markdown":
        if starts and r == 0 and not found and source.startswith(skip_from):
            skipping = True
        if r < len(starts) and not found and source.startswith(starts[r]):
            skipping, found = False, True
        if found and r < len(stops) and source.startswith(stops[r]):
            r += 1
            if r >= max(len(starts), 1):
                break
            skipping, found = True, False          # entre dois trechos, as células são puladas
            if r < len(starts) and source.startswith(starts[r]):
                skipping, found = False, True      # o trecho seguinte começa no mesmo título
        if args.no_save_from and source.startswith(args.no_save_from) and found:
            no_save = True
    if cell["cell_type"] != "code" or skipping:
        continue
    t = time.perf_counter()
    capture = args.save_outputs and found and not no_save
    outputs = run_cell(source, f"<célula {i}>", namespace, capture)
    if capture:
        saved[i] = (cell["source"], outputs)
    print(f"célula {i} ok ({time.perf_counter() - t:.0f} s)", flush=True)
else:
    if not found:
        sys.exit(f"título {starts[r]!r} não encontrado")
    if r < len(stops):
        sys.exit(f"título {stops[r]!r} não encontrado")
    if r < len(starts) - 1:
        sys.exit(f"título {starts[r + 1]!r} não encontrado")
if args.no_save_from and not no_save:
    sys.exit(f"título {args.no_save_from!r} não encontrado: saídas não gravadas")
if saved:
    # Relê o caderno do disco: só as saídas das células executadas mudam, mesmo que o código tenha sido salvo antes.
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    if any(i >= len(notebook["cells"]) or notebook["cells"][i]["source"] != src for i, (src, _) in saved.items()):
        sys.exit("o caderno mudou durante a execução: saídas não gravadas")
    for i, (_, outputs) in saved.items():
        notebook["cells"][i]["outputs"] = outputs
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saídas gravadas no caderno: {len(saved)} células", flush=True)
print(f"fim: {time.perf_counter() - start:.0f} s", flush=True)
