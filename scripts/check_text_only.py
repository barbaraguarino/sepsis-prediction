"""Confere que uma mudança no caderno só mexeu em texto (tarefa 7.3).

Compara notebooks/estudo.ipynb com a versão de uma referência do Git (padrão: origin/master):
(a) o código de cada célula, sem os comentários, é idêntico (pela árvore de sintaxe, `ast`);
(b) as saídas, a contagem de execução e os metadados de cada célula de código são idênticos;
(c) as células de código estão na mesma ordem e são as mesmas;
(d) as células de texto da referência continuam no caderno, na mesma ordem (as alteradas são listadas).
Não executa o caderno. Uso, da raiz do projeto: python scripts/check_text_only.py [referência]
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = "notebooks/estudo.ipynb"
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/master"
old = json.loads(subprocess.run(["git", "show", f"{ref}:{NB}"], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout)["cells"]
new = json.loads((ROOT / NB).read_text(encoding="utf-8"))["cells"]
code_old = [c for c in old if c["cell_type"] == "code"]
code_new = [c for c in new if c["cell_type"] == "code"]
print(f"referência: {ref}; células de código: {len(code_old)} na referência, {len(code_new)} no caderno")
assert len(code_old) == len(code_new), "número de células de código diferente"
for k, (a, b) in enumerate(zip(code_old, code_new)):
    tree_a, tree_b = (ast.dump(ast.parse("".join(c["source"]))) for c in (a, b))
    assert tree_a == tree_b, f"(a) código diferente na célula de código {k}"
    assert (a["outputs"], a.get("execution_count"), a["metadata"]) == \
           (b["outputs"], b.get("execution_count"), b["metadata"]), f"(b) saída diferente na célula de código {k}"
print(f"(a) árvore de sintaxe idêntica: {len(code_new)}/{len(code_old)}")
print(f"(b) saídas, contagem de execução e metadados idênticos: {len(code_new)}/{len(code_old)}")
print("(c) ordem das células de código: a mesma (comparadas par a par, na ordem)")
# (d) cada célula de texto da referência, na ordem, aparece no caderno, igual ou alterada no mesmo lugar.
text_new = ["".join(c["source"]) for c in new if c["cell_type"] != "code"]
n_text_old = sum(c["cell_type"] != "code" for c in old)
pos, changed = 0, []
for c in (c for c in old if c["cell_type"] != "code"):
    src = "".join(c["source"])
    if src in text_new[pos:]:
        pos = text_new.index(src, pos) + 1
    else:
        changed.append(src.split("\n")[0][:70])
print(f"(d) células de texto da referência: {n_text_old}; alteradas: {len(changed)}; "
      f"células de texto novas: {len(text_new) - n_text_old}")
for t in changed:
    print("    alterada:", t)
