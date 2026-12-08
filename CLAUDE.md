# sepsis-prediction

Código do Projeto de Aplicação: predição de sepse de início hospitalar (HOS) no MIMIC-III, comparando um XGBoost só com dados estruturados e um XGBoost com dados estruturados e notas clínicas (ClinicalBERT). Repositório público desde 04/12/2026; a versão entregue tem a tag `entrega-04-12-2026`.

As regras gerais (quem é a Barbara, papéis, dados, Git, texto público) estão no `CLAUDE.md` da pasta principal do projeto, a pasta que contém este repositório, o de documentação e `copias/`. Este arquivo traz só o que é deste repositório. Os documentos do estudo (Definição, Planejamento, Operação, Análise, Apêndices, `TAREFAS.md`) ficam no repositório `sepsis-prediction-docs`, nessa mesma pasta principal. Em dúvida sobre o que o estudo manda fazer, leia lá antes de decidir; não invente critério de coorte, rótulo ou métrica.

## Estrutura

- `notebooks/estudo.ipynb`: caderno único, com as seções da Apresentação e Empacotamento. Limpeza, janelas, rótulo, critério de exclusão 5, variáveis, divisão treino/teste e funções de apoio ficam em pandas, nas células. Os títulos das seções são âncoras dos comandos abaixo: não os mude sem atualizar os comandos, o `README.md` e o `scripts/run_notebook.py`.
- SQL: só extração, escrito nas células (critérios 1 a 4 e leitura da base e do `mimiciii_derived`); nada é gravado no banco. Os scripts do mimic-code ficam numa cópia local em `sql/mimic-code/`, ignorada pelo Git; o commit usado está no `README.md`.
- `catalogs/`: os três catálogos do rótulo (antibióticos, vias e tipos de amostra) e o dicionário da QP2 (`qp2_rules.csv`, congelado antes da execução) e a lista de cobertura do SHAP por palavra (`shap_cobertura.csv`, congelada antes do teste), em CSV, lidos pelo caderno.
- Testes: no próprio caderno, em Python simples, rodando a cada execução; a função `check` interrompe a execução se uma regra falhar.
- `data/`: dados, representações e resultados. Fora do Git.
- `figuras/`: figuras do README, tiradas das saídas gravadas do caderno ou gravadas pela 3.4 (`metricas_limiar.png`, `alarmes_falsos.png`, `diferencas_auprc.png` e `tipo_nota_decisiva.png`); só agregados.
- `scripts/run_notebook.py`: executa células do caderno fora do kernel, em segundo plano; `--from` e `--stop-at` podem ser repetidos, um trecho por par.
- `scripts/check_text_only.py`: prova, sem executar, que uma mudança no caderno só mexeu em texto (código, saídas e ordem iguais aos da referência).
- `requirements.txt`: versões fixadas. `NOTAS_IMPLEMENTACAO.md`: divergências e detalhes entre o plano e o código.

## Regras deste repositório

- Saída de célula também vai para o Git e é pública: só agregados e gráficos sem um ponto por paciente.
- Nunca versione `data/`, `.env` nem credenciais. Nada de caminho absoluto no código. Seeds fixas.
- Métrica principal: AUPRC; comparação por *bootstrap* pareado da diferença, α = 0,05, bicaudal. Relato pelo TRIPOD+AI.

## Stack e convenções

- Python 3.14 no `.venv` da raiz. Instalar só as bibliotecas da tarefa; depois, refaça o `pip freeze > requirements.txt` (sem o `pandas-stubs`, que o DataSpell instala).
- Banco: PostgreSQL local com o MIMIC-III e os conceitos do mimic-code em `mimiciii_derived`.
- GPU GTX 1050 Ti (4 GB), usada só no ClinicalBERT; o XGBoost roda na CPU (`xgboost-cpu`).
- Código e nomes em inglês; texto do caderno e comentários em português. Funções de apoio em células próprias, na seção 2.2; nada de células gigantes. Datas em dd/mm/aaaa.

## Comandos

Criar o ambiente virtual e instalar as bibliotecas (Python 3.14; o `.venv` fica na raiz e é ignorado pelo Git):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Abrir o notebook: no DataSpell, configure o interpretador do projeto como `.venv/bin/python` (Settings > Python Interpreter) e abra `notebooks/estudo.ipynb`, selecionando esse mesmo interpretador como kernel. Abrir com as saídas gravadas não executa nada; executar só quando a tarefa pedir (ver as regras acima).

`requirements.txt` guarda as versões fixadas (`pip freeze`). Para o XGBoost usa-se `xgboost-cpu` (sem GPU); `import xgboost` continua igual. `torch` e `transformers` entraram na etapa 5.7, `shap` na 5.8 e `statsmodels` na 5.12 (parte 2, curva de calibração): ao instalar outra biblioteca, refaça o `pip freeze > requirements.txt` (sem o `pandas-stubs`, que o DataSpell instala).

Representações das notas (ClinicalBERT, cerca de 3 h 50 min na GPU), fora do DataSpell e em segundo plano, da raiz do projeto; o mesmo comando retoma da primeira parte que falta, e o andamento fica em `logs/note_embeddings.log`:

```bash
nohup setsid .venv/bin/python scripts/run_notebook.py --stop-at "#### 2.3.16" > logs/run_notebook.out 2>&1 &
```

Execução-piloto (5.8, `PILOT = True` na seção 2.4: 5% do treino e 3 combinações), sem GPU, da raiz do projeto; leva cerca de 8 min, com pico de 5 GiB, e grava em `data/pilot/`:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --stop-at "### 3.4" > logs/pilot.out 2>&1
```

Busca e retreinos (5.10, `PILOT = False`): levaram cerca de 3 h 25 min de máquina em 13/11/2026. A busca grava cada combinação em `data/runs/search/` e retoma de onde parou. Com o mascaramento (A-125), as representações mascaradas levaram 3 h 33 min na GPU em 14/11/2026, em `data/note_embeddings_masked/`. Até antes do teste, da raiz do projeto:

```bash
nohup setsid .venv/bin/python scripts/run_notebook.py --stop-at "#### 3.2.2 Avaliação única no teste" > logs/mascaramento.out 2>&1 &
```

Teste da hipótese da QP1 (5.11): só as seções 2.1 e 2.2 e a célula do *bootstrap*, que lê do disco as predições gravadas do teste, sem refazer a avaliação no teste; levou 16 min 41 s de CPU em 14/11/2026, da raiz do projeto:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.4 Teste da hipótese da QP1" --stop-at "### 3.3" > logs/bootstrap.out 2>&1
```

Explicabilidade e casos da QP2 (5.12, parte 1): seções 2.1 a 2.3 (dados e representações lidas do disco) e a 3.3, sem a busca, os retreinos nem a avaliação no teste; grava no caderno a saída da 3.3 (só agregados e gráficos) e, fora do Git, `data/runs/explicabilidade/` e `data/qp2/`; levou 5 min 41 s sem GPU em 14/11/2026, da raiz do projeto:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.2 Explicabilidade e casos da QP2" --with-data --save-outputs --stop-at "### 3.4" > logs/explicabilidade.out 2>&1
```

Curvas, calibração e análise de sensibilidade com Δt ≤ 24 h (5.12, parte 2): seções 2.1 a 2.3 (o Δt vem da coorte) e as células novas da 3.2, sem a busca, os retreinos nem a avaliação no teste; grava no caderno a saída dessas células e, fora do Git, `data/runs/sensibilidade/`; levou 15 min 13 s sem GPU em 15/11/2026 (11 min no *bootstrap*), da raiz do projeto:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.5 Curvas precisão-sensibilidade" --with-data --save-outputs --stop-at "### 3.3" > logs/curvas_sensibilidade.out 2>&1
```

Classificação por regras da QP2 (5.12, parte 3; substitui a leitura humana, DV-02): seções 2.1 a 2.3 e a célula da 3.3, sem a busca, os retreinos nem a avaliação no teste; o texto das notas fica só na memória e nunca é impresso; grava no caderno só contagens e, fora do Git, `data/qp2/ficha_qp2_regras.csv`; levou 4 min 11 s sem GPU (35 s na célula, pico de 5,5 GiB) em 15/11/2026, da raiz do projeto. O dicionário (`catalogs/qp2_rules.csv`) não muda depois de qualquer contagem:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.8 Classificação por regras da QP2" --with-data --save-outputs --stop-at "#### 3.3.9 Modelo com ajuste fino" > logs/qp2_regras.out 2>&1
```

Resumo dos resultados (3.4): só as seções 2.1 e 2.2 e a 3.4, que lê os arquivos gravados e confere o SHA-256, inclusive o do teste e o do relato das variantes A e B1 do ajuste fino (`*_test_sha256.txt` e `*_bootstrap_sha256.txt`); sem `--stop-at`, vai até o fim do caderno. Grava em `figuras/` as quatro figuras do resumo do README. Mostra medidas do teste: cada execução é um uso do teste, registrado na Operação §18. Executado em 21/11/2026 com o ajuste fino (log `logs/resumo_ft.out`, 21º uso do teste): 10 s, sem GPU:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "### 3.4" --save-outputs > logs/resumo.out 2>&1
```

Modelo com ajuste fino do ClinicalBERT (análise exploratória, Planejamento §14, A-130 e A-131), da raiz do projeto. A medição já foi feita em 15/11/2026 e está gravada em `data/finetune/timing.json` (t̄_ft = 0,0569 s por bloco, lote de 8, T_ft ≈ 58,1 h, sem a contingência de 4 blocos); rodar de novo só relê o arquivo. O comando abaixo levou 4 min 15 s, com cerca de 1 min de GPU:

```bash
.venv/bin/python scripts/run_notebook.py --from "#### 3.3.9 Modelo com ajuste fino" --with-data --save-outputs --stop-at "#### 3.3.10 Ajustes finos e representações" > logs/finetune_timing.out 2>&1
```

Execução dos seis ajustes, das representações fora da dobra, da busca, do limiar e do retreino, em segundo plano. Só treina com `FINETUNE=1`; sem a variável, as células só leem do disco. Leva cerca de 58 h de GPU (ajustes e representações) e depois 7 a 8 h de CPU (busca), cerca de 66 h no total. A máquina fica ocupada nesse período, e a GPU fica cheia (pico de cerca de 2,3 GiB no treino). O mesmo comando retoma: pula os ajustes concluídos, volta do último ponto de restauração (a cada 2.000 passos) e da primeira parte de representações ou combinação da busca que falta. O andamento fica em `logs/finetune.log` (ajustes e representações) e `logs/search_finetune.log` (busca). O disco precisa de cerca de 7 GiB livres. Para antes da avaliação no teste:

```bash
FINETUNE=1 nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 3.3.9 Modelo com ajuste fino" --with-data --save-outputs --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/finetune.out 2>&1 &
```

Variante B1 do ajuste fino, "nota de risco" (FBERTM de QIN et al., 2021; A-147 e A-148): os seis ajustes refeitos com as mesmas regras, agora guardando a camada de classificação, o escore do texto por paciente, a busca, o limiar e o retreino. Só treina com `FINETUNE_B1=1` e grava em `data/finetune_b1/` e `data/runs/finetune_b1/`; os arquivos da variante A (e a cópia congelada em `data/runs/finetune/aprovado_18-11/`) não são tocados. Roda **a partir de outra cópia de trabalho** (`../sepsis-prediction-b1`, `git worktree` sem branch, com `data` e `logs` como atalhos para os desta pasta), para deixar o caderno e o branch deste checkout livres. Estimativa: cerca de 59 h de GPU (54 h de treino e 5 h de representações, como na variante A) mais cerca de 10 min de CPU (dados e busca, medidos no ensaio de 18/11/2026); pico de 5,8 GiB de memória na parte da CPU, mais a do CUDA; cerca de 3 GiB de disco no fim, até 7 GiB no pico. O andamento fica em `logs/finetune_b1.log` e `logs/search_finetune_b1.log`. **Trava de prazo (A-148):** o `timeout` encerra o processo em 23/11/2026, às 12h00, e a célula recusa começar ou continuar depois disso; só com `data/runs/finetune_b1/b1_done.json` a B1 conta como terminada. O mesmo comando retoma de onde parou. Da raiz da cópia de trabalho:

```bash
FINETUNE_B1=1 nohup setsid timeout --signal=INT --kill-after=120 $(( $(date -d '2026-11-23 12:00' +%s) - $(date +%s) )) ../sepsis-prediction/.venv/bin/python scripts/run_notebook.py --from "#### 3.3.13 Variante B1" --with-data --save-outputs --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/finetune_b1.out 2>&1 &
```

Teste único das variantes A e B1 do ajuste fino e relato do δ_ft (5.13, parte final; A-147, A-148 e A-156), só depois da conferência e do congelamento das duas variantes (`data/runs/finetune/aprovado_18-11/` e `data/runs/finetune_b1/aprovado_21-11/`). Uma só execução, e um só uso do teste (Operação §18), em dois trechos (`--from` e `--stop-at` repetidos): as cinco células da estatística descritiva da 3.2 (com a regra do complemento na de pacientes sem nota) e, do modelo com ajuste fino até antes da 3.4, as células das variantes A e B1 (sem `FINETUNE=1` e `FINETUNE_B1=1`, só leem do disco e conferem: o ClinicalBERT não treina, e o XGBoost é refeito só para conferir que sai idêntico ao gravado, sem regravar), o diagnóstico, a avaliação única no teste das duas variantes e o relato com o *bootstrap* de 4 modelos. Lê do disco as representações, as camadas e os modelos; não regrava as predições se elas já existirem (A-129). Grava no caderno a saída desses trechos e, fora do Git, as predições e as medidas do teste em `data/runs/finetune/` e `data/runs/finetune_b1/` (com o SHA-256 em `ft_test_sha256.txt` e `b1_test_sha256.txt`, e o do relato em `ft_bootstrap_sha256.txt` e `b1_bootstrap_sha256.txt`, gravados uma vez só pelo `save_boot_once`; os de 21/11/2026 foram gravados à mão, depois de conferidos contra a saída gravada); regrava `data/apresentacao/` (guarde antes uma cópia em `data/backups/<data-hora>/`). Executado em 21/11/2026 (log `logs/finetune_teste.out`, 19º uso do teste): 18 min 58 s sem GPU, 9,1 min no *bootstrap*; pico de 7,7 GiB do processo, memória disponível sempre acima de 6,2 GiB; saídas gravadas em 15 células. Não rode de novo sem motivo: cada execução é mais um uso do teste, e as predições não são regravadas. Da raiz do projeto (ou de um `git worktree` com `data` e `logs` como atalhos para os do checkout principal, usando `../sepsis-prediction/.venv/bin/python`):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.3 Estatística descritiva da coorte" --stop-at "#### 3.2.4 Teste da hipótese da QP1" --from "#### 3.3.9 Modelo com ajuste fino" --stop-at "### 3.4" --with-data --save-outputs > logs/finetune_teste.out 2>&1
```

Execução normal do caderno inteiro, sem GPU, até antes da avaliação no teste do modelo com ajuste fino, de uma só vez, da raiz do projeto. Grava as contagens do modo de apresentação em `data/apresentacao/` (só agregados) e regrava `data/runs/` e `data/qp2/` com o mesmo conteúdo (guarde antes uma cópia em `data/backups/<data-hora>/`). Refaz a predição do teste só para conferir, sem regravar (A-129): é um uso do teste, registrado na Operação §18. Testada em 18/11/2026 (5.14, parte 1, log `logs/branch_normal.out`): 2 h 8 min, com a variante B1 treinando ao mesmo tempo, que dobra o tempo das células pesadas; memória disponível sempre acima de 2,6 GiB. Na execução final (5.14, parte 2), o log precisa ser `logs/execucao_final.out`, de onde o modo de apresentação lê os registros das conferências. O comando também grava no caderno as saídas de todas as células (só agregados e gráficos), salvo as do ajuste fino, que ficam como estão (`--no-save-from`): elas foram gravadas pelo teste único de 21/11/2026, comando abaixo. O `--from "## 1. Dependências"` só existe porque o `--save-outputs` exige `--from`: as células que rodam são as mesmas da execução sem ele. Executada em 19/11/2026 (log `logs/execucao_final.out`): 1 h 56 min, com a variante B1 treinando ao mesmo tempo; memória disponível sempre acima de 3,5 GiB; saídas gravadas em 67 células:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs --no-save-from "#### 3.3.9 Modelo com ajuste fino" --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/execucao_final.out 2>&1
```

Execução completa do caderno inteiro, de uma só vez, até o fim (3.4), com as saídas gravadas em todas as células, sem GPU, da raiz do projeto. Prova da ordem de execução (Apresentação e Empacotamento, §29). Inclui o teste único do ajuste fino e o relato, que só conferem: as predições, as medidas do teste e as tabelas do relato não são regravadas (A-129); é um uso do teste, registrado na Operação §18. Regrava `data/runs/`, `data/qp2/` e `data/apresentacao/` com o mesmo conteúdo (guarde antes uma cópia em `data/backups/<data-hora>/`). Num `git worktree`, `data`, `logs`, `.venv` e `sql/mimic-code` precisam ser atalhos para os do checkout principal. Executada de novo em 21/11/2026, depois das correções da revisão 7.13 (23º uso do teste): 1 h 27 min 21 s, sem nada mais rodando na máquina; pico de 7,8 GiB do processo; saídas gravadas em 85 células. Última execução em 03/12/2026, depois da correção da regra do < 10 na QP2 (issue 68; log `logs/execucao_final.out`, lido pelo modo de apresentação; 25º uso do teste), de um `git worktree`: 1 h 30 min 35 s, sem nada mais rodando na máquina; cerca de 5,9 GiB do processo (medido a cada 20 s); saídas gravadas em 85 células (*commit* dos resultados `e08b565`). Executada de novo em 06/12/2026, com os escores clínicos da 3.2.8 (log `logs/execucao_final.out`; 27º uso do teste), de um `git worktree`: 1 h 35 min 10 s, sem nada mais pesado rodando; pico de 7,5 GiB do processo; 109 conferências "ok"; saídas gravadas em 89 células. Executada de novo em 07/12/2026, na execução final da Fase B, com o SHAP por palavra e as figuras do resumo (log `logs/execucao_final.out`; 35º uso do teste), de um `git worktree`: 1 h 46 min 27 s, sem nada mais pesado rodando; 124 conferências "ok"; saídas gravadas em 97 células:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs > logs/execucao_final.out 2>&1
```

Estatística descritiva da coorte (5.14, parte 3; Planejamento §14): seções 2.1 a 2.3 e as cinco células do bloco "Estatística descritiva da coorte" da 3.2 (Tabela 1, ausentes, horizonte, pacientes sem nota e ausências no qSOFA), sem a busca, os retreinos nem a avaliação no teste. Olha o conjunto de teste, sem predição: cada execução é um uso do teste, registrado na Operação §18. Grava no caderno só agregados (regra do < 10 já aplicada) e as tabelas em `data/apresentacao/`; regrava `divisao.csv` e `fluxograma.csv` com o mesmo conteúdo (guarde antes uma cópia em `data/backups/<data-hora>/`). As células não podem usar nomes definidos só na 2.4 (`PILOT`, `RUN_DIR`), que o `--with-data` pula. Levou 6 min 8 s sem GPU em 20/11/2026 (menor memória disponível: 4,4 GiB, com a B1 treinando), da raiz do projeto:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.3 Estatística descritiva da coorte" --with-data --save-outputs --stop-at "#### 3.2.4 Teste da hipótese da QP1" > logs/descritiva.out 2>&1
```

Modo de apresentação (A-133; Apresentação e Empacotamento, §32), sem banco, sem GPU e sem internet: o caderno inteiro, lendo tudo do disco, sem refazer a predição do teste. No DataSpell, `PRESENTATION = True` na 2.1. Por script, da raiz do projeto; `CHECKS_LOG` (caminho relativo à raiz) aponta para o log da execução normal e, sem ele, vale `logs/execucao_final.out`. Testado em 18/11/2026 com o log da execução acima: 13 s, 78 células, nenhuma acima de 3 s, 25 registros de conferência lidos do log e 6 conferências de SHA-256 ao vivo; em 20/11/2026, com as células da estatística descritiva e o log `logs/execucao_final.out`: 17 s, 84 células, uma acima de 3 s (4 s, com a B1 treinando); em 21/11/2026, depois do teste único do ajuste fino: 16 s, 85 células, uma acima de 3 s (4 s, nas bibliotecas), sem "SEM REGISTRO", com as medidas do teste e do relato das variantes A e B1 lidas do disco e o SHA-256 conferido ao vivo (20º uso do teste); de novo em 21/11/2026, depois das correções da 7.13, com os gráficos agregados da dependência do SHAP lidos de `dependencia_faixas_*.csv`: 18 s, 85 células, uma acima de 3 s (5 s, nas bibliotecas), sem "SEM REGISTRO" (24º uso do teste); em 03/12/2026, depois da correção da QP2: 15 s, 85 células, nenhuma acima de 3 s, sem "SEM REGISTRO" (26º uso do teste); em 07/12/2026, depois da execução final da Fase B: 29 s, 97 células, três acima de 3 s (7 s, 5 s e 4 s), sem "SEM REGISTRO" (36º uso do teste):

```bash
CUDA_VISIBLE_DEVICES="" PRESENTATION=1 CHECKS_LOG=logs/execucao_final.out .venv/bin/python scripts/run_notebook.py --from "### 2.3" --with-data > logs/apresentacao.out 2>&1
```

SHAP por palavra na nota decisiva (FB3.5 a FB3.7; A-182 a A-186), da raiz do projeto (ou de um `git worktree` com `data`, `logs`, `.venv` e `sql/mimic-code` como atalhos). Medição do tempo e comparação extra no treino (3.3.16), gravadas em `data/shap_palavras/medicao.json` e `comparacao_extra.json`; rodar de novo só relê os arquivos. Levaram 28 min e 16 min de máquina em 06/12/2026:

```bash
.venv/bin/python scripts/run_notebook.py --from "#### 3.3.16 SHAP por palavra" --with-data --save-outputs --stop-at "#### 3.3.17 SHAP por palavra" > logs/shap_medicao.out 2>&1
```

Execução no teste (3.3.17), em segundo plano: só roda o SHAP com `SHAP_TEST=1`, grava cada paciente em `data/shap_palavras/teste/` e retoma do primeiro que falta; sem a variável, só confere o que foi gravado. Lê o teste: cada execução é um uso, registrado na Operação §18. Guarde antes uma cópia de `data/apresentacao/` em `data/backups/<data-hora>/`. Executada uma vez, de 06/12/2026, 18h30, a 07/12/2026, 02h17: 7 h 46 min, 7,6 h de GPU (log `logs/shap_teste.out`; andamento em `logs/shap_palavras.log`):

```bash
SHAP_TEST=1 nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 3.3.17 SHAP por palavra no teste" --with-data --save-outputs --stop-at "### 3.4" > logs/shap_teste.out 2>&1 &
```

Tabela, gráfico e ficha local (3.3.18) e categoria da nota decisiva por direção (3.3.19, análise descritiva depois dos resultados, decisão da autora em 07/12/2026): leem só o que a 3.3.17 gravou, sem GPU; grava a tabela em `data/apresentacao/` e a ficha local em `data/shap_palavras/ficha_shap.csv` e `ficha_shap.html` (fora do Git, só para a autora: não abrir com assistente de IA, A-166). É um uso do teste. Levou 3 min 43 s em 07/12/2026 (a 3.3.19 sozinha, com `--from "#### 3.3.19 SHAP por palavra"`, 3 min 45 s):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.18 SHAP por palavra" --with-data --save-outputs --stop-at "### 3.4" > logs/shap_tabela.out 2>&1
```

Conferência de que uma mudança no caderno só mexeu em texto (7.3): compara com a `origin/dev` (ou outra referência dada; o padrão do script é a `origin/master`) a árvore de sintaxe do código, as saídas e a ordem das células, sem executar o caderno (segundos), da raiz do projeto:

```bash
python3 scripts/check_text_only.py origin/dev
```

Construir o `mimiciii_derived`: comandos e commit do mimic-code no `README.md` (leva cerca de 75 min; rodar uma vez, fora do notebook).

Testes: rodam dentro do caderno, a cada execução (reiniciar o kernel e executar todas as células): a função `check` interrompe a execução se alguma regra falhar. Os casos inventados ficam nas células de funções de apoio (seção 2.2). Os testes de vazamento (§13, A-124) ficam na célula seguinte à etapa que conferem, com o nome `vazamento (n)`: regras 1 a 4 até a 2.3.16; as regras 5 a 7 dentro da validação cruzada (3.1) e depois da busca e do limiar (3.2); na 3.3, a regra 5 nas matrizes do teste e as regras 6 e 7 como "nenhum ajuste" e "arquivos do teste iguais ao SHA-256". A célula da avaliação única no teste não regrava as predições: se elas existem, só confere que são idênticas (A-129). As seções 2.1 a 2.3 levam cerca de 3 min, com pico de memória de cerca de 5 GiB, quando as representações das notas já estão em `data/note_embeddings/`; sem elas, a seção 2.3.15 as calcula, o que leva cerca de 3 h 50 min na GPU. Não há lint. **Não invente comandos.** Quando algo mudar, atualize esta seção.

## Git

- O fluxo de branches (`feature/<assunto>` a partir da `dev`, PR para a `dev`) e as regras de gravação estão no `CLAUDE.md` da pasta principal.
- Não troque a licença nem acrescente dependência com licença incompatível sem avisar.
