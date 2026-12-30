# sepsis-prediction

Código do Projeto de Aplicação: predição de sepse de início hospitalar (HOS) no MIMIC-III, comparando um XGBoost só com dados estruturados e um XGBoost com dados estruturados e notas clínicas (ClinicalBERT). Repositório público desde 04/12/2026; a versão entregue tem a tag `entrega-04-12-2026`.

As regras gerais (quem é a Barbara, papéis, dados, Git, texto público) estão no `CLAUDE.md` da pasta principal do projeto, a pasta que contém este repositório, o de documentação e `copias/`. Este arquivo traz só o que é deste repositório. Os documentos do estudo (Definição, Planejamento, Operação, Análise, Apêndices, TAREFAS) ficam no repositório `sepsis-prediction-docs`, nessa mesma pasta principal. Em dúvida sobre o que o estudo manda fazer, leia lá antes de decidir; não invente critério de coorte, rótulo ou métrica.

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

Rode sempre da raiz do repositório. Antes de qualquer execução:

- Só execute quando a tarefa pedir. Todo comando marcado como uso do teste vai para a Operação §18.
- Comando que regrava arquivos de `data/`: cópia antes em `data/backups/<data-hora>/`.
- Uma execução pesada por vez. Numa cópia de trabalho, `.venv`, `data`, `logs` e `sql/mimic-code` precisam ser atalhos para os do checkout principal.
- O tempo, a memória e o resultado de cada execução já feita estão na Operação §18 e no `NOTAS_IMPLEMENTACAO.md`. Não os registre aqui.

### Ambiente

Criar o ambiente e instalar as bibliotecas:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Execuções que valem hoje

Prova de que uma mudança no caderno só mexeu em texto, sem executar nada (segundos). Compara o código, as saídas e a ordem das células com a referência dada:

```bash
python3 scripts/check_text_only.py origin/dev
```

Caderno inteiro, com as saídas gravadas em todas as células, sem GPU (cerca de 1 h 45 min; pico perto de 8 GiB). É um uso do teste. Regrava `data/runs/`, `data/qp2/` e `data/apresentacao/`; as predições e as medidas do teste só são conferidas (A-129):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs > logs/execucao_final.out 2>&1
```

Modo de apresentação: o caderno inteiro lendo tudo do disco, sem banco, GPU nem internet (cerca de 30 s). É um uso do teste. No DataSpell, `PRESENTATION = True` na 2.1. O `CHECKS_LOG` aponta para o log da execução completa:

```bash
CUDA_VISIBLE_DEVICES="" PRESENTATION=1 CHECKS_LOG=logs/execucao_final.out .venv/bin/python scripts/run_notebook.py --from "### 2.3" --with-data > logs/apresentacao.out 2>&1
```

Resumo dos resultados (3.4) e as figuras do README (segundos). É um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "### 3.4" --stop-at "### 3.5" --save-outputs > logs/resumo.out 2>&1
```

### Análises da revisão do artigo

Só as funções de apoio e os casos inventados, sem dados de paciente (cerca de 15 s):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --stop-at "### 2.3" > logs/testes.out 2>&1
```

Contagens da 3.5.1 (cerca de 4 min). Não é um uso do teste: pula a divisão treino/teste, os modelos e as predições. Lê o banco e o texto das notas, grava `data/runs/fase_c/contagens/` uma única vez e depois só confere. O `--stop-at "#### 3.5.2"` impede que ela siga para as contas que leem o teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 2.3.1 " --stop-at "#### 2.3.8" --from "#### 2.3.12 Notas" --stop-at "##### 2.3.12.1" --from "### 3.5" --stop-at "#### 3.5.2" --save-outputs > logs/fc4a_contagens.out 2>&1
```

Contas da 3.5.2 com o que já está gravado (cerca de 10 min). É um uso do teste. Lê o banco para refazer os escores e o rótulo; não treina nada, pula a 2.3.8 e a 2.3.10, que regravam `data/apresentacao/`, grava `data/runs/fase_c/contas/` uma única vez e depois só confere:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 2.3.1 " --stop-at "#### 2.3.8" --from "#### 2.3.9 Pior valor" --stop-at "##### 2.3.9.1" --from "#### 3.5.2" --stop-at "#### 3.5.3" --save-outputs > logs/fc4b_contas.out 2>&1
```

Treino dos seis modelos da 3.5.3, só na CPU (horas; andamento em `logs/fc4c_busca.log`). Não é um uso do teste: para antes da 3.5.3.6. Grava `data/runs/fase_c/modelos/` e retoma da combinação que falta:

```bash
CUDA_VISIBLE_DEVICES="" nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 2.3.1 " --stop-at "#### 2.3.8" --from "#### 2.3.9 Pior valor" --stop-at "#### 2.3.10" --from "#### 2.3.12 Notas" --stop-at "##### 2.3.12.1" --from "#### 3.5.3" --stop-at "##### 3.5.3.6" --save-outputs > logs/fc4c_treino.out 2>&1 &
```

Leitura única do teste pelos seis modelos e comparações. É um uso do teste. Relê a busca do disco, refaz os retreinos para conferir, e só faz a primeira leitura com `REVIEW_TEST=1`. Grava `data/runs/fase_c/teste/` uma única vez e depois só confere:

```bash
REVIEW_TEST=1 CUDA_VISIBLE_DEVICES="" nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 2.3.1 " --stop-at "#### 2.3.8" --from "#### 2.3.9 Pior valor" --stop-at "#### 2.3.10" --from "#### 2.3.12 Notas" --stop-at "##### 2.3.12.1" --from "#### 3.5.3" --save-outputs > logs/fc4c_teste.out 2>&1 &
```

Modo de apresentação só da 3.5.1 (cerca de 15 s). Não é um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" PRESENTATION=1 .venv/bin/python scripts/run_notebook.py --from "### 3.5" --stop-at "#### 3.5.2" > logs/apresentacao_351.out 2>&1
```

### Partes do caderno

Execução-piloto, só com o treino (`PILOT = True` na 2.4; cerca de 8 min):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --stop-at "### 3.4" > logs/pilot.out 2>&1
```

Representações das notas com o ClinicalBERT (cerca de 3 h 50 min de GPU). Retoma da primeira parte que falta:

```bash
nohup setsid .venv/bin/python scripts/run_notebook.py --stop-at "#### 2.3.16" > logs/run_notebook.out 2>&1 &
```

Busca, retreinos e mascaramento, até antes do teste (cerca de 3 h 25 min de CPU na busca e 3 h 33 min de GPU nas representações mascaradas). Retoma de onde parou:

```bash
nohup setsid .venv/bin/python scripts/run_notebook.py --stop-at "#### 3.2.2 Avaliação única no teste" > logs/mascaramento.out 2>&1 &
```

Estatística descritiva da coorte (cerca de 6 min). É um uso do teste. As células não podem usar nomes definidos só na 2.4 (`PILOT`, `RUN_DIR`), que o `--with-data` pula:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.3 Estatística descritiva da coorte" --with-data --save-outputs --stop-at "#### 3.2.4 Teste da hipótese da QP1" > logs/descritiva.out 2>&1
```

Teste da hipótese da QP1, sobre as predições gravadas (cerca de 17 min). É um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.4 Teste da hipótese da QP1" --stop-at "### 3.3" > logs/bootstrap.out 2>&1
```

Curvas, calibração e sensibilidade com Δt ≤ 24 h (cerca de 15 min). É um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.5 Curvas precisão-sensibilidade" --with-data --save-outputs --stop-at "### 3.3" > logs/curvas_sensibilidade.out 2>&1
```

Explicabilidade e casos da QP2 (cerca de 6 min). É um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.2 Explicabilidade e casos da QP2" --with-data --save-outputs --stop-at "### 3.4" > logs/explicabilidade.out 2>&1
```

Classificação por regras da QP2 (cerca de 4 min). É um uso do teste. O dicionário `catalogs/qp2_rules.csv` não muda depois de qualquer contagem:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.8 Classificação por regras da QP2" --with-data --save-outputs --stop-at "#### 3.3.9 Modelo com ajuste fino" > logs/qp2_regras.out 2>&1
```

Caderno até antes do teste do ajuste fino, sem gravar as saídas do ajuste fino (cerca de 2 h). É um uso do teste:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "## 1. Dependências" --save-outputs --no-save-from "#### 3.3.9 Modelo com ajuste fino" --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/execucao_final.out 2>&1
```

### Ajuste fino do ClinicalBERT (exploratório)

As duas variantes já terminaram e estão congeladas em `data/runs/finetune/aprovado_18-11/` e `data/runs/finetune_b1/aprovado_21-11/`. Os comandos ficam como registro de como foram feitas. Sem `FINETUNE=1` e `FINETUNE_B1=1`, as células só leem do disco.

Medição do tempo (cerca de 4 min; de novo, só relê o arquivo gravado):

```bash
.venv/bin/python scripts/run_notebook.py --from "#### 3.3.9 Modelo com ajuste fino" --with-data --save-outputs --stop-at "#### 3.3.10 Ajustes finos e representações" > logs/finetune_timing.out 2>&1
```

Variante A: seis ajustes, representações, busca e retreino (cerca de 60 h). Retoma do último ponto de restauração:

```bash
FINETUNE=1 nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 3.3.9 Modelo com ajuste fino" --with-data --save-outputs --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/finetune.out 2>&1 &
```

Variante B1 (cerca de 59 h), a partir de outra cópia de trabalho. A trava de 23/11/2026 (A-148) já passou: do jeito que está, o comando não roda de novo:

```bash
FINETUNE_B1=1 nohup setsid timeout --signal=INT --kill-after=120 $(( $(date -d '2026-11-23 12:00' +%s) - $(date +%s) )) ../sepsis-prediction/.venv/bin/python scripts/run_notebook.py --from "#### 3.3.13 Variante B1" --with-data --save-outputs --stop-at "#### 3.3.14 Avaliação única no teste do modelo com ajuste fino" > logs/finetune_b1.out 2>&1 &
```

Avaliação única das duas variantes no teste e relato (cerca de 19 min). É um uso do teste. Não rode de novo sem motivo:

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.2.3 Estatística descritiva da coorte" --stop-at "#### 3.2.4 Teste da hipótese da QP1" --from "#### 3.3.9 Modelo com ajuste fino" --stop-at "### 3.4" --with-data --save-outputs > logs/finetune_teste.out 2>&1
```

### SHAP por palavra na nota decisiva

Medição do tempo e comparação extra, só no treino (cerca de 45 min na primeira vez; de novo, só relê):

```bash
.venv/bin/python scripts/run_notebook.py --from "#### 3.3.16 SHAP por palavra" --with-data --save-outputs --stop-at "#### 3.3.17 SHAP por palavra" > logs/shap_medicao.out 2>&1
```

Execução no teste (7 h 46 min). É um uso do teste. Só calcula com `SHAP_TEST=1`; sem a variável, confere o que foi gravado. Retoma do primeiro paciente que falta:

```bash
SHAP_TEST=1 nohup setsid .venv/bin/python scripts/run_notebook.py --from "#### 3.3.17 SHAP por palavra no teste" --with-data --save-outputs --stop-at "### 3.4" > logs/shap_teste.out 2>&1 &
```

Tabela, gráfico e ficha local (cerca de 4 min). É um uso do teste. A ficha `data/shap_palavras/ficha_shap.*` é só da autora: não abra com assistente de IA (A-166):

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/run_notebook.py --from "#### 3.3.18 SHAP por palavra" --with-data --save-outputs --stop-at "### 3.4" > logs/shap_tabela.out 2>&1
```

### Outros

- Abrir o caderno: no DataSpell, com `.venv/bin/python` como interpretador e kernel. Abrir com as saídas gravadas não executa nada.
- Bibliotecas: `requirements.txt` tem as versões fixadas. O XGBoost é o `xgboost-cpu`; `import xgboost` continua igual.
- Construir o `mimiciii_derived`: comandos e commit do mimic-code no `README.md` (cerca de 75 min, uma vez só, fora do caderno).

## Testes

- Rodam no próprio caderno, a cada execução: a função `check` interrompe tudo se uma regra falhar. Os casos inventados ficam nas funções de apoio (2.2).
- Os testes de vazamento (Planejamento §13, A-124) têm o nome `vazamento (n)` e ficam na célula seguinte à etapa que conferem.
- A célula da avaliação única não regrava as predições do teste: se elas existem, só confere que são idênticas (A-129).
- Não há lint. Não invente comandos. Quando um comando mudar, atualize esta seção.

## Git

- O fluxo de branches (`feature/<assunto>` a partir da `dev`, PR para a `dev`) e as regras de gravação estão no `CLAUDE.md` da pasta principal.
- Não troque a licença nem acrescente dependência com licença incompatível sem avisar.
