# sepsis-prediction

Código do Projeto de Aplicação (disciplina de aprendizado de máquina em saúde): predição de **sepse de início hospitalar (HOS)** no MIMIC-III, comparando XGBoost só com dados estruturados × XGBoost com dados estruturados + notas clínicas (ClinicalBERT). Entrega final: **27/11/2026**.

Este repositório guarda só o código e o notebook. Os documentos do estudo (Definição, Planejamento, Operação, decisões D1–D8, TAREFAS.md) ficam no repositório irmão `../sepsis-prediction-docs`. **Em caso de dúvida sobre o que o estudo manda fazer, leia lá antes de decidir**; não invente critérios de coorte, rótulo ou métrica.

## Estrutura (alvo, tarefa 5.1)

- Um **único notebook** com as partes descritas em `../sepsis-prediction-docs/general-docs/5 - Apresentação e Empacotamento do Estudo.md`.
- `src/`: funções longas, importadas pelo notebook.
- `sql/`: consultas PostgreSQL (coorte, rótulo, features).
- `data/`: dados e representações do ClinicalBERT salvas em disco. **Fora do Git.**
- `requirements.txt`: versões fixadas das bibliotecas.

Já existem `notebooks/estudo.ipynb` (as 9 partes; com código nas seções 2 a 4: configuração, conferência do `mimiciii_derived` e coorte), `src/db.py` (conexão com o banco), `sql/cohort.sql` (critérios 1 a 4 da coorte) e `NOTAS_IMPLEMENTACAO.md` (divergências e detalhes entre o plano e o código). `data/` é criada localmente e ignorada pelo Git. Os scripts do mimic-code ficam numa cópia local em `sql/mimic-code/`, também ignorada; o commit usado está no `README.md`.

## Regras que não podem ser quebradas

- **Nunca leia, imprima ou cole linhas do MIMIC-III** (nem em saída de célula, log ou resposta). Trabalhe com agregados, contagens e esquemas. O termo de uso dos dados proíbe compartilhá-los; saídas de notebook também vão para o Git.
- Nunca versione `data/`, `.env`, credenciais do banco ou notebooks com saída contendo dados de pacientes (limpar saídas antes do commit).
- O núcleo do estudo nunca sai do escopo: coorte, rótulo, XGBoost estruturado × combinado, AUPRC com bootstrap pareado. Se o tempo apertar, a ordem de corte é: sensibilidade Δt ≤ 24 h → regressão logística/qSOFA → leitura de casos da QP2 → SHAP (decisão 0.2 em `TAREFAS.md`).
- Defina o rótulo e a coorte **antes** de olhar resultados dos modelos; qualquer desvio do plano vai para a Operação do Estudo, não é corrigido em silêncio.
- Reprodutibilidade: seeds fixas, versões em `requirements.txt`, nada de caminhos absolutos no código.

## Stack e ambiente

- Python em ambiente virtual (DataSpell/PyCharm). Instalar **só as bibliotecas da etapa**: pandas, numpy, scikit-learn, xgboost, matplotlib, conector PostgreSQL; `torch` e `transformers` só na etapa 5.7; `shap` só na 5.12.
- Banco: PostgreSQL local com MIMIC-III e conceitos do mimic-code em `mimiciii_derived` (decisão D8). Confira se o schema já existe antes de construí-lo.
- **Sem GPU.** O ClinicalBERT sobre ~593 milhões de caracteres de notas pode ser inviável: teste numa amostra pequena, estime o tempo, e salve as representações em `data/` para não recalcular.

## Convenções

- Código e nomes de variáveis/funções em inglês; texto de notebook, comentários explicativos e documentação em **português (pt-BR)**.
- Notebook comentado célula a célula, com cada decisão justificada no texto (tarefa 7.2). Lógica longa vai para `src/`, não para células gigantes.
- Métrica principal: **AUPRC**; comparação por bootstrap pareado da diferença, α = 0,05, bicaudal. Siga o TRIPOD+AI no relato.
- Datas no formato dd/mm/aaaa.

## Comandos

Criar o ambiente virtual e instalar as bibliotecas (Python 3.14; o `.venv` fica na raiz e é ignorado pelo Git):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Abrir o notebook: no DataSpell, configure o interpretador do projeto como `.venv/bin/python` (Settings > Python Interpreter) e abra `notebooks/estudo.ipynb`, selecionando esse mesmo interpretador como kernel. Antes de qualquer entrega, reinicie o kernel e execute todas as células em ordem.

`requirements.txt` guarda as versões fixadas (`pip freeze`). Para o XGBoost usa-se `xgboost-cpu` (sem GPU); `import xgboost` continua igual. `torch` e `transformers` entram na etapa 5.7 e `shap` na 5.12: ao instalá-los, refaça o `pip freeze > requirements.txt`.

Construir o `mimiciii_derived`: comandos e commit do mimic-code no `README.md` (leva cerca de 75 min; rodar uma vez, fora do notebook).

Ainda não há lint nem testes. **Não invente comandos.** Quando esses itens forem adicionados, atualize esta seção.

## Regras de trabalho (obrigatórias)

### Git
- **Nunca** inclua links de sessão ou de chat do claude.ai em commits, PRs, issues, comentários ou documentos (inclui o trailer `Claude-Session`).
- Só grave no Git (commit, push, PR) depois que a Barbara disser **"Pode gravar"**. A permissão vale para o pedido atual, não para os seguintes. Editar arquivos é permitido sem isso.
- Trabalhe sempre num **branch próprio** (a partir da `master`, nome legível: `feature/coorte`, `feature/rotulo-sepse`); nunca faça commit direto na `master` nem aprove ou mescle PR.
- Commits **pequenos e frequentes**, um assunto por commit; nunca misture assuntos diferentes. Mensagem em português, no imperativo, dizendo claramente o que mudou.
- Use Issues do GitHub para etapas e bugs; cada branch deve estar ligado a uma issue (as etapas 5.x de `TAREFAS.md` são bons candidatos).
- Repositório **privado**; não troque a licença nem adicione dependências com licença incompatível sem avisar.

### Congelamento
Depois que Definição e Planejamento forem congelados em v1.0 (tarefa 5.9), não altere coorte, rótulo, features nem plano de análise. Mudança necessária é um **desvio**, registrado na Operação do Estudo (em `../sepsis-prediction-docs`), com data e motivo.

### Aprendizado primeiro
A Barbara está aprendendo com o projeto. Antes de escrever código, explique em poucas linhas o que será feito e por quê, e explique cada conceito novo (SQL, XGBoost, bootstrap, ClinicalBERT...) antes de propor uma decisão. Escreva em passos pequenos; depois de cada passo, resuma o que foi feito e espere o aval antes de seguir.
