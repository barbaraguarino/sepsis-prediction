# Notas de implementação

Divergências e detalhes entre o Planejamento do Estudo e o código, com data, o quê e por quê.

## 29/10/2026: coorte (tarefa 5.4)

- **Cálculo da idade.** A idade é contada em anos completos entre `DOB` e `ADMITTIME` (`AGE()` do PostgreSQL), como diz a §11. O conceito `icustay_detail` do mimic-code calcula de outro jeito: subtrai só os anos de `DOB` e de `INTIME`, então quem ainda não fez aniversário naquele ano fica com um ano a mais. Por isso não se usou a tabela pronta. O efeito aparece só perto do limite de 18 anos.
- **Desempate da primeira passagem pela UTI.** Se duas passagens do mesmo paciente tiverem o mesmo `INTIME`, vale a de menor `ICUSTAY_ID`. A §11 não trata disso; o desempate só garante um resultado determinístico.
- **Critério 5 fora de `sql/cohort.sql`.** A exclusão por sepse iniciada na janela depende do rótulo e será aplicada na tarefa 5.5. A ordem dos critérios segue a §11, que manda aplicar esse critério por último.

## 29/10/2026: conceitos do mimic-code (tarefa 5.3)

- **Sem arquivo `.env`.** A §16 do Planejamento prevê as credenciais do banco num `.env`. O PostgreSQL local autentica pelo usuário do sistema operacional (conexão por socket), então não há credencial a guardar. `src/db.py` aceita outro banco pela variável de ambiente `MIMIC_DB_URL`; se um dia houver senha, ela vai nessa variável (ou num `.env`), nunca no código.
