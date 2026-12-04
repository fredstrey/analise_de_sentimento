# Análise de sentimento em comunidades brasileiras de tecnologia no Reddit

Projeto de iniciação científica. O objetivo é classificar o sentimento (**negativo / neutro / positivo**) de posts e
comentários de **r/brdev** e **r/datasciencebr** (2022–2026). Os rótulos de treino vêm da **OpenAI Decisions API**.
Com eles foram treinados modelos menores, avaliados contra **anotação humana** (gold sets).

**Resultado principal:** o BERTimbau large ajustado ([fredstrey/Bertimbau-sentiment](https://huggingface.co/fredstrey/Bertimbau-sentiment))
tem F1-macro de **0,778** na base de teste. Nos 237 textos anotados por pessoas, a acurácia é **0,650** e o kappa **0,405**.

---

## Estrutura

```
analise de sentimento/
├── scripts/                          # pipeline, numerado na ordem de execução
│   ├── comum.py                      # filtros e normalização de texto (usado por todo o pipeline)
│   ├── perguntas.py                  # pergunta (v2) enviada à Decisions API
│   ├── 1_baixar_comentarios.py       # comentários de nível 0 do r/brdev 2024-2026 (API do Arctic Shift)
│   ├── 2_montar_amostra.py           # limpeza + amostra de 50k estratificada por trimestre, sem os golds
│   ├── 3_rotular_decisions.py        # rotulação pela Decisions API (paralela, com retry e retomada)
│   ├── 4_separar_treino_teste.py     # treino 85% / teste 15%, estratificado por rótulo x comunidade
│   ├── 5_avaliar_golds.py            # monta os golds A e B (consenso + desempate) e avalia o BERTimbau v2
│   ├── 6_gerar_planilha_resultados.py  # junta todas as métricas em resultados/resultados_completos.xlsx
│   └── pipeline.sh                   # COMANDOS EXATOS usados, em ordem
├── notebooks/                        # executados no Google Colab (GPU T4), com as saídas
│   ├── 1_treino_modelos.ipynb        # TF-IDF + NB, BERTweet-PT (zero-shot e ajustado), BERTimbau large
│   └── 2_avaliacao_golds_modelos.ipynb  # todos os modelos no gold antigo
├── dados/
│   ├── brutos/                       # dumps do Arctic Shift (JSONL)                     — não versionado
│   ├── amostra/                      # amostra de 50k, rótulos da API, recusas, log, relatório — não versionado
│   ├── treino_teste/                 # treino.csv (42.496), teste.csv (7.499), relatório — normalizados e anonimizados
│   └── golds/                                                                          — não versionado
│       ├── anotacoes/                # planilhas originais dos anotadores (grupos A e B)
│       ├── gold_antigo_bruna_othon.xlsx  # 44 textos: Bruna, Othon e desempate do Frederico
│       ├── grupo_A_gold.xlsx         # 100 textos: Bruna, Othon, desempate e gold final
│       └── grupo_B_gold.xlsx         # 100 textos: Gabriela, Frederico, desempate e gold final
├── resultados/
│   ├── resultados_completos.xlsx     # todas as métricas e predições (abas Resumo, Desempates, ...)
│   └── avaliacao_golds/              # métricas e predições do BERTimbau v2 nos golds (CSV)
├── requirements.txt                  # scripts locais
├── requirements-notebook.txt         # notebooks (Colab)
├── .env.example                      # modelo do .env com a OPENAI_API_KEY
└── old/                              # v1 e arquivos auxiliares da v2 (ignorado pelo git)
```

## Como reproduzir

```powershell
pip install -r requirements.txt
copy .env.example .env               # e preencha a OPENAI_API_KEY
bash scripts/pipeline.sh             # ou rode os passos um a um
```

- Os passos 1 a 4 e 7 a 8 do `pipeline.sh` rodam localmente. Todos usam seed 42 e podem ser retomados.
- O treino roda no Colab: suba `dados/treino_teste/` para `MyDrive/analise_sentimento/dados_treino_v2/` e
  execute `notebooks/1_treino_modelos.ipynb`.
- Ao carregar os modelos salvos, use o tokenizer do **modelo base** do Hugging Face. O tokenizer salvo junto com
  o BERTweet ajustado tokeniza diferente do original.

---

## Metodologia

### 1. Dados
- **Fonte:** [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift), arquivo público do Reddit, de
  01/01/2022 a 11/11/2026. Foram lidos 463.601 comentários e 106.920 posts.
- **Lacuna do r/brdev:** o dump de comentários terminava em 12/2023. Os de 2024–2026 vieram da API do Arctic
  Shift, com as seguintes regras:
  - só comentários de nível 0;
  - 1 mês por trimestre (fev/mai/ago/nov);
  - dias sorteados, até ~1.700 comentários por mês.

  O download parou em 20.504 comentários porque o servidor ficou instável.
- **Filtros** (`comum.py`):
  - posts e comentários de nível 0 (resposta direta ao post);
  - sem removidos ou deletados, AutoModerator e conteúdo de moderação;
  - de 5 a 500 tokens;
  - sem duplicatas.
- **Normalização conservadora:**
  - links viram `[link]` e código vira `[código]`;
  - `u/usuario` vira `@usuario`;
  - citações são removidas;
  - repetições longas são reduzidas.

  Caixa, pontuação, emojis e gírias são preservados.

### 2. Amostra (`2_montar_amostra.py`)
- **Tamanho:** 50.000 textos, com a mesma meta por trimestre. Dentro de cada trimestre, posts e comentários
  seguem a proporção do conjunto elegível.
- **Comunidades:** o r/datasciencebr tem só 10.869 textos elegíveis e todos entraram. O r/brdev completa a
  amostra com 39.131, cerca de 1.975 por trimestre.
- **Golds excluídos:** os 232 ids dos gold sets ficam fora da amostra. Nada usado em avaliação entra no treino.

### 3. Rotulação (`3_rotular_decisions.py` + `perguntas.py`)
- **Configuração:** modelo `gpt-6-luna`, pergunta do tipo `choice` com 3 rótulos, só o texto (sem o post como
  contexto), 15 requisições paralelas e 3 tentativas com backoff.
- **Saída:** cada texto recebe o rótulo, a `confidence` e as três probabilidades.
- **Critério da pergunta v2:** vale o tom **explícito e predominante** do autor. Opinião, conselho, relato e
  pergunta sem emoção clara são neutro. A pergunta foi calibrada contra a anotação humana.
- **Resultado:** 49.995 textos rotulados e 5 recusas da API. A distribuição é **19% negativo / 73% neutro / 8%
  positivo**, estável por ano.

### 4. Treino e teste (`4_separar_treino_teste.py`)
- **Divisão:** 85% treino (42.496) e 15% teste (7.499), estratificados por rótulo × comunidade.
- **Sem ajustes na base:** não há filtro de confiança nem balanceamento.
- **Validação:** 10% do treino, usada para escolher a melhor época.
- **Anonimização dos arquivos publicados:** `texto`, `post_titulo` e `contexto` passam pela normalização e por
  `comum.anonimizar`. As substituições contadas no relatório foram:
  - 58 e-mails viram `[email]`;
  - 14 telefones viram `[telefone]`;
  - 1 CPF vira `[cpf]`;
  - 108 @menções de outras redes viram `@usuario`.

  A divisão é feita antes e não muda. Os modelos já publicados foram treinados antes dessa etapa, mas a
  diferença atinge só 91 dos 49.995 textos.

### 5. Modelos (`notebooks/1_treino_modelos.ipynb`)

| Modelo | Treino | F1-macro (teste) | Acurácia |
|---|---|---|---|
| TF-IDF + Naive Bayes | unigramas e bigramas, alpha 0,01 | 0,479 | 0,757 |
| BERTweet-PT zero-shot | nenhum (pysentimiento) | 0,626 | 0,754 |
| BERTweet-PT ajustado | 2 últimas camadas, 4 épocas, lr 5e-5 | 0,738 | 0,837 |
| **BERTimbau large ajustado** | todas as camadas, 3 épocas, lr 1e-5, 256 tokens | **0,778** | **0,860** |

### 6. Gold sets e avaliação (`5_avaliar_golds.py`)
Cada texto tem dois anotadores. Quando eles divergem (ou um deixou em branco), vale o desempate de um
terceiro anotador humano: o Frederico no gold antigo e um professor orientador nos grupos A e B (45 casos,
em `dados/golds/anotacoes/desempate_professor_AB.xlsx`), sem acesso às predições do modelo.

| Conjunto | n | Anotadores (kappa entre eles) | BERTimbau v2: acurácia / kappa |
|---|---|---|---|
| Gold antigo | 37 | Bruna × Othon (0,667) | 0,838 / 0,669 |
| Grupo A | 100 | Bruna × Othon (0,755) | 0,560 / 0,297 |
| Grupo B | 100 | Gabriela × Frederico (0,551) | 0,670 / 0,435 |
| **Todos** | **237** | — | **0,650 / 0,405** |

**O que isso mostra:**
- **Gold antigo:** o modelo concorda com o gold tanto quanto os anotadores concordam entre si.
- **Grupos A e B:** o modelo fica abaixo dos anotadores. A queda se concentra nos 45 casos desempatados, em que o
  professor polarizou mais (16 neg / 16 neu / 13 pos) e o modelo puxa para neutro. Só nos textos com consenso,
  o resultado é A 0,619 / 0,397 e B 0,775 / 0,584.
- **Critério:** Bruna e Othon tratam conselho e encorajamento como positivo, e a pergunta v2 trata como neutro.
- **API nos golds:** a própria Decisions API (pergunta v2) fica no mesmo patamar do modelo (kappa 0,343 no A e 0,478 no B),
  então a destilação perdeu pouco. IC95% dos kappas por bootstrap (2.000 reamostragens) em `metricas_todos_cenarios.csv`.
- **Independência:** o gold antigo foi usado na calibração da pergunta; o grupo A não participou dela.
- **Tipo de erro:** o erro dominante é polo → neutro. Inversões entre negativo e positivo são raras.

Os detalhes estão em `resultados/resultados_completos.xlsx`.

## Limitações
- **Rótulos de treino:** são silver labels gerados por um modelo, e o classificador herda o critério da pergunta v2.
- **Gold pequeno:** são 237 textos válidos, só 41 deles positivos. Os anotadores divergem no limite do neutro e
  não houve um guia de anotação comum.
- **Relatos e sarcasmo:** relatos de eventos sem emoção explícita e sarcasmo curto (sem o post como contexto)
  tendem a sair neutro.
- **Cobertura temporal desigual:**
  - no r/brdev de 2024–2026, os comentários vêm de 1 mês por trimestre;
  - o r/datasciencebr tem poucos textos antes de 2024.
- **Emojis:** o BERTimbau mapeia todos os emojis para `[UNK]`.
- **Ética:**
  - os dados são públicos e os autores não são armazenados;
  - treino e teste são publicados anonimizados (menções, e-mails, telefones e CPFs viram marcadores);
  - os dados brutos, a amostra e os textos dos golds não são versionados;
  - `resultados/` traz só ids, rótulos e predições.
