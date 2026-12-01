#!/usr/bin/env bash
# =====================================================================================
# Pipeline v2 — comandos exatos usados, em ordem. Rodar a partir da raiz do projeto.
# Todos os passos usam seed 42 e são retomáveis. Os passos de treino rodam no Google Colab (notebooks/).
# =====================================================================================
set -euo pipefail

GOLD_ANTIGO="dados/golds/gold_antigo_bruna_othon.xlsx"
GRUPO_A="dados/golds/anotacoes/grupo_A_bruna.xlsx"
GRUPO_B="dados/golds/anotacoes/grupo_B_gabriela_frederico.xlsx"

# 0) Dumps do Arctic Shift (posts e comentários) em dados/brutos/<subreddit>/r_<subreddit>_{posts,comments}.jsonl,
#    baixados pela ferramenta de download do site (https://arctic-shift.photon-reddit.com/download-tool).

# 1) Comentários de NÍVEL 0 do r/brdev 2024-2026 (o dump ia só até 12/2023), via API do Arctic Shift:
#    1 mês por trimestre, dias sorteados, até ~1.700/mês. Interrompido manualmente em 20.504 comentários
#    (servidor instável): 2026-08 ficou com 901 e 2026-11 sem comentários.
python scripts/1_baixar_comentarios.py --subreddit brdev \
  --meses 2024-02 2024-05 2024-08 2024-11 2025-02 2025-05 2025-08 2025-11 2026-02 2026-05 2026-08 2026-11 \
  --cota-mes 1700 --saida dados/brutos/brdev/r_brdev_comments_api_nivel0.jsonl

# 2) Limpeza + amostra de 50k estratificada por trimestre e tipo, sem os ids dos golds (232 ids).
#    datasciencebr tem só 10.869 elegíveis -> usa todos; o restante vem do brdev (39.131).
#    (Na execução original, os grupos A e B foram passados pelas planilhas de anotação ainda vazias; os ids são os mesmos.)
python scripts/2_montar_amostra.py --excluir "$GOLD_ANTIGO" "$GRUPO_A" "$GRUPO_B"
#    -> dados/amostra/amostra_v2.csv + relatorio_amostra_v2.json

# 3) Rotulação com a Decisions API (pergunta v2 em scripts/perguntas.py), sem contexto. Requer OPENAI_API_KEY no .env.
python scripts/3_rotular_decisions.py dados/amostra/amostra_v2.csv --pergunta v2 --concorrencia 15 \
  --log-cada 2500 --log-arquivo dados/amostra/classificacao_v2.log
python scripts/3_rotular_decisions.py dados/amostra/amostra_v2.csv --pergunta v2 --retry-erros \
  --log-arquivo dados/amostra/classificacao_v2.log      # reprocessa falhas (as 5 recusas da API persistiram)
#    -> dados/amostra/amostra_v2_classificado.csv (49.995) + amostra_v2_erros.csv (5)

# 4) Treino/teste: 85/15 estratificado por rótulo x subreddit, sem filtro de confiança.
python scripts/4_separar_treino_teste.py --conf-min -1
#    -> dados/treino_teste/treino.csv (42.496), teste.csv (7.499), relatorio_base_treino.json

# 5) Treino dos modelos (Colab, GPU T4): notebooks/1_treino_modelos.ipynb
#    Lê do Drive MyDrive/analise_sentimento/dados_treino_v2/{treino,teste}.csv (cópia de dados/treino_teste/).
#    BERTimbau v2 publicado em https://huggingface.co/fredstrey/Bertimbau-sentiment (tag v2-50k).

# 6) Avaliação de todos os modelos no gold antigo (Colab): notebooks/2_avaliacao_golds_modelos.ipynb

# 7) Golds A e B (consenso + desempate) e avaliação do BERTimbau v2 nos três golds (local, CPU).
python scripts/5_avaliar_golds.py
#    -> dados/golds/grupo_{A,B}_gold.xlsx, resultados/avaliacao_golds/*.csv

# 8) Planilha com todas as métricas.
python scripts/6_gerar_planilha_resultados.py
#    -> resultados/resultados_completos.xlsx
