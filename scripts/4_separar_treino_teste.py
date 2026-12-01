"""
Passo 4 - separa a base rotulada em TREINO e TESTE, já normalizada e anonimizada.

Passos:
  1. Junta o resultado da rotulação (rotulo, confidence, probs) com os metadados da amostra.
  2. Separa um TESTE estratificado (rótulo x subreddit) de TODOS os dados, sem filtro de confiança.
     Assim o teste representa a distribuição real, e nenhum texto do teste aparece no treino.
  3. TREINO = o restante (opcionalmente só confidence > --conf-min e/ou balanceado; na v2: sem filtro).
  4. Ao gravar, texto, post_titulo e contexto passam por comum.normalizar + comum.anonimizar
     (e-mails, telefones, CPFs e @menções viram marcadores). A divisão não muda: é feita antes.

Saídas (em dados/treino_teste/ por padrão):
  - treino.csv, teste.csv
  - relatorio_base_treino.json    (parâmetros, contagens e substituições da anonimização)

Uso:
    python scripts/4_separar_treino_teste.py            # base v2: sem filtro de confiança
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comum import anonimizar, normalizar  # noqa: E402

ROTULOS = ("negativo", "neutro", "positivo")
COLS_TEXTO = ("texto", "post_titulo", "contexto")
COLUNAS = ["id", "texto", "rotulo", "confidence", "prob_negativo", "prob_neutro", "prob_positivo",
           "subreddit", "tipo", "data", "trimestre", "n_tokens", "post_id", "post_titulo", "contexto"]


def ler(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def escrever(path, linhas, cont):
    """Grava o CSV com as colunas de texto normalizadas e anonimizadas (cont acumula as substituições)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS, extrasaction="ignore")
        w.writeheader()
        for r in linhas:
            w.writerow({**r, **{c: anonimizar(normalizar(r.get(c) or ""), cont) for c in COLS_TEXTO}})


def contagem(linhas):
    c = Counter(r["rotulo"] for r in linhas)
    return {"total": len(linhas), **{r: c[r] for r in ROTULOS},
            "por_subreddit": {s: {r: n for r, n in sorted(Counter(x["rotulo"] for x in linhas if x["subreddit"] == s).items())}
                              for s in sorted({x["subreddit"] for x in linhas})}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classificado", default=str(RAIZ / "dados" / "amostra" / "amostra_v2_classificado.csv"))
    p.add_argument("--amostra", default=str(RAIZ / "dados" / "amostra" / "amostra_v2.csv"))
    p.add_argument("--saida", default=str(RAIZ / "dados" / "treino_teste"))
    p.add_argument("--conf-min", type=float, default=-1,
                   help="treino: confidence estritamente maior que este valor (use -1 para não filtrar)")
    p.add_argument("--nome-treino", default="treino.csv", help="nome do arquivo de treino")
    p.add_argument("--frac-teste", type=float, default=0.15)
    p.add_argument("--balancear", action="store_true", help="undersampling para igualar as classes no treino")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    meta = {r["id"]: r for r in ler(args.amostra)}
    dados = []
    for r in ler(args.classificado):
        m = meta.get(r["id"], {})
        dados.append({**r, **{k: m.get(k, "") for k in ("subreddit", "tipo", "data", "trimestre", "n_tokens",
                                                        "post_id", "post_titulo", "contexto")}})

    # 1) teste estratificado por (rótulo, subreddit), sem filtro de confiança
    rng = random.Random(args.seed)
    estratos = defaultdict(list)
    for r in sorted(dados, key=lambda x: x["id"]):
        estratos[(r["rotulo"], r["subreddit"])].append(r)
    teste, resto = [], []
    for chave in sorted(estratos):
        grupo = estratos[chave]
        rng.shuffle(grupo)
        k = round(len(grupo) * args.frac_teste)
        teste += grupo[:k]
        resto += grupo[k:]

    # 2) treino: só alta confiança
    treino = [r for r in resto if float(r["confidence"]) > args.conf_min]
    if args.balancear:
        por_classe = defaultdict(list)
        for r in treino:
            por_classe[r["rotulo"]].append(r)
        n_min = min(len(v) for v in por_classe.values())
        treino = [r for c in ROTULOS for r in rng.sample(por_classe[c], n_min)]

    assert not ({r["id"] for r in treino} & {r["id"] for r in teste}), "vazamento treino/teste"
    rng.shuffle(treino)
    teste.sort(key=lambda r: r["id"])

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    nome_treino = args.nome_treino or (f"treino_conf_{args.conf_min}" + ("_balanceado" if args.balancear else "") + ".csv")
    anon = Counter()
    escrever(saida / nome_treino, treino, anon)
    escrever(saida / "teste.csv", teste, anon)

    rel = {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/4_separar_treino_teste.py",
        "parametros": vars(args),
        "fonte_total": contagem(dados),
        "teste_sem_filtro": contagem(teste),
        "descartados_do_treino_por_confianca": len(resto) - len([r for r in resto if float(r["confidence"]) > args.conf_min]),
        "treino": contagem(treino),
        "anonimizacao_substituicoes": dict(anon),
    }
    with open(saida / "relatorio_base_treino.json", "w", encoding="utf-8") as f:
        json.dump(rel, f, ensure_ascii=False, indent=2)

    for nome, linhas in (("treino", treino), ("teste", teste)):
        c = contagem(linhas)
        print(f"{nome:<7} n={c['total']:<6} " + "  ".join(f"{r}={c[r]} ({c[r]/c['total']:.0%})" for r in ROTULOS))
    print(f"anonimização: {dict(anon)}")
    print(f"-> {saida / nome_treino}\n-> {saida / 'teste.csv'}")


if __name__ == "__main__":
    main()
