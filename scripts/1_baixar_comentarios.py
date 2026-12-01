"""
Baixa comentários de NÍVEL 0 (resposta direta ao post) de um subreddit pela API do Arctic Shift,
em meses espalhados, sorteando dias dentro de cada mês até atingir uma cota mensal.

- Filtro de nível 0: parent_id vazio (documentado na API: "Empty means top level comment").
- Só os campos usados no pipeline (fields=...), para reduzir o volume.
- Retomável: dias já baixados ficam registrados em <saida>.estado.json; ids duplicados são ignorados.
- Paciente com o servidor: em "Timeout"/429/5xx espera e tenta de novo (backoff crescente).

Uso:
    python scripts/baixar_comentarios_api.py --subreddit brdev \
        --meses 2024-02 2024-05 2024-08 2024-11 2025-02 2025-05 2025-08 2025-11 2026-02 2026-05 2026-08 2026-11 \
        --cota-mes 1700 --saida dados/brutos/brdev/r_brdev_comments_api_nivel0.jsonl
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

API = "https://arctic-shift.photon-reddit.com/api/comments/search"
CAMPOS = "id,body,parent_id,link_id,created_utc,author,subreddit,distinguished,score"


def ts(dt):
    return int(dt.replace(tzinfo=timezone.utc).timestamp())


def pedir(cli, params, max_tent=12):
    espera = 10
    for tent in range(1, max_tent + 1):
        try:
            r = cli.get(API, params=params)
            if r.status_code == 429:
                espera_srv = float(r.headers.get("X-RateLimit-Reset", espera))
                time.sleep(max(espera_srv, 5)); continue
            if r.status_code >= 500:
                raise httpx.HTTPStatusError("5xx", request=r.request, response=r)
            d = r.json()
            if d.get("error"):
                raise RuntimeError(d["error"])
            return d["data"] or []
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            print(f"    tentativa {tent}: {str(e)[:60]} -> espera {espera}s", flush=True)
            time.sleep(espera)
            espera = min(espera * 1.6, 120)
    raise RuntimeError(f"Falhou após {max_tent} tentativas: {params}")


def baixar_dia(cli, sub, dia_ini, dia_fim):
    """Todos os comentários de nível 0 de um dia, paginando por created_utc."""
    out, depois, vistos = [], dia_ini, set()
    while True:
        lote = pedir(cli, {"subreddit": sub, "parent_id": "", "after": depois, "before": dia_fim,
                           "sort": "asc", "limit": 100, "fields": CAMPOS})
        novos = [c for c in lote if c["id"] not in vistos]
        for c in novos:
            vistos.add(c["id"])
        out += novos
        if len(lote) < 100 or not novos:
            return out
        depois = int(max(c["created_utc"] for c in lote)) - 1   # -1 para não perder empates no mesmo segundo
        time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddit", required=True)
    ap.add_argument("--meses", nargs="+", required=True, help="AAAA-MM")
    ap.add_argument("--cota-mes", type=int, default=1700)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    arq_estado = saida.with_suffix(".estado.json")
    estado = json.load(open(arq_estado)) if arq_estado.exists() else {"dias_feitos": {}}
    ids = set()
    por_mes = {}
    if saida.exists():
        for l in open(saida, encoding="utf-8"):
            c = json.loads(l)
            ids.add(c["id"])
            m = datetime.fromtimestamp(int(c["created_utc"]), timezone.utc).strftime("%Y-%m")
            por_mes[m] = por_mes.get(m, 0) + 1
    agora = datetime.now(timezone.utc)

    with httpx.Client(timeout=120, headers={"User-Agent": "pesquisa-academica-sentimento/1.0"}) as cli, \
            open(saida, "a", encoding="utf-8") as f:
        for mes in args.meses:
            ano, m = map(int, mes.split("-"))
            ndias = calendar.monthrange(ano, m)[1]
            dias = [d for d in range(1, ndias + 1) if datetime(ano, m, d, tzinfo=timezone.utc) < agora]
            random.Random(f"{args.seed}-{mes}").shuffle(dias)   # ordem sorteada (reprodutível) -> dias espalhados
            for d in dias:
                if por_mes.get(mes, 0) >= args.cota_mes:
                    break
                chave = f"{mes}-{d:02d}"
                if chave in estado["dias_feitos"]:
                    continue
                ini = ts(datetime(ano, m, d))
                coms = baixar_dia(cli, args.subreddit, ini, ini + 86400)
                n_novos = 0
                for c in coms:
                    if c["id"] in ids:
                        continue
                    ids.add(c["id"])
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    n_novos += 1
                f.flush()
                por_mes[mes] = por_mes.get(mes, 0) + n_novos
                estado["dias_feitos"][chave] = n_novos
                json.dump(estado, open(arq_estado, "w"), indent=1)
                print(f"{chave}: +{n_novos} (mês: {por_mes[mes]}/{args.cota_mes} | total: {len(ids)})", flush=True)
                time.sleep(2)
    print("FIM. Por mês:", dict(sorted(por_mes.items())), "| total:", len(ids))


if __name__ == "__main__":
    main()
