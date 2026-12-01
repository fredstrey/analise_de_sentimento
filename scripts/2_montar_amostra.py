"""
Monta a amostra v2 (~50k) para rotulação, estratificada por TEMPO (trimestre) e TIPO (post/comentário).

Passo 2 - amostra estratificada por tempo.

Fontes por comunidade (dados/brutos/<sub>/):
  - r_<sub>_posts.jsonl
  - r_<sub>_comments*.jsonl  (arquivo completo antigo + comentários nível 0 baixados pela API)
Mesmos filtros e normalização do pipeline (scripts/comum.py): >= --desde, posts + comentários nível 0, sem removidos,
AutoModerator, fixados/moderação, 5-500 tokens, sem textos duplicados.

Amostragem (por comunidade, meta --n-por-comunidade):
  - "linearidade" no tempo: a meta é dividida IGUALMENTE entre os trimestres;
  - dentro de cada trimestre, posts/comentários na MESMA proporção do conjunto elegível da comunidade;
  - estratos sem itens suficientes entregam tudo o que têm e o déficit é redistribuído aos demais
    (proporcional às metas), mantendo a distribuição o mais plana possível;
  - se a comunidade inteira não tem itens suficientes, o déficit pode ser transferido para outra (--completar-com).
Exclui os ids do gold/conjuntos de anotação (--excluir: planilhas com coluna id/ID).

Uso:
    python scripts/montar_base_v2.py --excluir "C:/.../sentiment_analysis_bertweetbr.xlsx" grupo_B.xlsx "C:/.../grupo_A.xlsx"
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import tiktoken

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comum import extrair, ler_jsonl, normalizar, so_ruido  # noqa: E402


def trimestre(ts):
    d = datetime.fromtimestamp(ts, timezone.utc)
    return f"{d.year}-T{(d.month - 1) // 3 + 1}"


def ids_excluidos(caminhos):
    ids = set()
    for c in caminhos:
        df = pd.read_excel(c, dtype=str) if c.lower().endswith((".xlsx", ".xls")) else pd.read_csv(c, dtype=str)
        col = next((x for x in df.columns if x.strip().lower() == "id"), None)
        if col is None:
            raise SystemExit(f"{c}: sem coluna id/ID")
        for v in df[col].dropna():
            v = v.strip()
            ids.add(v if v.startswith(("t1_", "t3_")) else f"t1_{v}")
            ids.add(f"t3_{v.split('_')[-1]}")   # cobre o caso de o id ser de um post
    return ids


def pool_comunidade(sub, args, enc, excluir, cont):
    pasta = RAIZ / "dados" / "brutos" / sub
    fontes = [("post", p) for p in sorted(pasta.glob(f"r_{sub}_posts*.jsonl"))] + \
             [("comentario", Path(p)) for p in sorted(glob.glob(str(pasta / f"r_{sub}_comments*.jsonl")))]
    pool, vistos_id, vistos_txt = [], set(), set()
    for tipo, path in fontes:
        cont[f"arquivo:{path.name}"] = 0
        for item in ler_jsonl(path, cont, tipo):
            cont[f"arquivo:{path.name}"] += 1
            r = extrair(item, tipo, args.desde_ts, cont)
            if r is None:
                continue
            bruto, meta = r
            if meta["id"] in vistos_id:
                cont[f"{tipo}:id_duplicado"] += 1
                continue
            vistos_id.add(meta["id"])
            if meta["id"] in excluir:
                cont[f"{tipo}:excluido_gold"] += 1
                continue
            texto = normalizar(bruto)
            if not texto or so_ruido(texto):
                cont[f"{tipo}:vazio_apos_normalizacao"] += 1
                continue
            if len(texto) > args.max_tokens * 12:
                cont[f"{tipo}:acima_max_tokens"] += 1
                continue
            n = len(enc.encode(texto, disallowed_special=()))
            if n < args.min_tokens:
                cont[f"{tipo}:abaixo_min_tokens"] += 1
                continue
            if n > args.max_tokens:
                cont[f"{tipo}:acima_max_tokens"] += 1
                continue
            h = hashlib.md5(texto.casefold().encode()).hexdigest()
            if h in vistos_txt:
                cont[f"{tipo}:texto_duplicado"] += 1
                continue
            vistos_txt.add(h)
            meta.update(texto=texto, n_tokens=n, trimestre=trimestre(meta["created_utc"]))
            pool.append(meta)
    return pool


def distribuir(metas, capacidades):
    """Water-filling: cada estrato recebe min(meta, capacidade); o déficit vai para quem tem sobra, proporcional à meta."""
    aloc = {s: min(metas[s], capacidades[s]) for s in metas}
    deficit = sum(metas.values()) - sum(aloc.values())
    while deficit > 0.5:
        com_sobra = {s: metas[s] for s in metas if capacidades[s] - aloc[s] > 0}
        if not com_sobra:
            break
        tot = sum(com_sobra.values())
        dado = 0
        for s, m in com_sobra.items():
            extra = min(deficit * m / tot, capacidades[s] - aloc[s])
            aloc[s] += extra
            dado += extra
        if dado < 1e-6:
            break
        deficit -= dado
    inteiros = {s: int(v) for s, v in aloc.items()}
    resto = round(sum(aloc.values())) - sum(inteiros.values())
    for s in sorted(aloc, key=lambda s: aloc[s] - inteiros[s], reverse=True):
        if resto <= 0:
            break
        if inteiros[s] < capacidades[s]:
            inteiros[s] += 1
            resto -= 1
    return inteiros


def amostrar(pool, meta_total, rng):
    """Dois níveis de water-filling, priorizando a LINEARIDADE NO TEMPO:
    1) total por trimestre: meta igual para todos; trimestre sem itens suficientes entrega tudo e o déficit
       vai para os demais trimestres;
    2) dentro de cada trimestre: posts/comentários na proporção do conjunto elegível; se faltar um tipo,
       o outro tipo do MESMO trimestre completa (mantém o total do trimestre)."""
    estratos = defaultdict(list)
    for x in pool:
        estratos[(x["trimestre"], x["tipo"])].append(x)
    trimestres = sorted({t for t, _ in estratos})
    prop_post = sum(1 for x in pool if x["tipo"] == "post") / max(1, len(pool))
    q = meta_total / len(trimestres)
    cap_tri = {t: len(estratos.get((t, "post"), [])) + len(estratos.get((t, "comentario"), [])) for t in trimestres}
    total_tri = distribuir({t: q for t in trimestres}, cap_tri)

    metas, caps, aloc = {}, {}, {}
    for t in trimestres:
        m_t = {(t, "post"): total_tri[t] * prop_post, (t, "comentario"): total_tri[t] * (1 - prop_post)}
        c_t = {s: len(estratos.get(s, [])) for s in m_t}
        aloc.update(distribuir(m_t, c_t))
        metas.update(m_t)
        caps.update(c_t)
    amostra = []
    for s, n in aloc.items():
        if n:
            amostra += rng.sample(estratos[s], n)
    return amostra, aloc, metas, caps, prop_post


def anexar_contexto(amostra, sub, max_corpo):
    """Para comentários: título + início do corpo do post (normalizados). Posts ficam sem contexto (eles são o contexto)."""
    precisa = {x["post_id"].replace("t3_", "") for x in amostra if x["tipo"] == "comentario" and x.get("post_id")}
    posts = {}
    for path in sorted((RAIZ / "dados" / "brutos" / sub).glob(f"r_{sub}_posts*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for l in f:
                j = json.loads(l)
                if j.get("id") in precisa:
                    posts[j["id"]] = (j.get("title") or "", j.get("selftext") or "")
    quebra = chr(10)
    sem = 0
    for x in amostra:
        x["post_titulo"], x["contexto"] = "", ""
        pid = (x.get("post_id") or "").replace("t3_", "")
        if x["tipo"] == "post":
            x["post_titulo"] = x["texto"].split(quebra)[0]
            continue
        if pid not in posts:
            sem += 1
            continue
        titulo, corpo = normalizar(posts[pid][0]), normalizar(posts[pid][1])
        if corpo in ("[deleted]", "[removed]"):
            corpo = ""
        if len(corpo) > max_corpo:
            corpo = corpo[:max_corpo] + " [...]"
        x["post_titulo"] = titulo
        x["contexto"] = "Título: " + titulo + (quebra + corpo if corpo else "")
    return sem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddits", nargs="+", default=["brdev", "datasciencebr"])
    ap.add_argument("--n-por-comunidade", type=int, default=25_000)
    ap.add_argument("--completar-com", default="brdev", help="comunidade que recebe o déficit das outras ('' = não completa)")
    ap.add_argument("--desde", default="2022-01-01")
    ap.add_argument("--min-tokens", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--excluir", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default=str(RAIZ / "dados" / "amostra"))
    ap.add_argument("--max-contexto", type=int, default=1500, help="caracteres do corpo do post usados como contexto")
    args = ap.parse_args()
    args.desde_ts = int(datetime.strptime(args.desde, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    enc = tiktoken.get_encoding("o200k_base")
    excluir = ids_excluidos(args.excluir)
    print(f"ids excluídos (gold/anotação): {len(excluir) // 2}")
    pools, conts = {}, {}
    for sub in args.subreddits:
        cont = Counter()
        pools[sub] = pool_comunidade(sub, args, enc, excluir, cont)
        conts[sub] = cont
        print(f"[{sub}] elegíveis: {len(pools[sub])} {dict(Counter(x['tipo'] for x in pools[sub]))}")

    metas = {s: args.n_por_comunidade for s in args.subreddits}
    deficit = sum(max(0, metas[s] - len(pools[s])) for s in args.subreddits)
    if deficit and args.completar_com:
        for s in args.subreddits:
            metas[s] = min(metas[s], len(pools[s]))
        metas[args.completar_com] = min(len(pools[args.completar_com]), metas[args.completar_com] + deficit)
    print("metas por comunidade:", metas)

    rng = random.Random(args.seed)
    final, rel = [], {"gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "script": "scripts/montar_base_v2.py",
                      "parametros": {k: v for k, v in vars(args).items() if k != "desde_ts"},
                      "n_ids_excluidos": len(excluir) // 2, "comunidades": {}}
    for sub in args.subreddits:
        amostra, aloc, m, caps, prop = amostrar(pools[sub], metas[sub], rng)
        sem_ctx = anexar_contexto(amostra, sub, args.max_contexto)
        final += amostra
        tab = defaultdict(dict)
        for (t, tipo), n in aloc.items():
            tab[t][tipo] = {"amostrado": n, "meta": round(m[(t, tipo)], 1), "disponivel": caps[(t, tipo)]}
        rel["comunidades"][sub] = {
            "filtros": dict(sorted(conts[sub].items())), "elegiveis": len(pools[sub]),
            "proporcao_posts_elegiveis": round(prop, 3), "meta": metas[sub], "amostrados": len(amostra),
            "por_tipo": dict(Counter(x["tipo"] for x in amostra)),
            "comentarios_sem_post_para_contexto": sem_ctx, "por_trimestre": dict(sorted(tab.items()))}
        print(f"[{sub}] amostrados: {len(amostra)} {dict(Counter(x['tipo'] for x in amostra))}")

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    final.sort(key=lambda x: (x["subreddit"], x["created_utc"]))
    cols = ["id", "texto", "subreddit", "tipo", "data", "trimestre", "created_utc", "post_id", "score", "n_tokens",
            "post_titulo", "contexto"]
    with open(saida / "amostra_v2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(final)
    json.dump(rel, open(saida / "relatorio_amostra_v2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"OK: {len(final)} -> {saida / 'amostra_v2.csv'}")


if __name__ == "__main__":
    main()
