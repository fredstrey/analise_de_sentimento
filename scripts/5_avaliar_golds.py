"""
Passo 5 - monta os golds dos grupos A e B e avalia o BERTimbau v2 em todos os cenários (gold antigo, A e B).

Anotadores (dados/golds/anotacoes/)
  grupo A: Bruna (grupo_A_bruna.xlsx, PESSOA 1) e Othon (grupo_A_othon.csv, PESSOA 2)
  grupo B: Gabriela (PESSOA 1) e Frederico (coluna Frederico) em grupo_B_gabriela_frederico.xlsx
  gold antigo: dados/golds/gold_antigo_bruna_othon.xlsx (BRUNA, OTHON e DESEMPATE (FREDERICO))
Gold = rótulo dos dois anotadores quando concordam; quando divergem (ou um está em branco),
vale o DESEMPATE, feito pelo Claude com o critério da pergunta v2 (tom do autor; conselho/opinião/relato
sem emoção explícita = neutro; deboche/sarcasmo hostil = negativo; encorajamento caloroso = positivo).
No grupo A, o desempate usa os rótulos que o Claude fez nos 100 textos ANTES de ver os da Bruna.

Saídas: dados/golds/grupo_A_gold.xlsx, dados/golds/grupo_B_gold.xlsx,
        resultados/avaliacao_golds/metricas_todos_cenarios.csv, predicoes_grupos_AB.csv
Uso:    python scripts/5_avaliar_golds.py [--modelo <repo ou pasta local>]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from comum import normalizar  # noqa: E402

ROT = ["negativo", "neutro", "positivo"]
GOLDS = RAIZ / "dados" / "golds"
ANOT = GOLDS / "anotacoes"
SAIDA = RAIZ / "resultados" / "avaliacao_golds"


def limpar(v):
    """Rótulo do gold antigo ('NEG', 'neutro', 'Pos.' ...) -> negativo/neutro/positivo/fora_do_escopo."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan"):
        return None
    t = str(v).strip().lower().strip(".").split("/")[0].strip()
    return {"neg": "negativo", "neu": "neutro", "pos": "positivo", "for": "fora_do_escopo"}.get(t[:3])


def carregar_gold_antigo():
    g = pd.read_excel(GOLDS / "gold_antigo_bruna_othon.xlsx", dtype=str).dropna(subset=["id", "body"])
    g = pd.DataFrame({"id": g["id"].str.strip(), "texto": g["body"], "bruna": g["BRUNA"].map(limpar),
                      "othon": g["OTHON"].map(limpar), "desempate": g["DESEMPATE (FREDERICO)"].map(limpar)})
    g["referencia"] = [r.bruna if r.bruna and r.bruna == r.othon else r.desempate for r in g.itertuples()]
    return g.reset_index(drop=True)


def metricas(ref, pred, nome):
    m = ref.isin(ROT) & pred.isin(ROT)
    y, p = ref[m], pred[m]
    return {"comparacao": nome, "n": int(m.sum()), "acuracia": round(accuracy_score(y, p), 3),
            "f1_macro": round(f1_score(y, p, average="macro", labels=ROT, zero_division=0), 3),
            "kappa": round(cohen_kappa_score(y, p), 3),
            "recall_neutro": round(((p == "neutro") & (y == "neutro")).sum() / max(1, (y == "neutro").sum()), 3),
            "pred_neg/neu/pos": "/".join(str(int((p == r).sum())) for r in ROT),
            "ref_neg/neu/pos": "/".join(str(int((y == r).sum())) for r in ROT)}

M = {"NEG": "negativo", "NEU": "neutro", "NEUTRO": "neutro", "POS": "positivo"}
C = {"N": "negativo", "U": "neutro", "P": "positivo"}


def lim(v):
    return M.get(str(v).strip().upper()) if pd.notna(v) and str(v).strip() else None


# Rótulos do Claude nos 100 textos do grupo A, na ordem do arquivo (N=neg, U=neutro, P=pos)
CLAUDE_A = ("N N U U U N U N U N U U U U U U N P U U N N U U N U U U N U U U N U U U N U U N U N U U N P P U U P "
            "U U U N U U P U U N N U N N N U U N N U N U P N U P U N N P N U U P U U U N U N U N U N U N U U U U").split()
# Desempate do Claude no grupo B (só textos com divergência ou um rótulo em branco)
DESEMPATE_B = {"p229ca3": "N", "p2uqq8n": "U", "p3ixh4x": "U", "p21vla0": "N", "p25lzr5": "N", "p2yrlme": "N",
               "p3ius4l": "U", "p3m80b4": "N", "p22eyny": "U", "p2294z3": "U", "p2v7yrv": "U", "p3gvuwc": "U",
               "o2w17ns": "N", "p23b11t": "P", "o2vmir7": "U", "p42fsdu": "N", "p1xtonr": "N", "p3qjwz1": "U",
               "p3wvx4q": "U", "p3py3q2": "P", "ohakj89": "U", "o6cnbik": "N", "p3w1p30": "N", "p3hkamf": "P",
               "p27i20q": "P", "p38o51g": "N", "p3r0f94": "N", "ocbnbqz": "N", "p2fk38q": "N"}
SNAP_LOCAL = (Path.home() / ".cache/huggingface/hub/models--fredstrey--Bertimbau-sentiment/snapshots"
              / "f1f0adc1d3df2b6c8914b183ce85c4bdc2aab719")  # pesos idênticos à tag v2-50k (sha256 535de265…)


def montar_golds():
    br = pd.read_excel(ANOT / "grupo_A_bruna.xlsx", sheet_name="Grupo A")
    ot = pd.read_csv(ANOT / "grupo_A_othon.csv")
    assert br.ID.tolist() == ot.ID.tolist()
    a = pd.DataFrame({"ID": br.ID, "COMENTARIO": br.COMENTARIO, "a1": br["PESSOA 1"].map(lim),
                      "a2": ot["PESSOA 2"].map(lim), "claude": [C[x] for x in CLAUDE_A]})
    a["DESEMPATE"] = np.where(a.a1 != a.a2, a.claude, None)

    b0 = pd.read_excel(ANOT / "grupo_B_gabriela_frederico.xlsx", sheet_name="Grupo B")
    b = pd.DataFrame({"ID": b0.ID, "COMENTARIO": b0.COMENTARIO, "a1": b0["PESSOA 1"].map(lim),
                      "a2": b0["Frederico"].map(lim), "claude": None})
    precisa = (b.a1 != b.a2) | b.a1.isna() | b.a2.isna()
    assert set(b.ID[precisa]) == set(DESEMPATE_B), "desempates do grupo B desatualizados"
    b["DESEMPATE"] = b.ID.map(lambda i: C[DESEMPATE_B[i]] if i in DESEMPATE_B else None)

    for d in (a, b):
        d["GOLD"] = np.where(d.DESEMPATE.notna(), d.DESEMPATE, d.a1)
        d["consenso"] = d.a1.notna() & (d.a1 == d.a2)
    a.rename(columns={"a1": "BRUNA", "a2": "OTHON", "claude": "CLAUDE"}) \
        .to_excel(GOLDS / "grupo_A_gold.xlsx", index=False)
    b.drop(columns="claude").rename(columns={"a1": "GABRIELA", "a2": "FREDERICO"}) \
        .to_excel(GOLDS / "grupo_B_gold.xlsx", index=False)
    return a, b


@torch.no_grad()
def prever(modelo, textos):
    tok = AutoTokenizer.from_pretrained("neuralmind/bert-large-portuguese-cased")
    mod = AutoModelForSequenceClassification.from_pretrained(modelo).eval()
    nomes = [mod.config.id2label[i] for i in range(mod.config.num_labels)]
    out = []
    for i in range(0, len(textos), 8):
        e = tok([normalizar(str(t)) or str(t) for t in textos[i:i + 8]], truncation=True, max_length=256,
                padding=True, return_tensors="pt")
        out += [nomes[k] for k in mod(**e).logits.argmax(-1).tolist()]
    return out


def s(x):
    return pd.Series(list(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=str(SNAP_LOCAL) if SNAP_LOCAL.exists() else "fredstrey/Bertimbau-sentiment")
    args = ap.parse_args()

    a, b = montar_golds()
    g = carregar_gold_antigo()
    print(f"modelo: {args.modelo}", flush=True)
    textos = a.COMENTARIO.tolist() + b.COMENTARIO.tolist() + g.texto.tolist()
    p = prever(args.modelo, textos)
    a["modelo"], b["modelo"], g["modelo"] = p[:len(a)], p[len(a):len(a) + len(b)], p[len(a) + len(b):]

    L = []

    def add(grupo, ref, pred, nome):
        L.append({"grupo": grupo, **metricas(s(ref), s(pred), nome)})

    ca, cb = a[a.consenso], b[b.consenso]
    add("A", a.GOLD, a.modelo, "modelo x GOLD A (consenso + desempate)")
    add("A", ca.GOLD, ca.modelo, "modelo x consenso A (Bruna = Othon)")
    add("A", a.a1, a.modelo, "modelo x Bruna")
    add("A", a.a2, a.modelo, "modelo x Othon")
    add("A", a.claude, a.modelo, "modelo x Claude (100 textos)")
    add("A", a.a1, a.a2, "Bruna x Othon")
    add("A", a.a1, a.claude, "Bruna x Claude")
    add("A", a.a2, a.claude, "Othon x Claude")
    add("B", b.GOLD, b.modelo, "modelo x GOLD B (consenso + desempate)")
    add("B", cb.GOLD, cb.modelo, "modelo x consenso B (Gabriela = Frederico)")
    add("B", b.a2, b.modelo, "modelo x Frederico")
    add("B", b.a1, b.modelo, "modelo x Gabriela")
    add("B", b.a1, b.a2, "Gabriela x Frederico")
    add("gold antigo", g.referencia, g.modelo, "modelo x gold antigo (consenso + desempate)")
    add("gold antigo", g.bruna, g.modelo, "modelo x Bruna")
    add("gold antigo", g.othon, g.modelo, "modelo x Othon")
    add("gold antigo", g.bruna, g.othon, "Bruna x Othon")
    da, db = a[a.DESEMPATE.notna()], b[b.DESEMPATE.notna()]
    add("A", da.DESEMPATE, da.modelo, f"modelo x desempate A (só divergentes, n={len(da)})")
    add("B", db.DESEMPATE, db.modelo, f"modelo x desempate B (só divergentes, n={len(db)})")
    add("A+B", pd.concat([s(a.GOLD), s(b.GOLD)]), pd.concat([s(a.modelo), s(b.modelo)]), "modelo x GOLD A+B")
    add("A+B+antigo", pd.concat([s(a.GOLD), s(b.GOLD), s(g.referencia)]),
        pd.concat([s(a.modelo), s(b.modelo), s(g.modelo)]), "modelo x todos os golds juntos")

    t = pd.DataFrame(L)
    SAIDA.mkdir(parents=True, exist_ok=True)
    t.to_csv(SAIDA / "metricas_todos_cenarios.csv", index=False, encoding="utf-8-sig")
    # sem o texto (COMENTARIO): só ids, rótulos e predições; os textos ficam em dados/golds/ (não versionado)
    pd.concat([a.assign(grupo="A"), b.assign(grupo="B")]).drop(columns="COMENTARIO") \
        .rename(columns={"a1": "anotador1", "a2": "anotador2"}) \
        .to_csv(SAIDA / "predicoes_grupos_AB.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print(t.drop(columns="recall_neutro").to_string(index=False))
    for nome, d in [("A", a), ("B", b)]:
        tres = int((d.DESEMPATE.notna() & (d.DESEMPATE != d.a1) & (d.DESEMPATE != d.a2)).sum())
        print(f"\nGOLD {nome}: {int(d.consenso.sum())} consenso, {int(d.DESEMPATE.notna().sum())} desempates "
              f"({tres} com rótulo diferente dos dois anotadores)")
        print(f"modelo x GOLD {nome} (linhas = gold, colunas = modelo) {ROT}\n",
              confusion_matrix(d.GOLD, d.modelo, labels=ROT))


if __name__ == "__main__":
    main()
