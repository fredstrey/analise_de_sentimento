"""
Junta todas as métricas e resultados do projeto (v2) em uma planilha só: resultados_completos.xlsx

Fontes:
  resultados/avaliacao_golds/metricas_todos_cenarios.csv, predicoes_grupos_AB.csv  (scripts/5_avaliar_golds.py)
  métricas da base de teste (notebooks/1_treino_modelos.ipynb, rodado no Colab) -> transcritas em TESTE_MODELOS

"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.metrics import confusion_matrix

RAIZ = Path(__file__).resolve().parent.parent
G = RAIZ / "resultados" / "avaliacao_golds"
ROT = ["negativo", "neutro", "positivo"]

# notebooks/1_treino_modelos.ipynb (EXPERIMENTO v2_50k), teste.csv com 7.499 textos e rótulos da API
# modelo, F1-macro, acurácia, F1 ponderado, F1 neg, F1 neu, F1 pos, revocação neg, revocação neu, revocação pos
TESTE_MODELOS = [
    ["TF-IDF + Naive Bayes", 0.479, 0.757, 0.713, 0.374, 0.854, 0.210, 0.274, 0.950, 0.125],
    ["BERTweet-PT zero-shot (pysentimiento)", 0.626, 0.754, 0.758, 0.581, 0.836, 0.461, 0.589, 0.820, 0.527],
    ["BERTweet-PT ajustado (2 últimas camadas)", 0.738, 0.837, 0.834, 0.678, 0.896, 0.640, 0.648, 0.909, 0.619],
    ["BERTimbau large ajustado (v2)", 0.778, 0.860, 0.859, 0.726, 0.910, 0.696, 0.699, 0.919, 0.701],
]
# modelo, parâmetros treináveis, configuração, melhor F1-macro na validação, tempo de treino
TREINO_MODELOS = [
    ["TF-IDF + Naive Bayes", "—", "TF-IDF 1-2 gramas (min_df 2, max_df 0,9, sublinear) + MultinomialNB, alpha 0,01",
     0.487, "1 min"],
    ["BERTweet-PT zero-shot (pysentimiento)", "0", "sem treino (modelo pronto, tweets)", None, "—"],
    ["BERTweet-PT ajustado (2 últimas camadas)", "14,8 M de 134,9 M", "4 épocas, lr 5e-5, batch 32, 128 tokens",
     0.729, "~7 min"],
    ["BERTimbau large ajustado (v2)", "334,4 M (100%)", "3 épocas, lr 1e-5, batch 16, 256 tokens", 0.788, "~75 min"],
]
# notebooks/2_avaliacao_golds_modelos.ipynb (Colab). v1 = modelos treinados com os rótulos antigos (pergunta v1,
# confiança > 0,7, ~8 mil exemplos). grupo_B ali = versão anterior da anotação do Frederico (43/46/11), sem Gabriela.
# modelo, acurácia, F1-macro, IC95% F1, kappa, kappa x Bruna, kappa x Othon, previsto neg/neu/pos,
# grupo_B acurácia, grupo_B kappa, grupo_B previsto
OUTROS_GOLD = [
    ["BERTimbau v2", 0.838, 0.767, "[0.50, 0.93]", 0.669, 0.677, 0.675, "9/24/4", 0.730, 0.522, "37/59/4"],
    ["BERTweet ajustado v2", 0.811, 0.691, "[0.44, 0.91]", 0.565, 0.419, 0.571, "7/28/2", 0.680, 0.439, "31/63/6"],
    ["BERTweet zero-shot", 0.784, 0.640, "[0.41, 0.85]", 0.497, 0.374, 0.456, "5/29/3", None, None, None],
    ["BERTweet ajustado v1", 0.459, 0.429, "[0.26, 0.58]", 0.269, 0.422, 0.243, "21/5/11", 0.600, 0.362, "69/12/19"],
    ["BERTimbau v1", 0.432, 0.414, "[0.24, 0.57]", 0.202, 0.332, 0.179, "20/7/10", 0.600, 0.352, "70/14/16"],
]

AZUL, CINZA, VERDE = (PatternFill("solid", fgColor=c) for c in ("1F4E78", "F2F2F2", "E2EFDA"))
fina = Side(style="thin", color="BFBFBF")
BORDA = Border(left=fina, right=fina, top=fina, bottom=fina)

# ---------------------------------------------------------------- dados
gm = pd.read_csv(G / "metricas_todos_cenarios.csv")
gp = pd.read_csv(G / "predicoes_grupos_AB.csv")


def g(grupo, comp):
    return gm[(gm.grupo == grupo) & (gm.comparacao == comp)].iloc[0]


# ---------------------------------------------------------------- planilha
wb = Workbook()
ws = wb.active
ws.title = "Resumo"
lin = [1]


def texto(t, **font):
    ws.cell(lin[0], 1, t).font = Font(**font)
    lin[0] += 1


def tabela(cab, linhas, destaque=()):
    for j, h in enumerate(cab, 1):
        c = ws.cell(lin[0], j, h)
        c.font, c.fill, c.border = Font(bold=True, color="FFFFFF"), AZUL, BORDA
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[lin[0]].height = 32
    lin[0] += 1
    for i, l in enumerate(linhas):
        for j, v in enumerate(l, 1):
            c = ws.cell(lin[0], j, "—" if v is None else v)
            c.border = BORDA
            if j > 1:
                c.alignment = Alignment(horizontal="center")
            if isinstance(v, float):
                c.number_format = "0.000"
            if i in destaque:
                c.font, c.fill = Font(bold=True), VERDE
            elif i % 2:
                c.fill = CINZA
        lin[0] += 1
    lin[0] += 2


texto("Análise de sentimento — r/brdev e r/datasciencebr (v2): todas as métricas", bold=True, size=14, color="1F4E78")
texto("Kappa = Cohen. Gold = rótulo dos dois anotadores quando concordam; nas divergências, desempate de um "
      "professor (terceiro anotador humano).", italic=True, color="595959")
lin[0] += 1

texto("1. Modelos na base de teste (7.499 textos, rótulos da Decisions API v2)", bold=True, size=12, color="1F4E78")
tabela(["Modelo", "F1-macro", "Acurácia", "F1\nponderado", "F1\nnegativo", "F1\nneutro", "F1\npositivo",
        "Revocação\nnegativo", "Revocação\nneutro", "Revocação\npositivo"], TESTE_MODELOS, destaque=[3])
texto("Treinamento", bold=True)
tabela(["Modelo", "Parâmetros\ntreináveis", "Configuração", "Melhor F1-macro\nna validação", "Tempo de\ntreino"],
       TREINO_MODELOS, destaque=[3])

texto("1b. Todos os modelos no gold antigo (37 textos) e no grupo_B anterior (100 textos, só Frederico)",
      bold=True, size=12, color="1F4E78")
tabela(["Modelo", "Gold antigo\nacurácia", "Gold antigo\nF1-macro", "F1-macro\nIC95%", "Gold antigo\nkappa",
        "Kappa ×\nBruna", "Kappa ×\nOthon", "Gold antigo\nprevisto n/n/p", "grupo_B\nacurácia", "grupo_B\nkappa",
        "grupo_B\nprevisto n/n/p"], OUTROS_GOLD, destaque=[0])
texto("Referência: Bruna × Othon no gold antigo = acurácia 0,816, kappa 0,667. Gold antigo: 10/25/2; grupo_B anterior: "
      "43/46/11. v1 = modelos treinados com os rótulos antigos (pergunta v1, confiança > 0,7). Fonte: "
      "notebooks/2_avaliacao_golds_modelos.ipynb (o zero-shot não tem resultado salvo no grupo_B).",
      italic=True, color="595959")
lin[0] += 1

texto("2. BERTimbau v2 × gold, comparado com a concordância entre os anotadores", bold=True, size=12, color="1F4E78")
pares = [("Gold antigo (Bruna, Othon)", "gold antigo", "modelo x gold antigo (consenso + desempate)", "Bruna x Othon"),
         ("Grupo A (Bruna, Othon)", "A", "modelo x GOLD A (consenso + desempate)", "Bruna x Othon"),
         ("Grupo B (Gabriela, Frederico)", "B", "modelo x GOLD B (consenso + desempate)", "Gabriela x Frederico")]
L = []
for nome, gr, cm, ch in pares:
    a, h = g(gr, cm), g(gr, ch)
    L.append([nome, int(a.n), float(a.acuracia), float(a.kappa), float(a.f1_macro), float(h.acuracia), float(h.kappa)])
t = g("A+B+antigo", "modelo x todos os golds juntos")
L.append(["Todos juntos", int(t.n), float(t.acuracia), float(t.kappa), float(t.f1_macro), None, None])
tabela(["Conjunto", "n", "Modelo × gold\nacurácia", "Modelo × gold\nkappa", "Modelo × gold\nF1-macro",
        "Entre anotadores\nacurácia", "Entre anotadores\nkappa"], L, destaque=[3])

texto("3. BERTimbau v2 × cada anotador", bold=True, size=12, color="1F4E78")
an = [("Bruna", "Gold antigo", "gold antigo", "modelo x Bruna"), ("Othon", "Gold antigo", "gold antigo", "modelo x Othon"),
      ("Bruna", "Grupo A", "A", "modelo x Bruna"), ("Othon", "Grupo A", "A", "modelo x Othon"),
      ("Frederico", "Grupo B", "B", "modelo x Frederico"), ("Gabriela", "Grupo B", "B", "modelo x Gabriela")]
tabela(["Anotador", "Conjunto", "n", "Acurácia", "Kappa", "F1-macro"],
       [[p_, c_, int(g(gr, cm).n), float(g(gr, cm).acuracia), float(g(gr, cm).kappa), float(g(gr, cm).f1_macro)]
        for p_, c_, gr, cm in an])

texto("4. Distribuição dos rótulos (negativo / neutro / positivo)", bold=True, size=12, color="1F4E78")
L = []
for nome, gr, cm, _ in pares:
    r = g(gr, cm)
    L.append([nome] + [int(x) for x in r["ref_neg/neu/pos"].split("/")] + [int(x) for x in r["pred_neg/neu/pos"].split("/")])
tabela(["Conjunto", "Gold\nnegativo", "Gold\nneutro", "Gold\npositivo", "Modelo\nnegativo", "Modelo\nneutro",
        "Modelo\npositivo"], L)

texto("5. Matrizes de confusão do BERTimbau v2 (linhas = gold, colunas = modelo)", bold=True, size=12, color="1F4E78")
for nome, gr in [("Grupo A", "A"), ("Grupo B", "B")]:
    d = gp[gp.grupo == gr]
    cmx = confusion_matrix(d.GOLD, d.modelo, labels=ROT)
    texto(nome, bold=True)
    tabela(["gold \\ modelo"] + ROT, [[ROT[i]] + [int(v) for v in cmx[i]] for i in range(3)])

texto("6. Desempates (casos em que os dois anotadores divergiram ou um deixou em branco)", bold=True, size=12,
      color="1F4E78")
L = []
for nome, gr, n1, n2 in [("Grupo A", "A", "Bruna", "Othon"), ("Grupo B", "B", "Gabriela", "Frederico")]:
    d = gp[(gp.grupo == gr) & gp.DESEMPATE.notna()]
    r = g(gr, f"modelo x desempate {gr} (só divergentes, n={len(d)})")
    L.append([nome, len(d), f"{n1}: {int((d.DESEMPATE == d.anotador1).sum())} · {n2}: {int((d.DESEMPATE == d.anotador2).sum())}"
              f" · outro: {int(((d.DESEMPATE != d.anotador1) & (d.DESEMPATE != d.anotador2)).sum())}",
              int(d.anotador1.isna().sum() + d.anotador2.isna().sum()), float(r.acuracia), float(r.kappa)])
tabela(["Conjunto", "Casos\ndesempatados", "Desempate ficou com", "Um anotador\nem branco",
        "Modelo × desempate\nacurácia", "Modelo × desempate\nkappa"], L)
texto("Lista completa na aba 'Desempates'.", italic=True, color="595959")
lin[0] += 1

texto("Conclusões", bold=True, size=12, color="1F4E78")
for t_ in [
    "• Na base de teste, o BERTimbau v2 é o melhor modelo (F1-macro 0,778).",
    "• Gold antigo: o modelo concorda com o gold tanto quanto os anotadores entre si (kappa 0,669 × 0,667).",
    "• Grupos A e B (desempate do professor): o modelo fica abaixo dos humanos (kappa 0,297 × 0,755 e 0,435 × 0,551).",
    "• Todos os golds juntos: acurácia 0,650, kappa 0,405 (moderado).",
    "• Nos 45 desempates o professor tendeu a polarizar (13 positivos, 16 negativos, 16 neutros) e o modelo, treinado "
    "com o critério v2, puxa esses casos limítrofes para neutro (kappa -0,200 no A e 0,124 no B, só divergentes).",
    "• Nos textos com consenso dos dois anotadores, o resultado não muda (A 0,619/0,397; B 0,775/0,584).",
    "• Erros entre polos opostos são raros; o erro dominante é polo → neutro (39 positivos no gold A+B, modelo previu 12)."]:
    texto(t_)

ws.column_dimensions["A"].width = 40
for col in "BCDEFGHIJK":
    ws.column_dimensions[col].width = 17


def aba(nome, df, larga=("COMENTARIO", "texto")):
    w = wb.create_sheet(nome)
    w.append(list(df.columns))
    for r in df.itertuples(index=False):
        w.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in r])
    for c in w[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), AZUL
        c.alignment = Alignment(wrap_text=True)
    w.freeze_panes = "A2"
    w.auto_filter.ref = w.dimensions
    for j, col in enumerate(df.columns, 1):
        w.column_dimensions[get_column_letter(j)].width = 70 if col in larga else 16
        if col in larga:
            for r in range(2, w.max_row + 1):
                w.cell(r, j).alignment = Alignment(wrap_text=True, vertical="top")
    return w


dz = gp[gp.DESEMPATE.notna()].copy()
dz["anotador 1"] = dz.grupo.map({"A": "Bruna", "B": "Gabriela"}) + ": " + dz.anotador1.fillna("(em branco)")
dz["anotador 2"] = dz.grupo.map({"A": "Othon", "B": "Frederico"}) + ": " + dz.anotador2.fillna("(em branco)")
dz = dz[["grupo", "ID", "anotador 1", "anotador 2", "DESEMPATE", "modelo"]] \
    .rename(columns={"DESEMPATE": "DESEMPATE (professor) = GOLD", "modelo": "BERTIMBAU_V2"})
dz["modelo = desempate"] = dz["DESEMPATE (professor) = GOLD"] == dz.BERTIMBAU_V2
w = aba("Desempates", dz)
for r in range(2, w.max_row + 1):
    c = w.cell(r, dz.columns.get_loc("modelo = desempate") + 1)
    c.fill = PatternFill("solid", fgColor="C6EFCE" if c.value else "FFC7CE")
    w.cell(r, dz.columns.get_loc("DESEMPATE (professor) = GOLD") + 1).font = Font(bold=True)

aba("Golds - métricas", gm)
cols = ["ID", "anotador1", "anotador2", "DESEMPATE", "GOLD", "consenso", "modelo"]
a = gp[gp.grupo == "A"][cols].rename(columns={"anotador1": "BRUNA", "anotador2": "OTHON", "modelo": "BERTIMBAU_V2"})
b = gp[gp.grupo == "B"][cols].rename(columns={"anotador1": "GABRIELA", "anotador2": "FREDERICO", "modelo": "BERTIMBAU_V2"})
for nome, df in [("Predições grupo A", a), ("Predições grupo B", b)]:
    df = df.assign(acertou=df.GOLD == df.BERTIMBAU_V2)
    w = aba(nome, df)
    k = df.columns.get_loc("acertou") + 1
    for r in range(2, w.max_row + 1):
        c = w.cell(r, k)
        c.fill = PatternFill("solid", fgColor="C6EFCE" if c.value else "FFC7CE")

out = RAIZ / "resultados" / "resultados_completos.xlsx"
wb.save(out)
print(out)
