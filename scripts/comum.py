"""
Funções compartilhadas do pipeline (normalização de texto, leitura de JSONL e filtros estruturais do Reddit).

Extraídas sem alteração de scripts/preparar_dados.py (pipeline v1, hoje em old/scripts/) para que os scripts
da v2 não dependam do código antigo. Qualquer mudança aqui altera a normalização usada em TODO o pipeline:
treino, rotulação e avaliação precisam usar exatamente a mesma função.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------------------
# Normalização
# --------------------------------------------------------------------------------------
RE_CODE_BLOCK = re.compile(r"```.*?```", re.S)
RE_INLINE_CODE = re.compile(r"`([^`\n]+)`")
RE_MD_LINK = re.compile(r"!?\[([^\]]*)\]\((?:[^()\s]|\([^()\s]*\))+\)")
RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
RE_USER = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{2,}")
RE_SUB = re.compile(r"(?<![\w/])/?r/([A-Za-z0-9_]{2,})")
RE_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
RE_QUOTE_LINE = re.compile(r"^\s*>.*$", re.M)
RE_EMPH = re.compile(r"(\*\*\*|\*\*|__|~~|\^)")
RE_SPOILER = re.compile(r">!(.*?)!<", re.S)
RE_HR = re.compile(r"^\s*([-*_]\s*){3,}$", re.M)
RE_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}.*$", re.M)
RE_INVISIVEIS = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")  # zero-width, marcas de direção, BOM, hífen suave
RE_ESPACOS = re.compile(r"[ \t ]+")
RE_MUITAS_QUEBRAS = re.compile(r"\n{3,}")
RE_REPETICAO = re.compile(r"(.)\1{5,}")  # "kkkkkkkkkkkk" -> "kkkkk"


def normalizar(texto: str) -> str:
    """
    Normalização conservadora: remove ruído de formatação, mas preserva sinais de sentimento
    (caixa, pontuação, emojis, risadas, gírias).
      - HTML entities (&amp;, &gt; ...) -> caracteres; Unicode NFC; remove caracteres invisíveis
      - remove linhas citadas ("> ...") -> são falas de outra pessoa, não do autor
      - blocos de código -> "[código]"; código inline -> conteúdo sem crases
      - [texto](url) -> texto; URLs soltas -> "[link]"
      - u/usuario -> "@usuario" (anonimização); /r/sub -> r/sub
      - remove marcação markdown (**, __, ~~, #, separadores de tabela/linha)
      - repetições de 6+ caracteres iguais reduzidas a 5
      - colapsa espaços e quebras de linha
    """
    t = html.unescape(html.unescape(texto or ""))
    t = unicodedata.normalize("NFC", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = RE_INVISIVEIS.sub("", t)
    t = RE_CODE_BLOCK.sub(" [código] ", t)
    t = RE_SPOILER.sub(r"\1", t)
    t = RE_QUOTE_LINE.sub("", t)
    t = RE_MD_LINK.sub(lambda m: m.group(1) or "[link]", t)
    t = RE_URL.sub("[link]", t)
    t = RE_USER.sub("@usuario", t)
    t = RE_SUB.sub(r"r/\1", t)
    t = RE_INLINE_CODE.sub(r"\1", t)
    t = RE_TABLE_SEP.sub("", t)
    t = RE_HR.sub("", t)
    t = RE_HEADER.sub("", t)
    t = RE_EMPH.sub("", t)
    t = "".join(c for c in t if c == "\n" or unicodedata.category(c)[0] != "C")
    t = RE_REPETICAO.sub(lambda m: m.group(1) * 5, t)
    t = RE_ESPACOS.sub(" ", t)
    t = "\n".join(linha.strip() for linha in t.split("\n"))
    t = RE_MUITAS_QUEBRAS.sub("\n\n", t)
    return t.strip()


# --------------------------------------------------------------------------------------
# Anonimização (aplicada aos dados publicados: treino.csv e teste.csv)
# --------------------------------------------------------------------------------------
# Ordem importa: e-mail antes de @menção; telefone antes de CPF (celular sem separador tem 11 dígitos, como CPF).
ANONIMIZACAO = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    ("telefone", re.compile(r"(?:\+?55[\s-]?)?\(?\b[1-9]{2}\)?[\s-]?9\d{4}[\s-]?\d{4}\b"
                            r"|\(?\b[1-9]{2}\)?[\s-][2-5]\d{3}-\d{4}\b"
                            r"|(?:wa\.me/)?\b55[1-9]{2}9?\d{8}\b"), "[telefone]"),
    ("cpf", re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"), "[cpf]"),
    ("mencao", re.compile(r"(?<![\w.])@(?!usuario\b)[A-Za-z0-9_][A-Za-z0-9_.]{1,}"), "@usuario"),
]


def anonimizar(texto: str, cont: Counter | None = None) -> str:
    """Troca e-mails, telefones, CPFs e @menções (de outras redes) por marcadores. u/usuario já sai da normalizar."""
    t = texto or ""
    for nome, rx, marcador in ANONIMIZACAO:
        t, n = rx.subn(marcador, t)
        if cont is not None and n:
            cont[nome] += n
    return t


def so_ruido(t: str) -> bool:
    """True se não sobrou conteúdo textual (só [link], [código], pontuação...)."""
    resto = re.sub(r"\[(link|código)\]|@usuario", "", t)
    return not re.search(r"\w", resto)


# --------------------------------------------------------------------------------------
# Leitura e filtros
# --------------------------------------------------------------------------------------
INVALIDOS = {"", "[deleted]", "[removed]", "[deleted by user]"}
AUTORES_EXCLUIDOS = {"AutoModerator"}


def ler_jsonl(path: Path, cont: Counter, chave: str):
    with open(path, "rb") as f:
        for linha in f:
            try:
                yield json.loads(linha)
            except json.JSONDecodeError:
                cont[f"{chave}:linha_json_invalida"] += 1


def extrair(item: dict, tipo: str, desde: int, cont: Counter) -> tuple[str, dict] | None:
    """Aplica os filtros estruturais e devolve (texto_bruto, metadados) ou None."""
    k = tipo
    cont[f"{k}:lidos"] += 1
    ts = int(float(item.get("created_utc") or 0))
    if ts < desde:
        cont[f"{k}:antes_do_periodo"] += 1
        return None
    if item.get("author") in AUTORES_EXCLUIDOS:
        cont[f"{k}:automoderator"] += 1
        return None
    if item.get("stickied") or item.get("distinguished") == "moderator":
        cont[f"{k}:fixado_ou_moderacao"] += 1
        return None

    if tipo == "comentario":
        if not str(item.get("parent_id", "")).startswith("t3_"):
            cont[f"{k}:depth_maior_que_0"] += 1
            return None
        corpo = (item.get("body") or "").strip()
        if corpo in INVALIDOS:
            cont[f"{k}:removido_ou_deletado"] += 1
            return None
        bruto = corpo
        post_id = item.get("link_id") or item.get("parent_id")
    else:
        if item.get("removed_by_category") or (item.get("selftext") or "").strip() in ("[deleted]", "[removed]"):
            cont[f"{k}:removido_ou_deletado"] += 1
            return None
        titulo = (item.get("title") or "").strip()
        corpo = (item.get("selftext") or "").strip()
        bruto = f"{titulo}\n\n{corpo}" if corpo else titulo
        post_id = item.get("name") or f"t3_{item['id']}"

    fullname = item.get("name") or (("t1_" if tipo == "comentario" else "t3_") + item["id"])
    meta = {
        "id": fullname,
        "subreddit": item.get("subreddit"),
        "tipo": tipo,
        "created_utc": ts,
        "data": datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d"),
        "post_id": post_id,
        "score": item.get("score"),
    }
    return bruto, meta
