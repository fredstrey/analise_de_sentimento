"""
Pergunta (question) enviada à OpenAI Decisions API para rotular o sentimento (versão v2).

Calibrada com revisão humana para não polarizar opiniões, conselhos e relatos: só é negativo ou positivo
o que tem emoção ou avaliação EXPLÍCITA e PREDOMINANTE do autor. Usada nos 50 mil textos da base v2.
(As versões testadas e descartadas estão em old/v2_auxiliar/scripts/perguntas_todas_versoes.py.)
"""

V2 = {
    "type": "choice",
    "name": "sentimento",
    "instructions": (
        "Classifique o sentimento expresso pelo AUTOR deste comentário do Reddit, considerando apenas "
        "emoção ou avaliação EXPLÍCITA e PREDOMINANTE. Opinião, conselho, recomendação, relato de experiência, "
        "pergunta, explicação técnica, discordância educada ou piada sem carga emocional clara são 'neutro', "
        "mesmo que mencionem problemas ou critiquem algo de passagem. Use 'negativo' ou 'positivo' só quando o tom "
        "predominante do autor for claramente negativo ou positivo. Sarcasmo e ironia contam pelo sentido real. "
        "Se houver mistura sem predominância, escolha 'neutro'."
    ),
    "choices": [
        {"value": "negativo", "description": "Tom predominante claramente negativo: raiva, frustração, desabafo, desprezo, deboche, sarcasmo hostil, pessimismo explícito."},
        {"value": "neutro", "description": "Sem emoção ou avaliação explícita predominante: informativo, conselho, opinião ponderada, relato, pergunta, piada leve, ou misto."},
        {"value": "positivo", "description": "Tom predominante claramente positivo: elogio, entusiasmo, gratidão, satisfação, encorajamento caloroso."},
    ],
}

PERGUNTAS = {"v2": V2}
