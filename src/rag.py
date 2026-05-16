import os
import math
import string
import unicodedata
from collections import Counter
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Documentos de exemplo sobre Campina Grande, PB.

DOCUMENTOS = [
    {
        "id": 1,
        "titulo": "Histórico de Campina Grande",
        "texto": (
            "Campina Grande é um município brasileiro no estado da Paraíba. "
            "Foi fundada em 1697 por Teodósio de Oliveira Ledo, que estabeleceu o primeiro "
            "aldeamento às margens do açude onde hoje é o Açude Velho. "
            "O município se tornou um importante polo comercial no século XIX, "
            "especialmente no ciclo do algodão, sendo chamada de 'Liverpool brasileira' "
            "devido à intensa atividade no comércio de algodão. "
            "Em 1907 foi inaugurada a linha férrea que ligava a cidade ao litoral, "
            "impulsionando ainda mais seu crescimento econômico. "
            "Campina Grande foi elevada à categoria de cidade em 1864."
        ),
    },
    {
        "id": 2,
        "titulo": "Geografia e Clima",
        "texto": (
            "Campina Grande está localizada no Planalto da Borborema, a uma altitude média "
            "de 550 metros acima do nível do mar. "
            "A cidade dista cerca de 130 km da capital João Pessoa. "
            "O clima é semiárido brando, com temperaturas médias entre 18°C e 27°C. "
            "O município possui área de 594 km² e faz parte da mesorregião Agreste Paraibano."
        ),
    },
    {
        "id": 3,
        "titulo": "Economia e Tecnologia",
        "texto": (
            "Campina Grande é considerada um dos maiores polos tecnológicos do Nordeste. "
            "A cidade abriga a UFCG e a UEPB, formando profissionais de TI e engenharia. "
            "O Parque Tecnológico da Paraíba é referência em inovação. "
            "O setor de serviços é o mais representativo da economia local."
        ),
    },
    {
        "id": 4,
        "titulo": "O Maior São João do Mundo",
        "texto": (
            "Campina Grande sedia o Maior São João do Mundo, festa junina realizada em junho. "
            "O evento acontece no Parque do Povo e dura cerca de 30 dias. "
            "Atrai milhões de turistas e movimenta fortemente a economia local."
        ),
    },
]

# Tratamento das palavras: remoção de acentos, pontuação e stopwords.

STOPWORDS = {
    "que", "para", "com", "uma", "das", "dos", "nos", "nas",
    "por", "ser", "sua", "seu", "sao", "são", "como",
    "mais", "muito", "muitos", "muitas",
    "sobre", "entre", "tambem", "também",
    "foi", "sendo", "onde", "esta", "está"
}

def remover_acentos(texto: str) -> str:
    return ''.join(
        c for c in unicodedata.normalize('NFD', texto)
        if unicodedata.category(c) != 'Mn'
    )

def tokenizar(texto: str) -> list[str]:
    """Tokenização normalizada: lowercase, sem acento, sem pontuação e sem stopwords."""
    
    texto = texto.lower()
    texto = remover_acentos(texto)
    texto = texto.translate(str.maketrans("", "", string.punctuation))
    
    tokens = texto.split()
    
    tokens_filtrados = [
        t for t in tokens
        if len(t) > 2 and t not in STOPWORDS
    ]
    
    return tokens_filtrados


# TF-IDF é uma técnica de ponderação que avalia a importância de um termo em um documento, levando em conta sua frequência no documento (TF) e sua raridade na coleção (IDF). Quanto mais raro o termo, maior seu peso.

def construir_indice(docs: list[dict]) -> tuple:
    N = len(docs)
    indice = {}

    df = Counter()
    corpus_tokens = []

    #Conta em quantos documentos cada termo aparece (DF)
    for doc in docs:
        tokens = tokenizar(doc["titulo"] + " " + doc["texto"])
        corpus_tokens.append(tokens)
        for t in set(tokens):
            df[t] += 1

    for doc, tokens in zip(docs, corpus_tokens):
        tf = Counter(tokens)
        total = len(tokens)
        vetor = {}

        for termo, freq in tf.items():
            # frequência relativa do termo no documento
            tf_val = freq / total
            # quanto mais raro o termo, maior o IDF
            # TERMO COMUM, idf baixo; TERMO RARO, idf alto
            idf_val = math.log((N + 1) / (df[termo] + 1)) + 1
            # vetor final do documento: tf * idf
            vetor[termo] = tf_val * idf_val

        indice[doc["id"]] = vetor

    return indice, df, N


def buscar(query: str, indice: dict, docs: list[dict], df: Counter, N: int, top_k: int = 3):
    tokens_query = tokenizar(query)
    #Quanto mais termos da pergunta aparecem no doc,
    #e quanto mais relevantes esses termos são,
    #maior o score.
    scores = {}

    for doc_id, vetor in indice.items():
        score = 0.0
        for termo in tokens_query:
            if termo in vetor:
                idf_val = math.log((N + 1) / (df[termo] + 1)) + 1
                score += vetor[termo] * idf_val
        if score > 0:
            scores[doc_id] = score

    # Ordena do termo mais relevante para o menos.
    ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    resultados = []
    for doc_id, score in ranking[:top_k]:
        doc = next(d for d in docs if d["id"] == doc_id)
        resultados.append({**doc, "score": round(score, 4)})

    #retorna os top_k documentos mais relevantes para a pergunta, junto com seus scores.
    #por padrão, top-3
    return resultados


# GROQ

# Transforma os documentos recuperados em texto contínuo.
# será enviado como contexto para o modelo de linguagem.
def formatar_contexto(docs_recuperados):
    partes = []
    for doc in docs_recuperados:
        partes.append(f"[{doc['titulo']}]\n{doc['texto']}")
    return "\n\n".join(partes)

# Aqui ocorre o Augmented Generation:
# o modelo de linguagem recebe a pergunta do usuário e o contexto formatado dos documentos recuperados.
def gerar_resposta(pergunta, contexto, client, historico):

    # reduzindo alucinações: o modelo só pode responder com base no contexto fornecido.
    system_prompt = f"""Você é um assistente especialista em Campina Grande.
Responda apenas com base no contexto abaixo.
Se não encontrar a resposta, diga que não encontrou na base.

--- CONTEXTO ---
{contexto}
----------------"""

    mensagens = [{"role": "system", "content": system_prompt}]
    mensagens += historico
    mensagens.append({"role": "user", "content": pergunta})

    resposta = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1024,
        messages=mensagens,
    )

    return resposta.choices[0].message.content


#  PIPELINE RAG 

# Executa:
# Retrieve
# Augment
# Generate
def pipeline_rag(pergunta, indice, df, N, client, historico):

    docs_relevantes = buscar(pergunta, indice, DOCUMENTOS, df, N, top_k=3)

    contexto = formatar_contexto(docs_relevantes)

    resposta = gerar_resposta(pergunta, contexto, client, historico)

    return resposta, docs_relevantes


# def main()

def main():

    print("\nRAG — Campina Grande (Versão Melhorada)")
    print(f"Base: {len(DOCUMENTOS)} documentos")

    if not GROQ_API_KEY:
        print("⚠️ GROQ_API_KEY não encontrada.")
        return

    client = Groq()

    print("\nConstruindo índice...")
    indice, df, N = construir_indice(DOCUMENTOS)
    print(f"{len(df)} termos únicos indexados.")

    historico = []

    print("\nDigite 'sair' para encerrar.\n")

    while True:
        pergunta = input("Você: ").strip()

        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando... 👋")
            break

        resposta, docs = pipeline_rag(pergunta, indice, df, N, client, historico)

        print("\nResposta:")
        print(resposta)
        print()

        historico.append({"role": "user", "content": pergunta})
        historico.append({"role": "assistant", "content": resposta})

        if len(historico) > 20:
            historico = historico[-20:]


# main

if __name__ == "__main__":
    main()