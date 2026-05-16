import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from rag import DOCUMENTOS, tokenizar, construir_indice, buscar, formatar_contexto

# Tokenização

print("\n" + "="*50)
print("TESTE 1 — Tokenização")
print("="*50)

texto_exemplo = "Campina Grande é famosa pelo São João do Mundo!"
tokens = tokenizar(texto_exemplo)
print(f"Texto:  {texto_exemplo}")
print(f"Tokens: {tokens}")


# Construção do Índice TF-IDF

print("\n" + "="*50)
print("TESTE 2 — Construção do Índice TF-IDF")
print("="*50)

indice, df, N = construir_indice(DOCUMENTOS)
print(f"Documentos indexados : {N}")
print(f"Termos únicos        : {len(df)}")
print(f"Top-10 termos mais frequentes:")
for termo, freq in df.most_common(10):
    print(f"   '{termo}' aparece em {freq} doc(s)")


# Busca por Relevância 

print("\n" + "="*50)
print("TESTE 3 — Busca por Relevância")
print("="*50)

queries_teste = [
    "qual é a festa mais famosa de Campina Grande?",
    "história e fundação da cidade",
    "tecnologia e inovação",
]

for query in queries_teste:
    resultados = buscar(query, indice, DOCUMENTOS, df, N, top_k=2)
    print(f"\n🔍 Query: '{query}'")
    for r in resultados:
        print(f"   [{r['score']:.4f}] {r['titulo']}")


#  Formatação do Contexto 

print("\n" + "="*50)
print("TESTE 4 — Contexto para o LLM")
print("="*50)

docs_ex = buscar("São João festa junina", indice, DOCUMENTOS, df, N, top_k=2)
contexto = formatar_contexto(docs_ex)
print(f"Contexto gerado ({len(contexto)} chars):")
print("-" * 40)
print(contexto[:400] + "...")

print("\n\n✅ Todos os testes concluídos! O sistema de indexação está funcionando.")
print("   Agora configure sua GROQ_API_KEY e execute: python src/rag.py")
