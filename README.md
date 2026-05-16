# RAG — Campina Grande (Aula)

Pequeno projeto didático que demonstra um pipeline RAG (Retrieval-Augmented Generation) simples:
- índice TF-IDF local para recuperação de documentos
- geração de resposta com cliente Groq usando o contexto recuperado

**Visão geral**

O script principal é [src/rag.py](src/rag.py) — ele mantém um conjunto de documentos (`DOCUMENTOS`), constrói um índice TF-IDF simples, recupera os documentos mais relevantes para a pergunta do usuário e envia contexto + pergunta ao cliente Groq para gerar a resposta.

**Arquivos importantes**
- **Script principal**: [src/rag.py](src/rag.py)
- **Arquivo de configuração**: [.env](.env) — contém a variável `GROQ_API_KEY`
- **Dependências**: [requirements.txt](requirements.txt)

**Pré-requisitos**
- **Python**: `>=3.10` (recomendado `3.11+`)
- **Conta/Chave Groq**: é necessária uma chave de API para o cliente Groq (`GROQ_API_KEY`).

**Instalação (passo a passo)**

1. Abra o terminal na pasta do projeto.

2. Crie e ative um ambiente virtual:

Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows (cmd.exe):
```cmd
python -m venv venv
.\venv\Scripts\activate
```

Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Crie o arquivo `.env` na raiz do projeto com a sua chave Groq:

```
GROQ_API_KEY=YOUR_GROQ_API_KEY
```

5. Execute o script:

```bash
python src/rag.py
```

Digite perguntas no prompt. Use `sair` para encerrar.

**Como o código funciona (resumo rápido)**
- **tokenizar(texto)**: normaliza, remove acentos e pontuação, aplica stopwords.
- **calcular_tf(docs)**: constrói vetores TF-IDF por documento e retorna `indice`, `df`, `N`.
- **buscar(query, indice, docs, df, N)**: calcula score dos documentos para a `query` e retorna os top-k.
- **formatar_contexto(docs_recuperados)**: monta o contexto que será passado ao LLM.
- **gerar_resposta(pergunta, contexto, client, historico)**: usa `client.chat.completions.create(...)` para gerar a resposta.
- **pipeline_rag(...)**: integra recuperação e geração.

**Depuração / Erros comuns**
- **ModuleNotFoundError**: ative o `venv` e rode `pip install -r requirements.txt`.
- **GROQ_API_KEY não encontrada**: verifique que `.env` existe e está na raiz; o script usa `load_dotenv(find_dotenv())`, então o `.env` pode estar em um diretório acima, desde que seja encontrado na árvore.
- **Falhas de API (401/403)**: confirme a chave e o acesso à Internet.

**Boas práticas**
- Não commite o arquivo `.env`. Adicione-o ao `.gitignore`:

```bash
echo ".env" >> .gitignore
echo "venv/" >> .gitignore
```

**Sugestões para exercícios**
- Adicionar mais documentos ao array `DOCUMENTOS` e observar mudanças nas respostas.
- Trocar o mecanismo de recuperação (ex.: embeddings + semelhança) em vez de TF-IDF.
- Substituir o cliente Groq por outro provedor (OpenAI, etc.) para comparar respostas.
- Buscar respostas em outros tipos de registros (PDFs, BBs, APIs) 
