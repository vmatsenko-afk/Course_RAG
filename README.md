## 1. Load and chunk the PDFs

```powershell
.\.venv\Scripts\python.exe rag.py ingest
```

This command performs the entire ingestion sequence:

1. `PyPDFLoader` extracts text page by page from every PDF in `data`.
2. The loader retains the filename and physical page number, converted to 1-based numbering.
3. `RecursiveCharacterTextSplitter` creates chunks of up to 1,000 characters with 200 characters of overlap. Overlap helps retain context at boundaries. These sizes are characters, not tokens.
4. `OpenAIEmbeddings` converts the chunks into vectors using OpenAI's embedding API.
5. `FAISS.from_documents` builds a local vector index; `save_local` persists it to `storage`.

The three included manuals each have three pages with extractable text. The pipeline accepts any number of PDFs. Scanned image-only PDFs require OCR first. Blank pages are skipped; a document with no extractable text raises an error.

You can use another directory:

```powershell
.\.venv\Scripts\python.exe rag.py ingest --pdf-dir "C:\path\to\pdfs"
```

## 2. Retrieve the single most relevant chunk

```powershell
.\.venv\Scripts\python.exe rag.py query "How do I clean the coffee maker?" --trust-local-index
```

The script embeds the question with the saved embedding model and searches FAISS for the nearest chunk. It prints the passage, filename, page, and squared L2 distance. Smaller distance means greater similarity for the normalized vectors. The score is not a confidence percentage; an unrelated question still has a nearest result.

The `--trust-local-index` flag confirms that you created and trust the local index. LangChain's saved document store uses pickle; loading an untrusted pickle can execute code. Do not use this flag for an index downloaded from someone else.

Retrieve several chunks when a question may need more context:

```powershell
.\.venv\Scripts\python.exe rag.py query "How do I maintain the air purifier?" --k 3 --trust-local-index
.\.venv\Scripts\python.exe rag.py query "What safety precautions apply to the electric kettle?" --k 3 --trust-local-index
```

These are sample questions; actual retrieved passages depend on the source text.

## 3. Generate an answer to complete RAG

After setting `OPENAI_CHAT_MODEL` in `.env`:

```powershell
.\.venv\Scripts\python.exe rag.py query "How do I clean the coffee maker?" --k 3 --answer --trust-local-index
```

The script passes the retrieved passages to `ChatOpenAI`, requests an answer based only on those passages, and asks for numbered citations matching the printed results. It treats document text as reference data and asks the model to acknowledge insufficient evidence. Check generated answers against the cited passages; prompt instructions do not guarantee correctness. Questions are independent; this CLI does not maintain chat history.

## How data moves

```text
PDF files -> page text + metadata -> overlapping chunks
          -> OpenAI embeddings -> local FAISS index

Question -> OpenAI embedding -> FAISS similarity search -> source passages
         -> optional ChatOpenAI generation -> answer with citations
```

Ingestion makes document-embedding API calls. Each query makes a question-embedding call. `--answer` adds a generation call. Saved document embeddings are reused between queries.

## Updating the index and troubleshooting

Re-run `ingest` after changing PDFs, chunk settings, or the embedding model. It replaces the saved index. The saved embedding model is automatically reused for queries even if `.env` later changes. Keep `index.faiss`, `index.pkl`, and `embedding_model.txt` together in `storage`. Avoid querying while ingestion is writing these files.

- Missing `py`: install Python and reopen VS Code.
- Import failures: install dependencies with the same `.venv` Python that runs the script.
- Authentication or quota errors: check `.env`, API project permissions, and billing.
- Missing index: run `ingest` first.
- Weak retrieval: inspect extracted text, increase `--k`, refine the question, or change chunk settings and rebuild.

Dependency ranges in `requirements.txt` are compatibility constraints, not a tested lockfile. After a successful installation, record exact versions:

```powershell
.\.venv\Scripts\python.exe -m pip freeze > requirements-lock.txt
```

## Verification performed

- Python source syntax: passed AST parsing.
- Input files: all three copied successfully and parsed with pypdf.
- Each manual: three pages, with nonempty extracted text.
- Dependency installation, LangChain execution, FAISS execution, and live OpenAI calls: not run in this delivery. Your API key is required for the end-to-end run. No retrieval output or generated answer is claimed as tested.

## Official references

- [OpenAI vector embeddings](https://developers.openai.com/api/docs/guides/embeddings)
- [LangChain ChatOpenAI integration](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [LangChain FAISS implementation](https://github.com/langchain-ai/langchain-community/blob/main/libs/community/langchain_community/vectorstores/faiss.py)
