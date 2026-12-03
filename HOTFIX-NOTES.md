# Hotfix notes

## gpt-4o-mini → gpt-6-luna

OpenAI is shutting down `gpt-4o` and `gpt-4o-mini` on Jan 14, 2027. Every chat model in the
course code now uses `gpt-6-luna`. Embeddings stay on `text-embedding-3-small` (not deprecated).

`gpt-6-luna` is a reasoning model. Every call passes `reasoning_effort="none"` so it stays fast
and cheap and accepts `temperature`. Leave it out and you pay for hidden reasoning tokens.

### What the videos show vs what the code has now

| File | In the video | In the code now |
|---|---|---|
| `lang_test.py` | `init_chat_model("gpt-4o-mini")` (and the commented `ChatOpenAI` / `init_chat_model(...)` variants) | `init_chat_model("gpt-6-luna", reasoning_effort="none")`; commented variants updated the same way |
| `vector_db_llm.py` | `client.chat.completions.create(model="gpt-4o-mini", ...)` | `model="gpt-6-luna", reasoning_effort="none"` |
| `vector_db_llm_lang_chain.py` | `init_chat_model("gpt-4o-mini")` | `init_chat_model("gpt-6-luna", reasoning_effort="none")` |
| `pinecone_db_llm_lang_chain.py` | `ChatOpenAI(api_key=..., model="gpt-4o-mini")` | `ChatOpenAI(api_key=..., model="gpt-6-luna", reasoning_effort="none")` |
| `raw_emb.py` | commented chat example with `gpt-4o-mini` | commented example now `gpt-6-luna` + `reasoning_effort="none"` (embedding code unchanged) |
| `pg_vector_section/5-langchain/04_rag_chain.py` | `ChatOpenAI(model="gpt-4o-mini", temperature=0)` | `ChatOpenAI(model="gpt-6-luna", reasoning_effort="none", temperature=0)` |
| `pg_vector_section/6-supabase/03_production_example.py` | `Config.chat_model = "gpt-4o-mini"` | `Config.chat_model = "gpt-6-luna"`, new `Config.reasoning_effort = "none"` passed to `ChatOpenAI` |
| `README.md` | "now using `gpt-4o-mini`" | "now using `gpt-6-luna`" |

Answers read a little differently from the ones on screen. Same retrieval, a newer model writing the answer.

If you call the raw OpenAI SDK yourself: `gpt-6-luna` rejects `stop`, and wants
`max_completion_tokens` instead of `max_tokens`. LangChain's `max_tokens` is mapped for you.

### Tested
- Live against the OpenAI API: `lang_test.py`, `vector_db_llm.py`, `vector_db_llm_lang_chain.py`,
  `raw_emb.py`, `pinecone_db_llm_lang_chain.py` (against the existing Pinecone index).
- `04_rag_chain.py`: chain run end to end with a Chroma store standing in for Postgres.
- `03_production_example.py`: import-checked, and its exact LLM config run live. Not run
  end to end against Supabase.

## `chroma_openai_emb.py`: collection renamed to `my_story_openai`

`chroma_persist.py` and `chroma_openai_emb.py` both write to `./db/chroma_persist`. They used to share
the collection name `my_story`. Chroma 1.x records the embedding function in each collection's
configuration, so after `chroma_persist.py` creates `my_story` with the default embedding function,
running `chroma_openai_emb.py` fails:

```
ValueError: An embedding function already exists in the collection configuration, and a new one is provided.
```

The OpenAI example now uses its own collection, `my_story_openai`. The video shows `"my_story"`.
Use the new name. Everything else in the lesson is unchanged.

If you already hit the error, either pull this change or delete the `db/` folder and run the script again.

### Tested
- Chroma 1.5.9: `chroma_persist.py` → `chroma_openai_emb.py` → `chroma_openai_emb.py` → `chroma_persist.py`.
  All four runs succeed and return the expected top match (Microsoft for the persist query, the
  Turing Test document for the OpenAI query). Before the fix, the second step raised the error above.

## `vector_db_llm_lang_chain.py`: re-running no longer duplicates the vector store

`Chroma.from_documents()` gives every chunk a new random ID on each run. Running the script a second
time added another full copy of the 233 chunks (466 after two runs, 699 after three), and the
retriever started returning the same passage twice, crowding out other evidence.

Two small changes fix it:

- The loaded documents are sorted by file path. `DirectoryLoader` returns files in filesystem order,
  which can differ between machines.
- `from_documents()` now receives stable IDs (`chunk_0`, `chunk_1`, …). A re-run updates the same
  records instead of adding new ones.

The video shows the version without these two lines. If your `db/chroma_db_real_world` folder already
has duplicates, delete it and run the script once.

### Tested
- Original script, run twice: 233 → 466 stored chunks.
- Fixed script, run twice: 233 → 233. Both runs answer the Databricks question correctly.
