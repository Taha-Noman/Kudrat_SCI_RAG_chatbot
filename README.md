# Kudrat knowledge companion

[Web demo setup and launch guide](README_WEB_DEMO.md)

A retrieval-augmented knowledge companion for English, Roman Hindi, and Hinglish questions about spinal cord injury in India. The public-source corpus is temporary development data.

**Built with Meta Llama 3.**

## Architecture

| Stage | Implementation |
|---|---|
| Prepare | The SCI builder groups source text by section and writes passages with source metadata. |
| Translate and index | Qwen3-8B translates Hindi sections into English. English originals pass through. Qwen3-Embedding-0.6B embeds the English passages. A single local NumPy index stores normalized vectors, English text, originals, and metadata. |
| Route | Qwen3-8B classifies the latest message and detects its language. The app gives a fixed, sourced reply for emergencies. |
| Retrieve | Qwen3-8B converts English, Roman Hindi, or mixed input into a standalone English query. Follow-ups can use up to three retained medical exchanges. The embedding adapter applies the retrieval instruction. Cosine search selects up to 30 passages. |
| Rerank and answer | Qwen3-Reranker-0.6B scores the English query and English passages. Meta Llama 3 8B Instruct receives the original question and up to five original passages with references. The prompt requests the user's language style, citations, uncertainty when evidence is insufficient, and attention to source dates and revisions. |
| Inspect | Uncited answers receive a second Qwen classification and pass only with an explicit non-medical classification. The CLI checks citation IDs against supplied evidence and rejects Devanagari in answer text. Inspection mode shows the English query and passage IDs. Citation membership alone cannot establish factual support. |

`kudrat/models.py` loads the Llama answer model and the three Qwen models. `kudrat/pipeline.py` builds and reads the index, runs retrieval, and checks responses. `kudrat/web.py` exposes the browser interface, and `kudrat/__main__.py` exposes the command-line interface.

## Data layout

| File or folder | Purpose |
|---|---|
| `data/sci_source_registry.json` | URLs and metadata for collecting SCI sources |
| `data/processed/sci_english_index.npz` | Bundled NumPy index with original passages, English text, source metadata, and normalized vectors |
