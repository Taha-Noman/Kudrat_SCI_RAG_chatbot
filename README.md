# Kudrat knowledge companion
A command-line RAG backend for English, Roman Hindi, and Hinglish questions about spinal cord injury in India. The public-source corpus is temporary development data.

For local Mac and Linux CPU setup, CUDA launch commands, and browser access, see [Run the web demo](README_WEB_DEMO.md).

## Architecture report

| Stage | Implementation |
|---|---|
| Prepare | The SCI builder groups source text by section and writes passages with source metadata. |
| Translate and index | Qwen3-8B translates Hindi sections into English. English originals pass through. Qwen3-Embedding-0.6B embeds the English passages. A single local NumPy index stores normalized vectors, English text, originals, and metadata. |
| Retrieve | Qwen3-8B converts English, Roman Hindi, or mixed input into a standalone English query using up to three recent turns. The embedding adapter applies the retrieval instruction. Cosine search selects up to 30 passages. |
| Rerank and answer | Qwen3-Reranker-0.6B scores the English query and English passages. Qwen3-8B receives the original question and up to five original passages with references. The prompt requests the user's language style, citations, uncertainty when evidence is insufficient, and attention to source dates and revisions. |
| Inspect | Uncited answers receive a second Qwen classification and pass only with an explicit non-medical classification. The CLI checks citation IDs against supplied evidence and rejects Devanagari in answer text. Inspection mode shows the English query and passage IDs. Citation membership alone cannot establish factual support. |

`kudrat/models.py` contains the three model adapters. `kudrat/pipeline.py` builds and reads the index, runs retrieval, and checks responses. `kudrat/__main__.py` exposes the build and chat commands. Conversations stay in process memory.

## Data layout

| File or folder | Purpose |
|---|---|
| `data/sci_source_registry.json` | URLs and metadata for collecting SCI sources |
| `data/raw/` | Source PDFs used by the SCI chunk builder |
| `data/source_collection/` | SCI collection and structured chunking scripts, dependencies and collection history |
| `data/processed/sci_source_documents.json` | Extracted full documents used by the SCI chunk builder |
| `data/processed/sci_source_review_manifest.csv` | Source review status |
| `data/processed/sci_recursive_chunks.json` | Earlier 729-chunk dataset |
| `data/processed/sci_english_index.npz` | Prepared index included for the CLI and web demo |
| `data/processed/sci_structured_chunks.json` | Current 217-chunk SCI dataset |
| `data/processed/sci_structured_chunks_build.log` | Per-source counts and deferred sections |

To regenerate the SCI chunks and their log from the repository root:

```bash
.venv/runtime/bin/python -B data/source_collection/build_sci_chunks.py > data/processed/sci_structured_chunks_build.log
```

## Run on the cluster

### Start a chat with the included index

From the cluster login terminal, request a one-hour GPU shell.

```bash
cd /path/to/RAIC_Repo
srun -p A6000 --gres=gpu:1 --cpus-per-task=2 --mem=32G -t 01:00:00 --pty bash
```

Once the GPU shell opens, start the CLI using the staged models and the included index at `data/processed/sci_english_index.npz`.

```bash
export KUDRAT_MODEL_DIR="$PWD/data/processed/models"
.venv/runtime/bin/python -m kudrat chat --inspect
```

At `You (/quit to exit)>`, enter a question in English, Roman Hindi, or Hinglish. The optional `--inspect` flag displays the English retrieval query and passage IDs. Type `/quit` to close the chat, then `exit` to release the GPU allocation.

### Rebuild after source or model changes

For maintainers with the structured passages available locally, from the project directory in the GPU shell, with `KUDRAT_MODEL_DIR` set as above, run:

```bash
.venv/runtime/bin/python -m unittest discover -s tests -v
.venv/runtime/bin/python -m kudrat build
```


The installed runtime uses Python 3.12, one BF16-capable GPU, BF16 weights, and batch size one. Oversized inputs raise a review error at the 8,192-token runtime budget. For a fresh environment, install `requirements.txt` with a CUDA-enabled PyTorch build. Leaving `KUDRAT_MODEL_DIR` unset resolves the approved model IDs via Hugging Face.

### Present the web demo

In the allocated GPU shell described above, run:

```bash
hostname
export KUDRAT_MODEL_DIR="$PWD/data/processed/models"
.venv/runtime/bin/python -B -m kudrat.web --port 8765
```

The first command prints your compute node. The second locates the staged models. The last loads the existing SCI index and all three models, then starts the private web server. Wait for “Companion ready”.

On your own computer, open a second terminal and replace the uppercase hostnames with your cluster login hostname and allocated compute node:

```bash
ssh -N -J YOUR_USERNAME@LOGIN_HOST -L 8765:127.0.0.1:8765 YOUR_USERNAME@COMPUTE_NODE
```

This tunnel requires SSH access to your allocated node through the login host. If your IDE is connected directly to that node, forwarding port 8765 in the IDE also works. Open **http://127.0.0.1:8765** on your computer and share that browser window with the partner. Stop the server and tunnel with Ctrl+C after the demo.

Click a sample question or type your own. Enter sends a question and Shift+Enter adds a line. “Inspect sources” shows the English search query and the five original passages for that reply, marking each source used in a citation. “New chat” clears the browser conversation. Each tab carries its own last three successful turns into the next request.

If VS Code is connected to the login node and compute-node SSH is unavailable, keep the demo running in its GPU shell. In a second terminal on the login node, run `squeue --me` to find the job ID. From the repository root, run `python -B -m kudrat.slurm_forward --job JOB_ID` with that ID. This uses a step inside your existing single-node allocation to serve the demo on login-node loopback. Forward port 8765 in VS Code and open the address shown in its Ports panel. The bridge exits with the allocation or when you press Ctrl+C in its terminal.
