# Run the Kudrat Companion web demo

Ask a question in English or Hindi written in Roman script, then select **Inspect sources** to see the passages behind the answer. The repository includes the search index. You need an internet connection for the first model download.

Clone or download the repository. Open a terminal in the folder containing `requirements-local.txt`.

## 1. Install for your laptop

**Mac with Apple Silicon (M-series)** — Use Terminal and the arm64 version of Python 3.12. If you need the compiler tools, run `xcode-select --install` and let the installer finish first.

```bash
python3.12 -m venv .venv/runtime
source .venv/runtime/bin/activate
CMAKE_ARGS="-DGGML_METAL=ON" python -m pip install -r requirements-local.txt
```

**Windows 10 or 11 (x64)** — Use PowerShell and 64-bit Python 3.12 with the Python launcher. For a source build, install Visual Studio Build Tools with **Desktop development with C++**. The second command makes the environment available in this PowerShell window without changing the script execution policy. [Compiler setup](https://github.com/abetlen/llama-cpp-python#installation)

```powershell
py -3.12 -m venv .venv/runtime
$env:Path = "$PWD\.venv\runtime\Scripts;$env:Path"
python -m pip install -r requirements-local.txt
```

**Linux CPU** — Use the Mac commands with Python 3.12 and omit `CMAKE_ARGS="-DGGML_METAL=ON"`.

## 2. Download the models once

Run these four commands in the same terminal on Mac, Windows, or Linux. They download the 4-bit generator, its tokenizer, the embedding model, and the reranker into the folders the app reads.

```text
hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf --local-dir data/processed/models
hf download Qwen/Qwen3-8B --include "tokenizer*" "config.json" "vocab.json" "merges.txt" "*.jinja" --local-dir data/processed/models/Qwen3-8B
hf download Qwen/Qwen3-Embedding-0.6B --include "*.safetensors" "*.json" "*.txt" "*.jinja" --local-dir data/processed/models/Qwen3-Embedding-0.6B
hf download Qwen/Qwen3-Reranker-0.6B --include "*.safetensors" "*.json" "*.txt" "*.jinja" --local-dir data/processed/models/Qwen3-Reranker-0.6B
```

## 3. Start the demo

Run the command for your platform from the repository folder. This is the only step to repeat on later visits.

| Platform | Launch command |
|---|---|
| Mac or Linux | `.venv/runtime/bin/python -m kudrat.web --runtime local` |
| Windows PowerShell | `.\.venv\runtime\Scripts\python.exe -m kudrat.web --runtime local` |

Wait for **Companion ready**, then open **http://127.0.0.1:8765**. Keep the terminal open while chatting. Press **Ctrl+C** to stop.

Local mode uses Apple Silicon acceleration when available and CPU inference on Windows or Linux. It loads one model at a time to reduce memory use. Native Windows operation and performance on an 8 GB M2 Mac still need end-to-end testing.

## Optional NVIDIA GPU or cluster setup

For a BF16-capable NVIDIA GPU with enough VRAM for all three models, create a Python 3.12 environment and install CUDA-enabled PyTorch matching the version in `requirements.txt`. With that environment active, run:

```text
python -m pip install -r requirements.txt
python -m kudrat.web
```

This mode downloads the full checkpoints on first use. For an offline GPU node, first download the full Hugging Face repositories for `Qwen/Qwen3-8B`, `Qwen/Qwen3-Embedding-0.6B`, and `Qwen/Qwen3-Reranker-0.6B` to shared storage. Set `KUDRAT_MODEL_DIR` to the directory containing those three model folders.

On SLURM, launch inside your GPU allocation. If VS Code is connected to the login node, run `python -m kudrat.slurm_forward --job JOB_ID` in a second login-node terminal and forward port `8765` in **Ports**. [Cluster allocation and forwarding guide](README.md#run-on-the-cluster)
