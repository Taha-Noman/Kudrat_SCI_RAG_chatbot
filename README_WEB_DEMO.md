# Run the Kudrat Companion web demo

The demo answers questions about living with spinal cord injury in India. Users can type in English or in Hindi using Roman script. The browser shows the answer, the English search query, and the source passages used to generate the reply.

Meta Llama 3 8B Instruct generates answers. Qwen handles routing, query rewriting, embedding, and reranking. The server needs Python 3.12 and one NVIDIA GPU with CUDA, BF16 support, and enough free VRAM for all four checkpoints. Use a 48 GB GPU such as an RTX A6000.

- **Local Linux GPU.** Run the commands below in a local Bash terminal. Skip the Slurm allocation.
- **Local Windows GPU.** Use a Linux terminal in WSL 2 with GPU access, then follow the same commands. [Enable CUDA in WSL 2](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl)
- **Slurm GPU cluster.** Set up the project on shared storage and start the server inside a GPU allocation. The browser can run on your own computer.

## 1. Set up the environment

Clone the project using its GitHub URL. Run the remaining commands from the root of that clone. On a cluster, choose a directory shared by the login and compute nodes.

```bash
git clone https://github.com/Taha-Noman/Kudrat_SCI_RAG_System.git
cd Kudrat_SCI_RAG_System
python3.12 -m venv .venv/runtime
.venv/runtime/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv/runtime/bin/python -m pip install -r requirements.txt
```

The example installs the CUDA 12.6 build. Use a CUDA-enabled PyTorch 2.7.1 build compatible with your GPU and NVIDIA driver. For a GPU that requires CUDA 12.8, replace `cu126` with `cu128`. Skip installation if your environment already has a working CUDA runtime. [PyTorch 2.7.1 builds](https://pytorch.org/get-started/previous-versions/#v271)

## 2. Set up the models

The clone includes the ready-to-use knowledge index at `data/processed/sci_english_index.npz`. It contains the passage text, source metadata, and vectors used by the demo.

Use staged copies of the four checkpoints if available. To download the weights, request access to Meta Llama 3 8B Instruct and authenticate with the same Hugging Face account. [Llama model page](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)

```bash
.venv/runtime/bin/hf auth login
```

With Hugging Face access on the GPU machine, the app downloads and caches the checkpoints on first launch. For an offline GPU node, run these downloads on an internet-connected machine from a project directory on shared storage.

```bash
for model in Qwen/Qwen3-8B Qwen/Qwen3-Embedding-0.6B Qwen/Qwen3-Reranker-0.6B meta-llama/Meta-Llama-3-8B-Instruct; do
  .venv/runtime/bin/hf download "$model" \
    --local-dir "data/processed/models/${model##*/}" || break
done
```

## 3. Start the server on the GPU

**Slurm only.** From the project directory on the login node, request an interactive GPU shell. Replace `A6000` with a GPU partition available on your cluster.

```bash
srun -p A6000 --gres=gpu:1 --cpus-per-task=2 --mem=48G -t 01:00:00 --pty bash
```

On a local GPU machine or inside the allocated shell, run the following from the repository root. It checks that PyTorch sees a CUDA GPU with BF16 support.

```bash
.venv/runtime/bin/python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "CUDA GPU with BF16 support required"; print(torch.cuda.get_device_name())'
```

For automatic Hugging Face downloads, run `unset KUDRAT_MODEL_DIR`. For staged models, set it to the parent of the four checkpoint folders.

```bash
export KUDRAT_MODEL_DIR="$PWD/data/processed/models"
```

Start the demo and keep this terminal open.

```bash
.venv/runtime/bin/python -B -m kudrat.web --port 8765
```

Wait for `Companion ready at http://127.0.0.1:8765`. The server prints this after loading the index and all four models.

## 4. Open the demo

- **Local GPU.** Open `http://127.0.0.1:8765` in your browser.
- **VS Code connected directly to the compute node.** In **Ports**, forward port `8765` and open its **Forwarded Address**.
- **VS Code connected to a SLURM login node.** The server listens on the compute node's loopback interface. Open a second terminal on the **login node**, enter the same repository directory, and run the commands below. Replace `JOB_ID` with the ID of the running demo allocation shown by the first command.

```bash
squeue --me
.venv/runtime/bin/python -m kudrat.slurm_forward --job JOB_ID --port 8765
```

Keep the bridge running. In VS Code's **Ports** panel, forward `8765` on the login node and open the displayed address. This path works through the job allocation when direct SSH to the compute node is unavailable.

### SSH tunnel

If your cluster allows SSH to the compute node through the login node, run `hostname` in the allocated GPU shell to find the compute node. Then run this on your own computer with your cluster username and hostnames.

```bash
ssh -N -J YOUR_USERNAME@LOGIN_HOST -L 8765:127.0.0.1:8765 YOUR_USERNAME@COMPUTE_NODE
```

Keep the tunnel open and visit `http://127.0.0.1:8765` in your browser.

## 5. Confirm it works

Ask “Meri wheelchair ka pahiya toot gaya hai. Ise theek karwane ke liye kisse baat karun?” Select **Inspect sources** to see the English query and the passages supplied to the answer model. Use **New chat** to start a separate conversation.

If the browser keeps loading, check for the ready message and verify the job is still running. From a second terminal on the server host, or on the login node with the bridge running, try `curl -fsS http://127.0.0.1:8765/api/info`. A JSON response with passage and source counts confirms the server is reachable from that terminal. If it succeeds, check the host and forwarded address in VS Code.

To finish, press Ctrl+C in the server and bridge terminals. Exit the interactive GPU shell to release the allocation.
