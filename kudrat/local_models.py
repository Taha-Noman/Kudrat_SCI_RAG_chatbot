"""Memory-conscious web inference with one active model at a time."""
import gc
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .models import CHAT, EMBED, LIMIT, RANK, Models, generation_prompt, load

GGUF = 'Qwen3-8B-Q4_K_M.gguf'


class LocalModels(Models):
    def __init__(self):
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload
        except ImportError as exc:
            raise RuntimeError('Install requirements-local.txt before selecting --runtime local.') from exc

        default_root = Path(__file__).resolve().parents[1] / 'data/processed/models'
        root = Path(os.environ.get('KUDRAT_MODEL_DIR', default_root))
        self.paths = {name: root / name.split('/')[-1] for name in (CHAT, EMBED, RANK)}
        self.path = root / GGUF
        if not self.path.is_file():
            raise FileNotFoundError(f'Download Qwen/Qwen3-8B-GGUF/{GGUF} to {self.path}.')
        for name in (EMBED, RANK):
            if not any(self.paths[name].glob('*.safetensors')):
                raise FileNotFoundError(f'Download {name} to {self.paths[name]} before starting.')
        self.gt = AutoTokenizer.from_pretrained(self.paths[CHAT], local_files_only=True)
        self.llama = Llama
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.dtype = torch.float16 if self.device == 'mps' else torch.float32
        self.gpu_layers = -1 if self.device == 'mps' and llama_supports_gpu_offload() else 0
        self.active = None
        self._activate(CHAT)

    def _activate(self, name):
        # Thirty rerank calls reuse the same model. Switching stages releases it.
        if self.active == name:
            return
        if self.active == CHAT:
            self.generator.close()
            del self.generator
        elif self.active == EMBED:
            del self.embedding, self.et
        elif self.active == RANK:
            del self.ranker, self.rt
        self.active = None
        gc.collect()
        if self.device == 'mps':
            torch.mps.empty_cache()

        if name == CHAT:
            self.generator = self.llama(model_path=str(self.path), n_ctx=LIMIT,
                                        n_batch=128, n_gpu_layers=self.gpu_layers, verbose=False)
        elif name == EMBED:
            self.et, self.embedding = load(EMBED, AutoModel, self.device, self.dtype, path=self.paths[EMBED])
        else:
            self.rt, self.ranker = load(RANK, AutoModelForCausalLM, self.device, self.dtype, path=self.paths[RANK])
        self.active = name

    def generate(self, instruction, payload, budget):
        self._activate(CHAT)
        # Use the same non-thinking Qwen template and reserved answer budget as CUDA.
        prompt = generation_prompt(self.gt, instruction, payload)
        ids = self.generator.tokenize(prompt.encode('utf-8'), add_bos=False, special=True)
        if len(ids) + budget > LIMIT:
            raise ValueError(f'Generation prompt exceeds the {LIMIT}-token runtime budget.')
        choice = self.generator.create_completion(prompt=ids, max_tokens=budget,
                                                   temperature=0.0)['choices'][0]
        text = choice['text'].strip()
        if choice['finish_reason'] != 'stop' or not text:
            raise ValueError('Local generator returned incomplete or empty text.')
        return text

    def embed(self, text, query=False):
        self._activate(EMBED)
        return super().embed(text, query)

    def relevance(self, query, passage):
        self._activate(RANK)
        return super().relevance(query, passage)
