"""Model adapters for generation, embedding and reranking."""
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

CHAT = 'Qwen/Qwen3-8B'
LLAMA_CHAT = 'meta-llama/Meta-Llama-3-8B-Instruct'
EMBED = 'Qwen/Qwen3-Embedding-0.6B'
RANK = 'Qwen/Qwen3-Reranker-0.6B'
TASK = 'Given a question, retrieve passages that provide evidence to answer it.'
LIMIT = 8192


def location(name):
    root = os.environ.get('KUDRAT_MODEL_DIR')
    return str(Path(root) / name.split('/')[1]) if root else name


def load(name, cls):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This runtime requires a CUDA GPU with BF16 support.')
    path = location(name)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = cls.from_pretrained(path, dtype=torch.bfloat16).to('cuda').eval()
    return tokenizer, model


def checked(ids, label, reserve=0):
    if ids.shape[-1] + reserve > LIMIT:
        raise ValueError(f'{label} exceeds the {LIMIT}-token runtime budget; review input.')
    return ids.to('cuda')


class Models:
    def __init__(self, chat=False):
        self.et, self.embedding = load(EMBED, AutoModel)
        self.qt, self.qwen = load(CHAT, AutoModelForCausalLM)
        self.qwen.generation_config.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
        if chat:
            self.rt, self.ranker = load(RANK, AutoModelForCausalLM)
            tokenizer, model = load(LLAMA_CHAT, AutoModelForCausalLM)
            model.generation_config.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
            self.answer_backend = tokenizer, model

    def passage_tokens(self, text):
        ids = self.et.encode(text)
        if len(ids) > LIMIT:
            raise ValueError(f'Passage has {len(ids)} tokens; review the source section.')
        return len(ids)

    def generate(self, instruction, payload, budget):
        """Use Qwen for translation, search queries, and classification."""
        return self._generate(self.qt, self.qwen, instruction, payload, budget,
                              enable_thinking=False)

    def generate_answer(self, instruction, payload, budget):
        """Generate the user-facing RAG answer with Llama."""
        tokenizer, model = self.answer_backend
        return self._generate(tokenizer, model, instruction, payload, budget)

    @torch.inference_mode()
    def _generate(self, tokenizer, model, instruction, payload, budget, **template_options):
        messages = [dict(role='system', content=instruction),
                    dict(role='user', content=json.dumps(payload, ensure_ascii=False))]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, **template_options)
        ids = checked(tokenizer.encode(prompt, add_special_tokens=False, return_tensors='pt'),
                      'Generation prompt', budget)
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                             pad_token_id=tokenizer.eos_token_id)[0, ids.shape[1]:]
        stops = model.generation_config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        if int(out[-1]) not in stops:
            raise ValueError('Generation reached its output limit; review input before retrying.')
        value = tokenizer.decode(out, skip_special_tokens=True).strip()
        if not value:
            raise ValueError('Model returned empty text.')
        return value

    @torch.inference_mode()
    def embed(self, text, query=False):
        if query:
            text = f'Instruct: {TASK}\nQuery:{text}'
        ids = checked(self.et.encode(text, return_tensors='pt'), 'Embedding input')
        # Batch size one: final token is always the last non-padding token.
        last = self.embedding(ids).last_hidden_state[:, -1].float()
        return torch.nn.functional.normalize(last, dim=-1)[0].cpu().numpy()

    @torch.inference_mode()
    def relevance(self, query, passage):
        prompt = ('<|im_start|>system\nJudge whether the Document meets the requirements '
                  'based on the Query and the Instruct provided. Note that the answer can only '
                  'be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
                  f'<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {passage}'
                  '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        ids = checked(self.rt.encode(prompt, add_special_tokens=False, return_tensors='pt'),
                      'Reranker input')
        logits = self.ranker(ids, logits_to_keep=1).logits[0, -1].float()
        no, yes = self.rt.convert_tokens_to_ids(['no', 'yes'])
        return (logits[yes] - logits[no]).item()
