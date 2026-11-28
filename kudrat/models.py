"""Qwen inference adapters. One generator instance serves three prompt types."""
import json
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

CHAT = 'Qwen/Qwen3-8B'
EMBED = 'Qwen/Qwen3-Embedding-0.6B'
RANK = 'Qwen/Qwen3-Reranker-0.6B'
TASK = 'Given a question, retrieve passages that provide evidence to answer it.'
LIMIT = 8192


def location(name):
    root = os.environ.get('KUDRAT_MODEL_DIR')
    return str(Path(root) / name.split('/')[1]) if root else name


def load(name, cls, device="cuda", dtype=torch.bfloat16, *, path=None):
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('This runtime requires a CUDA GPU with BF16 support.')
    path = path or location(name)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = cls.from_pretrained(path, dtype=dtype).to(device).eval()
    return tokenizer, model


def checked(ids, label, reserve=0, device="cuda"):
    if ids.shape[-1] + reserve > LIMIT:
        raise ValueError(f'{label} exceeds the {LIMIT}-token runtime budget; review input.')
    return ids.to(device)


def generation_prompt(tokenizer, instruction, payload):
    messages = [dict(role='system', content=instruction),
                dict(role='user', content=json.dumps(payload, ensure_ascii=False))]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)


class Models:
    def __init__(self, chat=False):
        self.et, self.embedding = load(EMBED, AutoModel)
        self.gt, self.generator = load(CHAT, AutoModelForCausalLM)
        # The Qwen checkpoint supplies sampling settings; this app uses greedy decoding.
        self.generator.generation_config.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=50)
        if chat:
            self.rt, self.ranker = load(RANK, AutoModelForCausalLM)

    def passage_tokens(self, text):
        ids = self.et.encode(text)
        if len(ids) > LIMIT:
            raise ValueError(f'Passage has {len(ids)} tokens; review the source section.')
        return len(ids)

    @torch.inference_mode()
    def generate(self, instruction, payload, budget):
        prompt = generation_prompt(self.gt, instruction, payload)
        ids = checked(self.gt.encode(prompt, add_special_tokens=False, return_tensors='pt'),
                      'Generation prompt', budget)
        out = self.generator.generate(ids, attention_mask=torch.ones_like(ids),
                                      max_new_tokens=budget,
                                      pad_token_id=self.gt.eos_token_id)[0, ids.shape[1]:]
        stops = self.generator.generation_config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        if int(out[-1]) not in stops:
            raise ValueError('Generation reached its output limit; review input before retrying.')
        value = self.gt.decode(out, skip_special_tokens=True).strip()
        if not value:
            raise ValueError('Model returned empty text.')
        return value

    @torch.inference_mode()
    def embed(self, text, query=False):
        if query:
            text = f'Instruct: {TASK}\nQuery:{text}'
        ids = checked(self.et.encode(text, return_tensors='pt'), 'Embedding input', device=self.embedding.device)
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
                      'Reranker input', device=self.ranker.device)
        logits = self.ranker(ids, logits_to_keep=1).logits[0, -1].float()
        no, yes = self.rt.convert_tokens_to_ids(['no', 'yes'])
        return (logits[yes] - logits[no]).item()
