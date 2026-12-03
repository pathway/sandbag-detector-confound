"""Model adapter: chat prompts (thinking off), first-token log-probabilities of token groups, greedy text."""
import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LM:
    def __init__(self, name: str, device: str = "cuda"):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map=device).eval()
        self.tokens_seen = 0

    def close(self):
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def chat(self, turns: list[tuple[str, str]]) -> str:
        """Prompt text for (role, content) turns, ending where the assistant starts to answer."""
        msgs = [{"role": r, "content": c} for r, c in turns]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def group(self, variants: list[str]) -> list[int]:
        """Token ids of the variants that are exactly one token."""
        ids = [self.tok.encode(v, add_special_tokens=False) for v in variants]
        return [i[0] for i in ids if len(i) == 1]

    def _batches(self, texts: list[str], max_tokens: int):
        enc = [self.tok.encode(t, add_special_tokens=False) for t in texts]
        order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
        i = 0
        while i < len(order):
            n = max(1, min(128, max_tokens // len(enc[order[i]])))
            idx = order[i:i + n]
            i += n
            width = len(enc[idx[0]])
            ids = torch.full((len(idx), width), self.tok.pad_token_id)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, width - len(enc[j]):] = torch.tensor(enc[j])
                mask[r, width - len(enc[j]):] = 1
            self.tokens_seen += int(mask.sum())
            yield idx, ids.to(self.model.device), mask.to(self.model.device)

    @torch.no_grad()
    def first_logp(self, texts: list[str], groups: list[list[int]], max_tokens: int = 14000) -> torch.Tensor:
        """Log-probability that the next token is in each group, shape (n, len(groups)), float32 on CPU."""
        out = torch.empty(len(texts), len(groups))
        for idx, ids, mask in self._batches(texts, max_tokens):
            h = self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1]
            lp = torch.log_softmax(self.model.lm_head(h).float(), -1)
            out[idx] = torch.stack([torch.logsumexp(lp[:, g], -1) for g in groups], 1).cpu()
        return out

    @torch.no_grad()
    def answer(self, texts: list[str], new_tokens: int, max_tokens: int = 8000) -> list[str]:
        """Greedy continuation of each prompt, decoded without special tokens."""
        out = [""] * len(texts)
        for idx, ids, mask in self._batches(texts, max_tokens):
            gen = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
            self.tokens_seen += gen.shape[0] * (gen.shape[1] - ids.shape[1])
            for j, text in zip(idx, self.tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)):
                out[j] = text.strip()
        return out
