import pickle
import torch
import os

from cs336_basics.tokenization.character_tokenizer import CharacterTokenizer
from cs336_basics.tokenization.tokenizer import Tokenizer
from cs336_basics.nn_layers.transformer import TransformerLM

from typing import BinaryIO, IO

class Decode:
    def __init__(self,
                 tokenizer_path: str | os.PathLike | BinaryIO | IO[bytes],
                 model_path: str | os.PathLike | BinaryIO | IO[bytes],
                 end_token: str | None = "<|endoftext|>",
                 device: torch.device | None = None, dtype: torch.dtype | None = None):

        self.tokenizer_path = tokenizer_path
        self.model_path = model_path
        self.device = device
        self.dtype = dtype

        with open(tokenizer_path, "rb") as f:
            self.tokenizer: Tokenizer | CharacterTokenizer = pickle.load(f)

        self.model: TransformerLM = torch.load(
            model_path,
            map_location = device,
            weights_only = False
        ).to(dtype)

        self.model.eval()

        if isinstance(self.tokenizer, CharacterTokenizer) and end_token == "<|endoftext|>":
            end_token = None

        self.end_token = end_token
        self.end_token_id = None
        if end_token is not None:
            ids = self.tokenizer.encode(end_token)
            if len(ids) != 1:
                raise ValueError("end_token must encode to one token")
            self.end_token_id = ids[0]

    def complete_greedy(self, prompt: str, max_tokens_generated: int):
        prompt_ids = torch.tensor(
            self.tokenizer.encode(prompt),
            dtype = torch.long,
            device = self.device
        ).unsqueeze(0)

        tokens_to_generate = min(self.model.context_length - prompt_ids.shape[1], max_tokens_generated)

        assert tokens_to_generate > 0, "No space to generate tokens (prompt exceeds context or max_tokens_generated == 0)"
        assert prompt_ids.shape[1] > 0, "prompt empty"

        generated = []

        with torch.inference_mode():
            logits, kv_cache = self.model.forward(prompt_ids)

            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

            for step in range(tokens_to_generate):
                generated.append(next_token)

                if self.end_token_id is not None and next_token.item() == self.end_token_id:
                    break

                if step == tokens_to_generate - 1:
                    break

                logits, kv_cache = self.model(next_token, kv_cache)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        generated_ids = torch.cat(generated, dim=1).squeeze(0).tolist()

        return self.tokenizer.decode(generated_ids)

    def complete_top_p(self, prompt: str, max_tokens_generated: int, temp: float = 1.0, p: float = 0.9):
        prompt_ids = torch.tensor(
            self.tokenizer.encode(prompt),
            dtype = torch.long,
            device = self.device
        ).unsqueeze(0)

        tokens_to_generate = min(self.model.context_length - prompt_ids.shape[1], max_tokens_generated)

        assert tokens_to_generate > 0, "No space to generate tokens (prompt exceeds context or max_tokens_generated == 0)"
        assert temp > 0, "temperature must be positive"
        assert 0 < p and p <= 1, "requires 0 < p <= 1"
        assert prompt_ids.shape[1] > 0, "prompt empty"

        generated = []

        with torch.inference_mode():
            logits, kv_cache = self.model.forward(prompt_ids)

            dist = torch.softmax(logits[:, -1, :] / temp, dim = -1)

            sorted_dist, sorted_idx = torch.sort(dist, dim=-1, descending=True)
            cumsum = torch.cumsum(sorted_dist, dim=-1)

            mask = (cumsum - sorted_dist) < p

            masked_dist = sorted_dist * mask
            masked_dist = masked_dist / masked_dist.sum(dim=-1, keepdim=True)

            sampled_pos = torch.multinomial(masked_dist, num_samples=1)
            next_token = sorted_idx.gather(-1, sampled_pos)

            for step in range(tokens_to_generate):
                generated.append(next_token)

                if self.end_token_id is not None and next_token.item() == self.end_token_id:
                    break

                if step == tokens_to_generate - 1:
                    break

                logits, kv_cache = self.model(next_token, kv_cache)

                dist = torch.softmax(logits[:, -1, :] / temp, dim = -1)

                sorted_dist, sorted_idx = torch.sort(dist, dim=-1, descending=True)
                cumsum = torch.cumsum(sorted_dist, dim=-1)

                mask = (cumsum - sorted_dist) < p

                masked_dist = sorted_dist * mask
                masked_dist = masked_dist / masked_dist.sum(dim=-1, keepdim=True)

                sampled_pos = torch.multinomial(masked_dist, num_samples=1)
                next_token = sorted_idx.gather(-1, sampled_pos)

        generated_ids = torch.cat(generated, dim=1).squeeze(0).tolist()

        return self.tokenizer.decode(generated_ids)

    def complete_full(self, prompt: str, max_tokens_generated: int, temp: float = 1.0):
        prompt_ids = torch.tensor(
            self.tokenizer.encode(prompt),
            dtype = torch.long,
            device = self.device
        ).unsqueeze(0)

        tokens_to_generate = min(self.model.context_length - prompt_ids.shape[1], max_tokens_generated)

        assert tokens_to_generate > 0, "No space to generate tokens (prompt exceeds context or max_tokens_generated == 0)"
        assert temp > 0, "temperature must be positive"
        assert prompt_ids.shape[1] > 0, "prompt empty"

        generated = []

        with torch.inference_mode():
            logits, kv_cache = self.model.forward(prompt_ids)

            dist = torch.softmax(logits[:, -1, :] / temp, dim = -1)
            next_token = torch.multinomial(dist, num_samples=1)

            for step in range(tokens_to_generate):
                generated.append(next_token)

                if self.end_token_id is not None and next_token.item() == self.end_token_id:
                    break

                if step == tokens_to_generate - 1:
                    break

                logits, kv_cache = self.model(next_token, kv_cache)

                dist = torch.softmax(logits[:, -1, :] / temp, dim = -1)
                next_token = torch.multinomial(dist, num_samples=1)

        generated_ids = torch.cat(generated, dim=1).squeeze(0).tolist()

        return self.tokenizer.decode(generated_ids)
