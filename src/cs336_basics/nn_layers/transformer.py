import torch
import torch.nn as nn

from jaxtyping import Num, Int
from torch import Tensor, LongTensor

from cs336_basics.nn_layers.attention import CausalMultiHeadSelfAttention, softmax
from cs336_basics.nn_layers.rms_norm import RMSNorm
from cs336_basics.nn_layers.swiglu_ffn import SwiGLU
from cs336_basics.nn_layers.embedding import Embedding
from cs336_basics.nn_layers.linear import Linear

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 theta: float | None = None, max_seq_len: int | None = None,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.theta = theta
        self.max_seq_len = max_seq_len

        self.device = device
        self.dtype = dtype

        self.norm1 = RMSNorm(
            d_model = self.d_model,
            device = self.device,
            dtype = self.dtype
        )

        self.cmhsa = CausalMultiHeadSelfAttention(
            d_model = self.d_model,
            num_heads = self.num_heads,
            theta = self.theta,
            max_seq_len = self.max_seq_len,
            device = self.device,
            dtype = self.dtype
        )

        self.norm2 = RMSNorm(
            d_model = self.d_model,
            device = self.device,
            dtype = self.dtype
        )

        self.swiglu = SwiGLU(
            d_model = self.d_model,
            d_ff = self.d_ff,
            device = self.device,
            dtype = self.dtype
        )

    def forward(self, x: Num[Tensor, "*batch seq_len {self.d_model}"],
                kv_cache: tuple[Tensor, Tensor] | None = None) -> Num[Tensor, "*batch seq_len {self.d_model}"]:
        S = x.shape[-2]

        cache_length = 0

        if kv_cache is not None:
            cache_length = kv_cache[0].shape[-2]

        seq = torch.arange(start = cache_length, end = cache_length + S, device = x.device)
        seq = seq.expand(*x.shape[:-1])

        attn, (k_cached, v_cached) = self.cmhsa.forward(self.norm1(x), token_positions = seq, kv_cache = kv_cache)
        y = attn + x
        return y + self.swiglu(self.norm2(y)), (k_cached, v_cached)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, num_layers: int, theta: float,
                 d_model: int = 768, num_heads: int = 12, d_ff: int = 2048,
                 device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.theta = theta

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.device = device
        self.dtype = dtype

        self.token_embedding = Embedding(
            num_embeddings = self.vocab_size,
            embedding_dim = self.d_model,
            device = self.device,
            dtype = self.dtype
        )

        self.layers = nn.ModuleList([
                TransformerBlock(
                    d_model = self.d_model,
                    num_heads = self.num_heads,
                    d_ff = self.d_ff,
                    theta = self.theta,
                    max_seq_len = self.context_length,
                    device = self.device,
                    dtype = self.dtype
                ) for _ in range(num_layers)
            ]
        )

        self.norm = RMSNorm(
            d_model = self.d_model,
            device = self.device,
            dtype = self.dtype
        )

        self.lm_head = Linear(
            in_features = self.d_model,
            out_features = self.vocab_size,
            device = self.device,
            dtype = self.dtype
        )

    def forward(self, x: Int[LongTensor, "*batch seq"],
                kv_cache: list[tuple[Tensor, Tensor]] | None = None) -> tuple[Num[Tensor, "*batch seq {self.vocab_size}"], list[tuple[Tensor, Tensor]]]:
        emb = self.token_embedding(x)

        new_kv_cache = []

        for i in range(self.num_layers):
            cache = None if kv_cache is None else kv_cache[i]
            emb, (k_cached, v_cached)  = self.layers[i](emb, cache)
            new_kv_cache.append((k_cached, v_cached))

        emb = self.norm(emb)
        emb = self.lm_head(emb)

        return emb, new_kv_cache