"""Hugging Face PretrainedConfig for NOVA-LM."""

from transformers import PretrainedConfig


class NovaConfig(PretrainedConfig):
    model_type = "nova"

    def __init__(
        self,
        vocab_size: int = 30720,
        hidden_size: int = 1472,
        num_hidden_layers: int = 18,
        num_attention_heads: int = 23,
        scatter_dim: int = 928,
        scatter_heads: int = 29,
        attn_every: int = 2,
        intermediate_size: int = 3758,
        cavity_bounces: int = 3,
        max_position_embeddings: int = 1024,
        tie_word_embeddings: bool = True,
        pad_token_id: int = 0,
        eos_token_id: int = 4,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.scatter_dim = scatter_dim
        self.scatter_heads = scatter_heads
        self.attn_every = attn_every
        self.intermediate_size = intermediate_size
        self.cavity_bounces = cavity_bounces
        self.max_position_embeddings = max_position_embeddings
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
