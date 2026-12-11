# Ollama deployment

The current NOVA-LM checkpoint uses a custom scatter layer. Ollama accepts
GGUF models for supported llama.cpp architectures, so the current checkpoint
cannot be renamed to `.gguf` or loaded directly.

When a supported-architecture export is available, place it here as
`nova-500m.gguf` and run:

```bash
ollama create nova-500m -f Modelfile
ollama run nova-500m
```

The manifest is intentionally included now so the public deployment command
is stable. A real direct conversion requires either changing NOVA to a
llama.cpp-supported architecture or adding a llama.cpp implementation of the
custom layer.
