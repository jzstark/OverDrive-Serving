"""Tool implementations the PyTorch backends apply as module rewrites.

Each module holds the rewrites one backend's settings select: `quant` and `decode`
for `pytorch` (precision, scales, graph, prefix, feature), `lora` and `graphs` for
`pytorch-graph` (graph, kv). They import torch and the engine libraries lazily,
inside the backend's process environment.
"""
