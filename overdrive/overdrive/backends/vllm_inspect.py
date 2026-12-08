"""vLLM worker extension: report what the loaded engine actually installed."""
from collections import Counter


class Inspect:
    def overdrive_model_identity(self):
        model = self.model_runner.model
        return dict(
            methods=dict(Counter(type(m.quant_method).__name__ for m in model.modules()
                                 if getattr(m, 'quant_method', None) is not None)),
            dtypes=dict(Counter(str(p.dtype) for p in model.parameters())))
