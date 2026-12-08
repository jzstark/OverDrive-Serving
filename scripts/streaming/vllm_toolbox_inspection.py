"""Read-only vLLM worker extension, invoked with a string RPC method."""
from collections import Counter


class ToolboxInspection:
    def toolbox_profile_start(self):
        import torch
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()

    def toolbox_profile_stop(self):
        import torch
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()

    def toolbox_model_identity(self):
        model=self.model_runner.model
        return dict(methods=dict(Counter(type(m.quant_method).__name__
                    for m in model.modules() if getattr(m,'quant_method',None) is not None)),
                    dtypes=dict(Counter(str(p.dtype) for p in model.parameters())))
