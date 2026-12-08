"""Numeric candidate: fold RMS affine scale into its declared Linear consumers."""
import types
import torch


def install(layers):
    records=[]
    for index,layer in enumerate(layers):
        for norm,consumers in [(layer.input_layernorm,[layer.self_attn.q_proj,layer.self_attn.k_proj,layer.self_attn.v_proj]),
                               (layer.post_attention_layernorm,[layer.mlp.gate_proj,layer.mlp.up_proj])]:
            assert all(type(m) is torch.nn.Linear for m in consumers)
            gamma=norm.weight.detach().float()
            for linear in consumers:
                linear.weight.copy_((linear.weight.float()*gamma[None]).to(linear.weight.dtype))
            def forward(self,x):
                dtype=x.dtype;value=x.float()
                return (value*torch.rsqrt(value.pow(2).mean(-1,keepdim=True)+self.variance_epsilon)).to(dtype)
            norm.forward=types.MethodType(forward,norm)
            records.append(dict(layer=index,width=gamma.numel(),consumers=len(consumers)))
    return dict(records=records,contract='numeric; gamma folded through FP32 and rounded back to weight dtype')
