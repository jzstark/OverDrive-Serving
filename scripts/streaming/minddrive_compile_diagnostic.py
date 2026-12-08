"""Cold-process diagnosis using the unchanged deployment-baseline sequence."""
import time

import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list


def cache_snapshot(modules):
    """Read guards outside model calls; preserve raw addresses for log mapping."""
    codes, objects = {}, {}
    for name, module in modules.items():
        objects[str(id(module))] = name
        function = type(module).forward
        while hasattr(function, '__code__'):
            code = function.__code__
            codes.setdefault(code, []).append(name)
            function = getattr(function, '__wrapped__', None)
    rows = []
    for code, names in codes.items():
        entries = _debug_get_cache_entry_list(code)
        if entries or code.co_name == 'new_func':
            rows.append(dict(file=code.co_filename, line=code.co_firstlineno,
                             function=code.co_name, modules=names,
                             entries=[dict(guards=str(e.check_fn),
                                           id_matched_objs={k: objects.get(str(id(ref())), str(id(ref())))
                                                            for k, ref in e.check_fn.id_matched_objs.items()},
                                           generated_names=list(e.code.co_names)) for e in entries]))
    return dict(objects=objects, code_caches=rows,
                counters={k: dict(v) for k, v in torch._dynamo.utils.counters.items()},
                cache_size_limit=torch._dynamo.config.cache_size_limit,
                accumulated_cache_size_limit=torch._dynamo.config.accumulated_cache_size_limit)


def calibration():
    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.sin()
    module = Tiny()
    x = torch.ones(2)
    compiled = torch.compile(module.forward, backend='eager')
    reference = compiled(x)
    start = time.monotonic_ns()
    snapshot = cache_snapshot({'tiny': module})
    duration = time.monotonic_ns() - start
    assert snapshot['objects'][str(id(module))] == 'tiny'
    assert len(snapshot['code_caches']) == 1
    assert len(snapshot['code_caches'][0]['entries']) == 1
    assert 'TENSOR_MATCH' in snapshot['code_caches'][0]['entries'][0]['guards']
    assert torch.equal(reference, compiled(x))
    assert snapshot == cache_snapshot({'tiny': module})
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    return dict(pass_through_exact=True, cache_read_stable=True, snapshot_ns=duration,
                scope='CPU synthetic, snapshot outside model calls, compiler reset afterwards')


if __name__ == '__main__':
    from minddrive_deployment_baseline import main
    main(diagnostics=True)
