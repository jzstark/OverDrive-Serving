"""Local experiment helpers; no changes to the model or harness packages."""
import copy
import hashlib
import json
from pathlib import Path

import torch


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clone(value, device=None):
    if torch.is_tensor(value):
        return value.detach().to(device=device or value.device, copy=True)
    if isinstance(value, dict):
        return {k: clone(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [clone(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(clone(v, device) for v in value)
    return copy.deepcopy(value)


def describe(value):
    if torch.is_tensor(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device))
    if isinstance(value, dict):
        return {k: describe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(v) for v in value]
    return str(type(value).__name__)


def tensors(value, prefix=""):
    if torch.is_tensor(value):
        return {prefix: value}
    if isinstance(value, (int, float, bool)):
        return {prefix: torch.as_tensor(value)}
    if isinstance(value, dict):
        return {p: t for k, v in value.items() for p, t in tensors(v, prefix + "/" + str(k)).items()}
    if isinstance(value, (list, tuple)):
        return {p: t for k, v in enumerate(value) for p, t in tensors(v, prefix + "/" + str(k)).items()}
    return {}


def compare(a, b):
    left, right = tensors(a), tensors(b)
    assert left.keys() == right.keys(), (left.keys(), right.keys())
    rows = []
    for k, x in left.items():
        y = right[k]
        assert x.shape == y.shape, k
        xf, yf = x.double(), y.double()
        rows.append(dict(path=k, exact=torch.equal(x, y), finite=bool(torch.isfinite(yf).all()),
                         max_abs=float((xf-yf).abs().max()) if x.numel() else 0,
                         max_rel=float(((xf-yf).abs()/xf.abs().clamp_min(1e-8)).max()) if x.numel() else 0))
    def literals(v,p=''):
        if v is None or isinstance(v,str):
            return {p:v}
        if isinstance(v,dict):
            return {q:t for k,x in v.items() for q,t in literals(x,p+'/'+str(k)).items()}
        if isinstance(v,(list,tuple)):
            return {q:t for k,x in enumerate(v) for q,t in literals(x,p+'/'+str(k)).items()}
        return {}
    literal_exact=literals(a)==literals(b)
    return dict(exact=all(r['exact'] for r in rows) and literal_exact, literal_exact=literal_exact,
                finite=all(r['finite'] for r in rows),
                max_abs=max((r['max_abs'] for r in rows), default=0), leaves=rows)


def state(model):
    snapshot = {name: {k: clone(v) for k, v in vars(head).items()
                   if 'memory' in k or k in ('sample_time', 'his_state_counter')}
            for name, head in [("map", model.map_head), ("object", model.pts_bbox_head)]}
    snapshot['rng'] = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    snapshot['model'] = {k: clone(v) for k,v in vars(model).items() if k=='planning_memory'}
    return snapshot


def restore(model, snapshot):
    for name, head in [("map", model.map_head), ("object", model.pts_bbox_head)]:
        for k, v in snapshot[name].items():
            setattr(head, k, clone(v))
    torch.set_rng_state(snapshot['rng']['cpu'])
    torch.cuda.set_rng_state(snapshot['rng']['cuda'])
    for k,v in snapshot['model'].items():
        setattr(model,k,clone(v))


def outputs(result):
    d = result[0]['pts_bbox']
    return {k: clone(d[k]) for k in ['ego_fut_preds', 'pw_ego_fut_pred', 'speed_value', 'path_value'] if k in d}
