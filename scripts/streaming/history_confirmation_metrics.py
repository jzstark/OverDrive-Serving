"""Trajectory comparisons shared by measurement and offline confirmation."""
import numpy as np


def compare_numeric(a,b):
    x=np.asarray(a['trajectory'],dtype=np.float64);y=np.asarray(b['trajectory'],dtype=np.float64)
    u=np.asarray(a['rotation'],dtype=np.float64);v=np.asarray(b['rotation'],dtype=np.float64)
    assert x.shape==y.shape and x.shape[-1]==3 and u.shape==v.shape
    assert all(np.isfinite(t).all() for t in (x,y,u,v))
    distances=np.linalg.norm((x-y)[...,:2],axis=-1)
    maximum=float(distances.max())
    return dict(mean_xy_m=float(distances.mean()),max_xy_m=maximum,
        rotation_max_component=float(np.abs(u-v).max()),text_equal=a['cot']==b['cot'],
        **{'pass':a['cot']==b['cot'] and maximum<=.05})
