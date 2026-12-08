"""Recorded-pose target alignment for the bounded memory-stride comparison."""
import numpy as np


def relative_targets(current, future):
    current=np.asarray(current,dtype=np.float64)
    future=np.asarray(future,dtype=np.float64)
    assert current.shape==(4,4) and future.shape==(3,4,4)
    return (np.linalg.inv(current)[None] @ future)[:,:2,3]


def errors(plan, target):
    plan=np.asarray(plan,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    assert plan.shape==(6,2) and target.shape==(3,2)
    assert np.isfinite(plan).all() and np.isfinite(target).all()
    return np.linalg.norm(plan[[0,1,3]]-target,axis=1)


def calibration():
    current=np.eye(4);current[:2,3]=[7,-3]
    future=np.repeat(current[None],3,axis=0)
    future[:,0,3]+=[.5,1,2]
    expected=np.array([[.5,0],[1,0],[2,0]])
    assert np.allclose(relative_targets(current,future),expected)
    rotation=np.eye(4);rotation[:2,:2]=[[0,-1],[1,0]]
    assert np.allclose(relative_targets(rotation@current,rotation[None]@future),expected)
    plan=np.column_stack([np.arange(1,7)*.5,np.zeros(6)])
    assert np.array_equal(errors(plan,expected),np.zeros(3))
    return dict(translation=True,rotation=True,horizons_s=[.5,1,2],plan_indices=[0,1,3])
