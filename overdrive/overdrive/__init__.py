"""OverDrive: a layer on top of existing model backends.

`optimize` turns a program (spec + entry code) and its requirements into a
delivery (theta, plan, identity); `serve` runs that delivery on a stream.
"""
from .program import Program, Request, Output
from .backend import Backend, engine

__all__ = ['Program', 'Request', 'Output', 'Backend', 'engine']
