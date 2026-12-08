"""The user's side of a deployment: spec plus the entry code of the released program.

A Program subclass says how to load the model, how to turn one frame into a
backend call, how to read a trajectory from the result and when a trajectory
deviates from the original's. Everything else (tools, factors, plans) comes
from OverDrive and the backend.
"""
import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Request:
    """One backend call. Backends translate it into their engine's request."""
    tokens: list
    image: object = None
    max_tokens: int = 256
    temperature: float = 0.0
    restore: list = field(default_factory=list)   # tokens put back in front of the output
    frame_id: object = None
    payload: object = None                        # backend-specific input (e.g. camera windows)


@dataclass
class Output:
    tokens: list
    text: str
    engine_ms: float = 0.0
    data: dict = field(default_factory=dict)      # e.g. trajectory points that are not text


class Program:
    """Subclass and set `spec` (path relative to the subclass file) and `model`."""
    spec = 'spec.json'
    model = {}

    # ----- entry code: what the released deployment already does -----
    def frame_ids(self, inputs):
        raise NotImplementedError

    def frame(self, inputs, frame_id):
        raise NotImplementedError

    def request(self, frame):
        raise NotImplementedError

    def trajectory(self, out):
        raise NotImplementedError

    def deviates(self, trajectory, reference):
        """Fidelity criterion on one input: True if `trajectory` deviates from the original's."""
        raise NotImplementedError

    def warmup(self, frames):
        """Split frames into (warm-up, measured). Stateless programs may re-run the warm-up frame."""
        return list(frames)[:1], list(frames)

    def value(self, name):
        """Contents of a deployment-scope value the spec declares, e.g. format tokens."""
        raise KeyError(name)

    # ----- helpers -----
    @classmethod
    def source_file(cls):
        return Path(getattr(cls, '_od_source', None) or inspect.getfile(cls)).resolve()

    def spec_path(self):
        return (self.source_file().parent / self.spec).resolve()

    def load_spec(self):
        return json.loads(self.spec_path().read_text())

    def identity(self):
        """Hash of what defines the program: entry source and spec."""
        h = hashlib.sha256()
        for path in (self.source_file(), self.spec_path()):
            h.update(path.read_bytes())
        return h.hexdigest()


def load_program(path):
    """Import a program file and return an instance of its single Program subclass."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('od_program_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    found = [v for v in vars(module).values()
             if inspect.isclass(v) and issubclass(v, Program) and v is not Program
             and v.__module__ == module.__name__]
    if len(found) != 1:
        raise ValueError(f'{path}: expected exactly one Program subclass, found {len(found)}')
    found[0]._od_source = str(path)
    return found[0]()
