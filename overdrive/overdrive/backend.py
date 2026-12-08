"""Backends: one per engine, shipped with OverDrive.

A backend states what its engine can do and so bounds what a spec can mean on
it. It has three parts:

* tools    -- for each tool setting it can realize, the engine argument or the
              request rewrite that realizes it (`settings`, `engine_args`,
              `rewrite`); a setting it cannot realize never enters the space;
* ops      -- the calls it accepts from OverDrive's runtime: {'run'} for a
              request-level engine, or {'ingest', 'generate', 'advance'} for a
              backend that separates the history update from the trajectory;
* inspect  -- what the loaded engine actually installed (`installed`).

The class is imported both by the optimizer (metadata only, no engine import)
and by the worker process inside the engine's environment (`start`, `run`, ...).
"""
import hashlib
import importlib
import inspect
import os
import sys
from pathlib import Path


def engine(**kwargs):
    """Mark a tool setting as realized by engine arguments."""
    return ('engine', kwargs)


class Backend:
    name = None
    ops = frozenset({'run'})
    python = sys.executable          # interpreter of the engine's environment
    env = {}                         # environment variables the engine needs
    # tool -> settings this backend realizes; the first is the original program's
    settings = {}
    per_layer = frozenset()          # tools the backend can apply per layer

    # ---------- optimizer side ----------
    @classmethod
    def interpreter(cls):
        return os.environ.get('OVERDRIVE_PYTHON_' + cls.name.upper(), cls.python)

    @classmethod
    def realizes(cls, tool, setting):
        return setting in cls.settings.get(tool, ())

    @classmethod
    def source_identity(cls):
        return hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()

    def engine_args(self, program, theta):
        """Engine arguments for configuration `theta` (a dict factor -> setting)."""
        return dict(program.model)

    def rewrite(self, request, program, theta):
        """Apply the request rewrites `theta` selects; return the request."""
        return request

    # ---------- worker side ----------
    def start(self, program, theta):
        raise NotImplementedError

    def prepare(self, request):
        """CPU preparation of one frame's request, run ahead of the GPU; its result goes to run/ingest."""
        return request

    def run(self, request):
        raise NotImplementedError

    def ingest(self, request):
        """Update history with one frame's request; must not compute the trajectory."""
        raise NotImplementedError

    def generate(self):
        """Compute the trajectory from the current history; must not advance it."""
        raise NotImplementedError

    def advance(self):
        """Finish the frame's history update; the executor calls it once per frame."""
        raise NotImplementedError

    def mark(self):
        """Remember the current history as the state `reset` returns to."""

    def reset(self):
        """Restore the history the engine had after warm-up, so plans replay from one state."""

    def installed(self):
        return {}

    def build(self):
        """Versions of the engine build, part of the delivery's identity."""
        return {}

    def stop(self):
        pass


def prefill_template(request, program, value='format_tokens'):
    """Request rewrite for template prefill.

    The spec declares `value` as tokens every output starts with. Append them to
    the prompt, lower the output budget by as many and restore them in front of
    the published output. Any request-level backend can reuse this rewrite.
    """
    tokens = list(program.value(value))
    request.tokens = list(request.tokens) + tokens
    request.max_tokens = request.max_tokens - len(tokens)
    request.restore = tokens + list(request.restore)
    return request


def get_backend(name):
    module = importlib.import_module('overdrive.backends.' + name.replace('-', '_'))
    found = [v for v in vars(module).values()
             if inspect.isclass(v) and issubclass(v, Backend) and v is not Backend and v.name == name]
    if len(found) != 1:
        raise ValueError('unknown backend ' + name)
    return found[0]
