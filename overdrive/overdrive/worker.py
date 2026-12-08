"""Backend worker: runs inside the engine's environment, one process per configuration.

The optimizer and the runtime talk to it over a line-delimited JSON protocol.
Engines print to stdout, so the protocol uses a duplicate of the original
stdout and everything else goes to stderr.
"""
import argparse
import json
import os
import sys
import time
import traceback

PREFIX = 'OD:'


class WorkerClient:
    """Optimizer/runtime side: spawn a worker and call it."""

    def __init__(self, program_path, backend_cls, log_path=None, env=None):
        import subprocess
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        container, python, released_env = _released(program_path)
        env = dict(os.environ, **backend_cls.env, **released_env, **(env or {}))
        env['PYTHONPATH'] = here + os.pathsep + env.get('PYTHONPATH', '')
        python = python or backend_cls.interpreter()
        # tools of the engine's environment (e.g. ninja for JIT extensions) come first
        env['PATH'] = os.path.dirname(python) + os.pathsep + env.get('PATH', '')
        self.log = open(log_path, 'ab') if log_path else subprocess.DEVNULL
        worker = ['-m', 'overdrive.worker', '--program', str(program_path), '--backend', backend_cls.name]
        if container:
            cmd = _docker(container, here, worker)
        else:
            cmd = [python] + worker
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     env=env, text=True, bufsize=1)

    def call(self, cmd, **kwargs):
        self.proc.stdin.write(json.dumps(dict(cmd=cmd, **kwargs)) + '\n')
        self.proc.stdin.flush()
        while True:                      # containers may print banners; protocol lines carry a prefix
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f'worker exited during {cmd} (code {self.proc.poll()})')
            if line.startswith(PREFIX):
                break
        reply = json.loads(line[len(PREFIX):])
        if not reply.get('ok'):
            raise RuntimeError(f"worker {cmd} failed: {reply.get('error')}")
        return reply.get('result')

    def close(self):
        try:
            if self.proc.poll() is None:
                self.call('stop')
        except Exception:
            pass
        try:
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()
        if hasattr(self.log, 'close'):
            self.log.close()


def _released(program_path):
    """The released deployment's container or Python environment (and its variables), if declared."""
    from .program import load_program
    program = load_program(program_path)
    return getattr(program, 'container', None), getattr(program, 'python', None), dict(getattr(program, 'env', {}))


def _docker(c, package_root, worker):
    """Run the worker inside the program's container; the repository is mounted at its own path."""
    import uuid
    repo = os.path.dirname(package_root)
    cmd = ['docker', 'run', '-i', '--rm', '--name', 'overdrive-' + uuid.uuid4().hex[:8], '--network', 'none',
           '--gpus', 'all', '--user', '%d:%d' % (os.getuid(), os.getgid()), '--read-only',
           '--tmpfs', '/tmp:rw,exec,size=8g', '--tmpfs', '/out:rw,exec,size=1g', '--shm-size=1g',
           '-v', repo + ':' + repo + ':ro']
    for a, b in c['mounts']:
        cmd += ['-v', a + ':' + b + ':ro']
    env = dict(c['env'])
    env['PYTHONPATH'] = os.pathsep.join([package_root] + c.get('pythonpath', []) + [env.get('PYTHONPATH', '')])
    for k, v in env.items():
        cmd += ['-e', k + '=' + v]
    return cmd + ['-w', c.get('workdir', '/'), c['image'], c['python']] + worker


def _output(out):
    return dict(tokens=list(out.tokens), text=out.text, engine_ms=out.engine_ms, data=out.data)


class Session:
    """Command dispatch shared by the worker process and the in-process client.

    CPU preparation runs ahead of the GPU: `stream` starts a thread that prepares
    each frame when it arrives (frame i at start + i * period), `prefetch`
    prepares one frame now, and `ingest` / `run` use a prepared frame if there
    is one, waiting for it if it is still being prepared.
    """

    def __init__(self, program, backend):
        import threading
        self.program, self.backend = program, backend
        self.prepared, self.prepare_ms = {}, {}
        self.cond = threading.Condition()
        self.pending = set()

    def _prepare(self, inputs, frame):
        request = self.program.request(self.program.frame(inputs, frame))   # the frame as it arrives
        t = time.perf_counter()
        obj = self.backend.prepare(request)
        with self.cond:
            self.prepared[frame] = obj
            self.prepare_ms[frame] = (time.perf_counter() - t) * 1000
            self.pending.discard(frame)
            self.cond.notify_all()

    def _take(self, inputs, frame):
        with self.cond:
            while frame in self.pending:
                self.cond.wait()
            obj = self.prepared.pop(frame, None)
        if obj is None:
            self._prepare(inputs, frame)
            with self.cond:
                obj = self.prepared.pop(frame)
        return obj

    def _stream(self, inputs, frames, period_ms, delay_ms):
        import threading
        start = time.perf_counter() + delay_ms / 1000
        with self.cond:
            self.pending.update(frames)

        def produce():
            for i, f in enumerate(frames):
                wait = start + i * period_ms / 1000 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                self._prepare(inputs, f)
        threading.Thread(target=produce, daemon=True).start()

    def handle(self, cmd, **msg):
        b = self.backend
        if cmd == 'start':
            t = time.perf_counter()
            b.start(self.program, msg['theta'])
            return dict(startup_ms=(time.perf_counter() - t) * 1000)
        if cmd == 'prefetch':
            self._prepare(msg['inputs'], msg['frame'])
            return dict(prepare_ms=self.prepare_ms[msg['frame']])
        if cmd == 'stream':
            self._stream(msg['inputs'], msg['frames'], msg['period_ms'], msg.get('delay_ms', 50))
            return None
        if cmd == 'run':
            obj = self._take(msg['inputs'], msg['frame'])
            t = time.perf_counter()
            out = b.run(obj)
            return dict(_output(out), call_ms=(time.perf_counter() - t) * 1000,
                        prepare_ms=self.prepare_ms.get(msg['frame'], 0.0))
        if cmd == 'ingest':
            b.ingest(self._take(msg['inputs'], msg['frame']))
            return None
        if cmd == 'generate':
            return _output(b.generate())
        if cmd in ('advance', 'reset', 'mark', 'stop'):
            getattr(b, cmd)()
            if cmd == 'reset':
                with self.cond:
                    self.prepared.clear()
            return None
        if cmd in ('installed', 'build'):
            return getattr(b, cmd)()
        if cmd == 'ready':
            with self.cond:                 # prepared and waiting to be ingested
                return msg['frame'] in self.prepared
        raise ValueError('unknown command ' + cmd)


def main():
    proto = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    p = argparse.ArgumentParser()
    p.add_argument('--program', required=True)
    p.add_argument('--backend', required=True)
    a = p.parse_args()
    from .program import load_program
    from .backend import get_backend
    session = Session(load_program(a.program), get_backend(a.backend)())
    for line in sys.stdin:
        msg = json.loads(line)
        cmd = msg.pop('cmd')
        try:
            result = session.handle(cmd, **msg)
            proto.write(PREFIX + json.dumps(dict(ok=True, result=result)) + '\n')
            if cmd == 'stop':
                break
        except Exception as exc:
            traceback.print_exc()
            proto.write(PREFIX + json.dumps(dict(ok=False, error=f'{type(exc).__name__}: {exc}')) + '\n')


if __name__ == '__main__':
    main()
