"""Allowlisted namespaces for the development Agent and its external evaluator.

No project root, prior findings, or confirmation reference is mounted implicitly.
The controller owns the syscall log outside the child namespace.
"""
from pathlib import Path
import os
import signal
import subprocess
import time
import uuid


def command(argv, *, mounts, cwd, env, network=False, gpu=False,
            image=None, audit_tools=None, hidden_dirs=(), container_name=None):
    if image is not None:
        if network or audit_tools is None:
            raise ValueError('container evaluators require offline access and syscall logging')
        args = ['docker', 'run', '--rm', '--name', container_name or 'overdrive-agent-test',
                '--network', 'none', '--read-only', '--user', '%d:%d' % (os.getuid(), os.getgid()),
                '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
                '--tmpfs', '/tmp:rw,exec,size=4g', '--shm-size', '1g']
        if gpu:
            args += ['--gpus', 'all']
        for path in hidden_dirs:
            args += ['--tmpfs', path+':ro']
        destinations = set()
        for source, target, writable in mounts:
            source = Path(source).resolve(strict=True)
            if target in destinations or not target.startswith('/'):
                raise ValueError('duplicate or relative mount destination')
            destinations.add(target)
            args += ['--mount', 'type=bind,src=%s,dst=%s%s' %
                     (source, target, '' if writable else ',readonly')]
        args += ['--mount', 'type=bind,src=%s,dst=/audit,readonly' % Path(audit_tools).resolve(strict=True)]
        for key, value in env.items():
            args += ['--env', key+'='+str(value)]
        # strace stderr is collected by the host, outside the candidate filesystem.
        return args + ['--workdir', cwd, '--entrypoint', '/audit/lib/ld-linux-x86-64.so.2', image,
                       '--library-path', '/audit/lib', '/audit/strace', '-f', '-qq',
                       '-e', 'trace=%file', '--'] + list(argv)
    args = ['bwrap', '--die-with-parent', '--new-session', '--unshare-pid',
            '--unshare-ipc', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
            '--tmpfs', '/home', '--clearenv']
    if not network:
        args.append('--unshare-net')
    for path in ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache',
                 '/etc/ssl', '/etc/resolv.conf', '/etc/hosts', '/etc/passwd'):
        if Path(path).exists():
            args += ['--ro-bind', path, path]
    if gpu:
        for path in sorted(Path('/dev').glob('nvidia*')):
            args += ['--dev-bind', str(path), str(path)]
    destinations = set()
    for source, target, writable in mounts:
        source = Path(source).resolve(strict=True)
        if target in destinations or not target.startswith('/'):
            raise ValueError('duplicate or relative mount destination')
        destinations.add(target)
        args += ['--bind' if writable else '--ro-bind', str(source), target]
    for key, value in env.items():
        args += ['--setenv', key, str(value)]
    return args + ['--chdir', cwd, '--'] + list(argv)


def run(argv, *, log, timeout, **kwargs):
    log = Path(log)
    start = time.monotonic()
    container = 'overdrive-agent-'+uuid.uuid4().hex if kwargs.get('image') else None
    if container:
        kwargs['container_name'] = container
    args = command(argv, **kwargs)
    # %file records open/stat/exec paths, not file contents or credentials.
    traced = ['strace', '-f', '-qq', '-e', 'trace=%file', '-o', str(log)+'.files', '--'] + args
    with log.open('w') as out:
        child = subprocess.Popen(traced, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if container:
                subprocess.run(['docker', 'rm', '-f', container], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=30, check=False)
    return dict(returncode=child.returncode, timed_out=timed_out, wall_s=time.monotonic()-start)
