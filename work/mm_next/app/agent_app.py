"""Start, inspect, and gracefully stop one managed local workbench."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import re
from secrets import token_urlsafe
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


CONTROL = build_opener(ProxyHandler({}), LocalOnly())


@dataclass(frozen=True)
class Instance:
    directory: Path
    pid: int
    options: list

    @property
    def token_file(self):
        return self.directory / 'control'

    @property
    def url(self):
        ready = self.directory / 'ready'
        try:
            url = ready.read_text().strip()
        except FileNotFoundError:
            return None
        match = re.fullmatch(r'http://127\.0\.0\.1:(\d{1,5})', url)
        if match and 1 <= int(match[1]) <= 65535:
            return url
        raise ValueError(f'Invalid managed app URL in {ready}')

    def command(self, url, command, method='GET'):
        try:
            token = self.token_file.read_text().strip()
            request = Request(f'{url}/api/v1/app/{command}', method=method,
                              headers={'Authorization': f'Bearer {token}'})
            with CONTROL.open(request, timeout=2) as response:
                packet = json.load(response)
        except (OSError, ValueError):
            return None
        expected = ('running', 'stopping') if method == 'GET' else ('stopping',)
        if isinstance(packet, dict) and packet.get('pid') == self.pid and packet.get('status') in expected:
            return packet
        return None

    def alive(self):
        # An unavailable HTTP listener is expected while the server drains requests.
        # Check the per-run command argument, since the recorded PID may be recycled.
        process = subprocess.run(['ps', '-ww', '-p', str(self.pid), '-o', 'stat=,command='],
                                 capture_output=True, text=True)
        record = process.stdout.split(maxsplit=1)
        return (process.returncode == 0 and len(record) == 2 and not record[0].startswith('Z')
                and f'--agent-control-file {self.token_file}' in record[1])

    def matches_start(self, script, url, port, stores):
        if self.options[0] != script or (port and port != int(url.rsplit(':', 1)[1])):
            return False
        for flag, requested, default in stores:
            if requested is None:
                continue
            existing = Path(self.options[self.options.index(flag) + 1]) if flag in self.options else default
            if requested.resolve() != existing.resolve():
                return False
        return True

    def snapshot(self, log):
        if not self.alive():
            return {'status': 'stopped', 'log': str(log)}
        url = self.url
        if (self.directory / 'stopping').exists():
            status = 'stopping'
        elif url is None:
            status = 'starting'
        else:
            packet = self.command(url, 'status')
            status = packet['status'] if packet else 'unreachable'
        return {'status': status, 'url': url, 'pid': self.pid, 'log': str(log)}


@contextmanager
def locked(state_dir):
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state_dir / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_instance(state_dir):
    try:
        payload = json.loads((state_dir / 'state.json').read_text())
    except FileNotFoundError:
        return None
    name = payload.get('instance') if isinstance(payload, dict) else None
    pid = payload.get('pid') if isinstance(payload, dict) else None
    options = payload.get('options') if isinstance(payload, dict) else None
    if (not isinstance(name, str) or not re.fullmatch(r'run-[a-z0-9_]+', name)
            or type(pid) is not int or pid <= 0 or not isinstance(options, list) or not options):
        raise ValueError(f'Invalid managed app state in {state_dir / "state.json"}')
    return Instance(state_dir / name, pid, options)


def remove_instance(state_dir, instance):
    (state_dir / 'state.json').unlink(missing_ok=True)
    if instance.directory.is_dir():
        shutil.rmtree(instance.directory)


def app_status(state_dir):
    log = state_dir / 'app.log'
    instance = read_instance(state_dir)
    return instance.snapshot(log) if instance else {'status': 'stopped', 'log': str(log)}


def start_app(state_dir, args):
    log = state_dir / 'app.log'
    script = str(HERE / 'serve.py')
    stores = (('--test-store', args.test_store, ROOT / 'result'),
              ('--mask-store', args.mask_store, ROOT / 'outputs' / '已儲存遮罩'))
    options = [script, '--port', str(args.port)]
    for flag, store_path, default in stores:
        options.extend([flag, str((store_path or default).resolve())])
    with locked(state_dir):
        previous = read_instance(state_dir)
        if previous:
            status = previous.snapshot(log)
            if status['status'] == 'running':
                if not previous.matches_start(script, status['url'], args.port, stores):
                    raise RuntimeError('The managed app is running with different options. Use another state directory.')
                return status
            if status['status'] != 'stopped':
                raise RuntimeError(f'The managed app is {status["status"]}. See {log} or use another state directory.')
            remove_instance(state_dir, previous)

        directory = Path(mkdtemp(prefix='run-', dir=state_dir))
        token_file = directory / 'control'
        token_file.touch(mode=0o600)
        token_file.write_text(token_urlsafe(32) + '\n')
        command = [sys.executable, *options,
                   '--ready-file', str(directory / 'ready'), '--agent-control-file', str(token_file)]

        process = None
        try:
            with log.open('ab') as stream:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            instance = Instance(directory, process.pid, options)
            stage = directory / 'state.json'
            stage.write_text(json.dumps({'instance': directory.name, 'pid': process.pid, 'options': options}))
            stage.replace(state_dir / 'state.json')
            deadline = monotonic() + args.timeout
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'The app exited during startup with code {process.returncode}. See {log}')
                url = instance.url
                packet = instance.command(url, 'status') if url else None
                if packet and packet['status'] == 'running':
                    return {'status': 'running', 'url': url, 'pid': process.pid, 'log': str(log)}
                sleep(0.15)
            raise RuntimeError(f'The app did not become ready within {args.timeout:g} seconds. See {log}')
        except (Exception, KeyboardInterrupt):
            if process:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                remove_instance(state_dir, Instance(directory, process.pid, options))
            else:
                shutil.rmtree(directory)
            raise


def stop_app(state_dir, wait):
    log = state_dir / 'app.log'
    if not state_dir.exists():
        return {'status': 'stopped', 'log': str(log)}
    with locked(state_dir):
        instance = read_instance(state_dir)
        if instance is None:
            return {'status': 'stopped', 'log': str(log)}
        if not instance.alive():
            remove_instance(state_dir, instance)
            return {'status': 'stopped', 'log': str(log)}
        marker = instance.directory / 'stopping'
        if not marker.exists():
            url = instance.url
            if not url or not instance.command(url, 'shutdown', 'POST'):
                raise RuntimeError(f'The managed app did not accept shutdown. See {log}')
            marker.touch()

    deadline = monotonic() + wait
    while instance.alive():
        if monotonic() >= deadline:
            return {'status': 'stopping', 'url': instance.url, 'pid': instance.pid, 'log': str(log)}
        sleep(0.15)
    with locked(state_dir):
        if read_instance(state_dir) == instance:
            remove_instance(state_dir, instance)
    return {'status': 'stopped', 'log': str(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    start = commands.add_parser('start', help='start the workbench and wait for its URL')
    status = commands.add_parser('status', help='inspect the managed instance')
    stop = commands.add_parser('stop', help='stop the managed instance and let active requests finish')
    for command in (start, status, stop):
        command.add_argument('--state-dir', type=Path, default=ROOT / '.agent-run')
    start.add_argument('--port', type=int, default=0, metavar='PORT')
    start.add_argument('--test-store', type=Path)
    start.add_argument('--mask-store', type=Path)
    start.add_argument('--timeout', type=float, default=120, metavar='SECONDS')
    stop.add_argument('--wait', type=float, default=210, metavar='SECONDS')
    args = parser.parse_args()
    state_dir = args.state_dir.resolve()
    try:
        if args.action == 'start':
            if not 0 <= args.port <= 65535:
                raise ValueError('--port must be between 0 and 65535')
            if not 0 < args.timeout < float('inf'):
                raise ValueError('--timeout must be a finite positive number of seconds')
            result = start_app(state_dir, args)
        elif args.action == 'stop':
            if not 0 <= args.wait < float('inf'):
                raise ValueError('--wait must be a finite nonnegative number of seconds')
            result = stop_app(state_dir, args.wait)
        else:
            result = app_status(state_dir)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        print(json.dumps({'status': 'error', 'error': str(error) or 'Interrupted',
                          'log': str(state_dir / 'app.log')}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
