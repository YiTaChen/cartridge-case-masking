"""Isolate a headless Chrome process per shard and verify complete provenance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from contextlib import ExitStack
from engine import HERE, WORK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--shards',type=int,default=4)
    opts = parser.parse_args()
    root = opts.root.resolve()
    expected = json.loads((root/'manifest.json').read_text())
    if not expected:
        raise ValueError('No inputs for browser replay')
    shards = min(len(expected), opts.shards)
    paths = [root/'browser.port',root/'receipt.json']
    for path in paths:
        path.unlink(missing_ok=True)
    jobs = []
    with ExitStack() as stack:
        log = stack.enter_context((root/'server.log').open('w'))
        server = subprocess.Popen([sys.executable,str(HERE/'serve.py'),str(root),'--shards',str(shards)],stdout=log,stderr=subprocess.STDOUT)
        try:
            limit = time.monotonic()+20
            while not paths[0].exists():
                if server.poll() is not None or time.monotonic()>limit:
                    raise RuntimeError((root/'server.log').read_text())
                time.sleep(.1)
            url = paths[0].read_text()
            for rank in range(shards):
                target = root/f'chrome-{rank}.log'
                fout = stack.enter_context(target.open('w'))
                chrome = WORK/'physical_review'/'browser'/'chrome.js'
                jobs.append(subprocess.Popen(['node',str(chrome),url,str(rank)],stdout=fout,stderr=subprocess.STDOUT))
            for rank, job in enumerate(jobs):
                if job.wait(timeout=545):
                    raise RuntimeError((root/f'chrome-{rank}.log').read_text())
        finally:
            for job in jobs:
                if job.poll() is None:
                    job.terminate()
            server.terminate()
            server.wait(timeout=15)
    data=json.loads(paths[1].read_text())
    assert {r['id']:r['gray_sha256'] for r in expected} == {id:r['gray_sha256'] for id,r in data['cases'].items()}
    print('Chrome complete',len(data['cases']),'errors',sum(bool(r.get('error')) for r in data['cases'].values()),paths[1])


if __name__ == '__main__':
    main()
