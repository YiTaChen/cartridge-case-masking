"""Local Chrome replay on registered grayscale copies. Reference paths stay server-side."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

from engine import HERE, released
from prepare import sha

KEYS = ('red','green','cyan','drag')
PNG = b'\x89PNG\r\n\x1a\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--shards',type=int,default=4)
    opts = parser.parse_args()
    root = opts.root.resolve()
    entries = json.loads((root/'manifest.json').read_text())
    images = {row['id']:row for row in entries}
    prediction = root/'predictions'
    prediction.mkdir(exist_ok=True)
    batches = list(images)
    workers = min(opts.shards,len(batches))
    state = [dict(rows={}, done=False) for _ in range(workers)]
    engine, assets, model_provenance = released()
    batch_script = (HERE/'replay.js').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, data, mime):
            self.send_response(200)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if re.fullmatch('/verify/[0-9]+',path):
                self.send(b'<!doctype html><meta charset=utf-8><p id=result>WORKING</p><script src="/engine.js"></script><script src="/replay.js"></script>','text/html')
            elif path == '/engine.js':
                self.send(engine,'text/javascript')
            elif path == '/replay.js':
                self.send(batch_script,'text/javascript')
            elif re.fullmatch('/ids/[0-9]+',path):
                index = int(path.rsplit('/',1)[-1])
                queue = [{'id': key, 'mode': images[key].get('mode')}
                         for key in batches[index::workers]]
                self.send(json.dumps(queue).encode(),'application/json')
            elif path.startswith('/source/') and path[8:] in images:
                row = images[path[8:]]
                image = Path(row['gray_png'])
                if sha(image) != row['gray_sha256']:
                    return self.send_error(409,'Grayscale copy hash changed')
                self.send(image.read_bytes(),'image/png')
            elif re.fullmatch(r'/assets/[A-Za-z0-9_.-]+\.js',path):
                asset = assets/path.rsplit('/',1)[-1]
                if asset.is_file():
                    return self.send(asset.read_bytes(),'text/javascript')
                self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                operation, rank = self.path.strip('/').split('/')
                index = int(rank)
                length = int(self.headers['Content-Length'])
                if not 0 <= index < workers or not 0 < length < 3_500_000:
                    raise ValueError('Invalid request')
                obj = json.loads(self.rfile.read(length))
                allowed = set(batches[index::workers])
                worker = state[index]
                if operation == 'case':
                    id = obj['id']
                    if id not in allowed or id in worker['rows']:
                        raise ValueError('Unexpected or repeated ID')
                    row = images[id]
                    folder = prediction/id
                    folder.mkdir(exist_ok=True)
                    if not obj.get('error'):
                        if set(obj['layers']) != set(KEYS):
                            raise ValueError('Incomplete legacy output')
                        if (obj['width'], obj['height']) != (row['width'], row['height']):
                            raise ValueError('Browser input changed geometries')
                        for key in KEYS:
                            packet = obj['layers'][key]
                            png = base64.b64decode(packet.pop('png'),validate=True)
                            size = packet['size']
                            if not png.startswith(PNG) or any(int.from_bytes(png[j:j+4],'big') != size for j in (16,20)):
                                raise ValueError('Invalid binary mask')
                            (folder/f'{key}.png').write_bytes(png)
                    obj['gray_sha256'] = row['gray_sha256']
                    (folder/'metrics.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2))
                    worker['rows'][id] = obj
                elif operation == 'done':
                    if set(worker['rows']) != allowed:
                        raise ValueError('Incomplete shard')
                    worker['done'] = True
                    worker['user_agent'] = obj['userAgent']
                    if all(w['done'] for w in state):
                        rows = {id:r for w in state for id,r in w['rows'].items()}
                        result = {'reference_available_to_browser':False, 'models':model_provenance,
                                  'user_agents':sorted({w['user_agent'] for w in state}), 'cases':rows}
                        temp = root/'receipt.tmp'
                        temp.write_text(json.dumps(result,ensure_ascii=False,indent=2))
                        temp.replace(root/'receipt.json')
                else:
                    raise ValueError('Unrecognized operation')
            except (TypeError, ValueError, KeyError) as error:
                return self.send_error(400,str(error))
            self.send(b'{}','application/json')

        def log_message(self,*_):
            pass

    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        (root/'browser.port').write_text(f'http://127.0.0.1:{server.server_port}')
        server.serve_forever()


if __name__ == '__main__':
    main()
