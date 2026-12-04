"""Read-only CF experiment explorer. No training imports, writes, or API calls."""
import argparse
import base64
from collections import Counter
from datetime import datetime
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import threading
from urllib.parse import unquote, urlsplit

STATIC = Path(__file__).parent / 'static'
ALLOWED = {'.json', '.jsonl', '.txt', '.log', '.png', '.npy'}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Experiment:
    def __init__(self, path, stdout=None, evaluation_dir=None):
        self.path = Path(path).resolve()
        if not (self.path / 'args.json').is_file():
            raise ValueError('Select an experiment directory containing args.json')
        self.stdout = Path(stdout).resolve() if stdout else None
        self.evaluation_dir = Path(evaluation_dir).resolve() if evaluation_dir else None
        self.cache = {}
        self.lock = threading.RLock()

    def files(self):
        files = {p.name: p for p in self.path.iterdir() if p.is_file() and p.suffix in ALLOWED}
        if self.evaluation_dir:
            for path in self.evaluation_dir.iterdir():
                if path.name in {'res.txt', 'adaptive_combination.png', 'profit_curves.png'} or re.fullmatch(
                        r'pool_\d+\.metrics\.json|(?:valid_)?ret_s(?:_dates)?\.npy', path.name):
                    files[path.name] = path
        if self.stdout and self.stdout.is_file():
            files["stdout.log"] = self.stdout
        return files

    def file(self, name):
        # Exact manifest lookup. Only stdout.log may point to its launch directory.
        p = self.files().get(name)
        if p is None or (p.is_symlink() and name != 'stdout.log'):
            raise FileNotFoundError(name)
        return p

    def text(self, name):
        return self.file(name).read_text(encoding='utf-8', errors='replace')

    def json(self, name, default=None):
        try:
            return json.loads(self.text(name))
        except FileNotFoundError:
            return default

    def records(self, name):
        path = self.file(name)
        st = path.stat()
        signature = (st.st_mtime_ns, st.st_size)
        cached = self.cache.get(name)
        if cached and cached[0] == signature:
            return cached[1]
        records, warnings = [], []
        for line, raw in enumerate(self.text(name).splitlines(), 1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError('Expected JSON object')
                records.append(dict(line=line, value=value))
            except ValueError as exc:
                warnings.append(dict(file=name, line=line, error=str(exc), raw=raw))
        result = dict(records=records, warnings=warnings)
        self.cache[name] = (signature, result)
        return result

    def rounds(self):
        numbers = set()
        for name in self.files():
            match = re.fullmatch(r'(?:round_(\d+)\.jsonl|pool_(\d+)\.json)', name)
            if match:
                numbers.add(int(match[1] or match[2]))
        return sorted(numbers)

    def round(self, number):
        name = f'round_{number}.jsonl'
        parsed = self.records(name) if name in self.files() else dict(records=[], warnings=[])
        pool = self.json(f'pool_{number}.json')
        before = self.json(f'pool_{number-1}.json') if number else None
        metrics = self.json(f'pool_{number}.metrics.json', {})
        return dict(number=number, **parsed, pool=pool, before=before, metrics=metrics)

    def meta(self):
        summaries, warnings = [], []
        for n in self.rounds():
            r = self.round(n)
            events = [e['value'] for e in r['records']]
            counts = Counter(e.get('event', 'unknown') for e in events)
            update = next((e for e in reversed(events) if e.get('event') == 'update'), None)
            selected = next((e for e in events if e.get('event') == 'parent_selection'), {})
            errors = sum(v for k,v in counts.items() if 'error' in k or k.startswith('invalid'))
            summaries.append(dict(number=n, counts=dict(counts), parents=len(selected.get('parents', [])),
                offspring=counts.get('proposal', 0), admitted=len(update.get('added', [])) if update else 0,
                errors=errors, skipped=counts.get('llm_parent_skipped', 0), metrics=r['metrics'],
                utility=(r['pool'] or {}).get('utility'), evaluated=bool(r['metrics']),
                pool_size=len((r['pool'] or {}).get('exprs', [])),
                complete=bool(r['pool'] and (n == 0 or update)),
                requests=counts.get('llm_request', 0), responses=counts.get('llm_response', 0)))
            warnings.extend(r['warnings'])
        args = self.json('args.json', {})
        complete = [r for r in summaries if r['complete'] and r['number'] > 0]
        return dict(name=self.path.name, path=str(self.path), args=args,
                    generated_at=datetime.now().astimezone().isoformat(), rounds=summaries,
                    complete=len(complete), planned=args.get('rounds'), warnings=warnings,
                    files=[dict(name=n, size=p.stat().st_size) for n,p in sorted(self.files().items())])

    def api(self, route):
        with self.lock:
            if route == '/api/meta':
                return self.meta()
            if re.fullmatch(r'/api/round/\d+', route):
                return self.round(int(route.rsplit('/',1)[1]))
            if route == '/api/lineage':
                return self.json('lineage.json', [])
            if route == '/api/memory':
                return self.json('memory.json', {})
            if route.startswith('/api/text/'):
                return dict(text=self.text(route.removeprefix('/api/text/')))
            raise FileNotFoundError(route)


def page(embedded=''):
    return (STATIC / 'index.html').read_text().replace('/*STYLE*/', (STATIC/'style.css').read_text()).replace(
        '/*SCRIPT*/', (STATIC/'app.js').read_text()).replace('<!--SNAPSHOT-->', embedded)


def export(experiment, destination):
    meta = experiment.meta()
    payload = dict(api={'/api/meta': meta, '/api/lineage': experiment.api('/api/lineage'),
                        '/api/memory': experiment.api('/api/memory')}, files={})
    for r in meta['rounds']:
        payload['api'][f"/api/round/{r['number']}"] = experiment.round(r['number'])
    for name in experiment.files():
        content = experiment.file(name).read_bytes()
        if Path(name).suffix in {'.json', '.jsonl', '.txt', '.log'}:
            try:
                payload['files'][name] = dict(text=content.decode('utf-8'))
                continue
            except UnicodeDecodeError:
                pass
        payload['files'][name] = dict(base64=base64.b64encode(content).decode())
    packed = base64.b64encode(gzip.compress(dumps(payload).encode(), compresslevel=6)).decode()
    destination = Path(destination).resolve()
    if destination.is_relative_to(experiment.path):
        raise ValueError('Export outside the experiment directory to preserve source artifacts')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page(f'<script id="snapshot" type="application/octet-stream">{packed}</script>'))
    print(f'Exported {destination} ({destination.stat().st_size / 1024**2:.1f} MiB)', flush=True)


def serve(experiment, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = unquote(urlsplit(self.path).path)
            try:
                if route in ('/', '/index.html'):
                    body, kind = page().encode(), 'text/html; charset=utf-8'
                elif route.startswith('/api/'):
                    body, kind = dumps(experiment.api(route)).encode(), 'application/json; charset=utf-8'
                elif route.startswith('/files/'):
                    p = experiment.file(route.removeprefix('/files/'))
                    body, kind = p.read_bytes(), mimetypes.guess_type(p.name)[0] or 'application/octet-stream'
                else:
                    raise FileNotFoundError(route)
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(body)
            except (FileNotFoundError, ValueError) as exc:
                self.send_error(404, str(exc))
            except BrokenPipeError:
                pass
        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'CF Observatory http://localhost:{server.server_port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Experiment log directory')
    parser.add_argument('--stdout', type=Path, help='Include the launch stdout.log in this view')
    parser.add_argument('--evaluation-dir', type=Path, help='Read metrics and plots for this run from a separate evaluation directory')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--export', type=Path, help='Export a self-contained HTML snapshot and exit')
    args = parser.parse_args()
    experiment = Experiment(args.run, args.stdout, args.evaluation_dir)
    export(experiment, args.export) if args.export else serve(experiment, args.port)
