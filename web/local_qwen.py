"""Owned, authenticated CPU-only Qwen service for the website's Translate action."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from translation import LLMConfig, NoRedirect, TranslationError, Translator

WEB = Path(__file__).resolve().parent
LOCAL = WEB / '.local-llm'
RUNTIME = LOCAL / 'llama-b12359/llama-b12359/llama-server'
MODEL = LOCAL / 'Qwen3-1.7B-Q8_0.gguf'
PROMPT = WEB / 'prompts/vietnamese_sentence.txt'
MODEL_SHA256 = '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a'
RUNTIME_SHA256 = 'cf07a7d6b6d2c61064105cc0a81360cb5830aacd3d1a949b80eaea3a96fa409f'
PROMPT_SHA256 = 'b47d7f7a5ba7d7d2e16fdb2b63fc3a1023432df14d1235ec8f085494af0c8250'
MODEL_ALIAS = 'qwen3-1.7b-local'


class LocalQwenError(ValueError):
    pass


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class LocalQwen:
    """Own exactly one CPU language process; pose inference stays independent."""
    def __init__(self, log_path=None):
        self.log_path = Path(log_path or LOCAL / 'server.log')
        self.process = self.translator = self._directory = self._log = None
        self.ready = False
        self.port = None

    def validate_assets(self):
        for label, path, expected in (('runtime', RUNTIME, RUNTIME_SHA256),
                                      ('model', MODEL, MODEL_SHA256), ('prompt', PROMPT, PROMPT_SHA256)):
            if not path.is_file():
                raise LocalQwenError(f'Local Qwen {label} missing: {path}. Restore the pinned local assets or use --llm env/off.')
            if digest(path) != expected:
                raise LocalQwenError(f'Local Qwen {label} checksum differs from the tested version: {path}.')
        if not os.access(RUNTIME, os.X_OK):
            raise LocalQwenError('Local Qwen runtime is not executable.')

    @staticmethod
    def command(port, key_file):
        return [str(RUNTIME), '-m', str(MODEL), '--alias', MODEL_ALIAS,
                '--host', '127.0.0.1', '--port', str(port), '--api-key-file', str(key_file),
                '-t', '2', '-tb', '2', '-np', '1', '-c', '2048', '-ngl', '0', '-n', '128',
                '--poll', '0', '--poll-batch', '0', '--jinja',
                '--chat-template-kwargs', '{"enable_thinking":false}', '--reasoning-budget', '0',
                '--temp', '0.7', '--top-p', '0.8', '--top-k', '20', '--seed', '42']

    def _request(self, path, data=None):
        config = self.translator.config
        request = Request(f'http://127.0.0.1:{self.port}' + path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + config.api_key})
        with build_opener(NoRedirect()).open(request, timeout=3) as response:
            return json.loads(response.read(131073))

    def start(self):
        if self.ready and self.process.poll() is None:
            return self
        self.validate_assets()
        try:
            self._directory = tempfile.TemporaryDirectory(prefix='vsl-local-qwen-')
            key_file = Path(self._directory.name) / 'api-key'
            key = secrets.token_urlsafe(32)
            descriptor = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'w') as handle:
                handle.write(key + '\n')
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                self.port = listener.getsockname()[1]
            config = LLMConfig(base_url=f'http://127.0.0.1:{self.port}/v1', model=MODEL_ALIAS,
                api_key=key, language='Vietnamese', system_prompt=PROMPT.read_text(encoding='utf-8'),
                max_tokens=128, require_non_thinking=True)
            self.translator = Translator(config, capacity=1)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open('a', encoding='utf-8')
            environment = {name: value for name, value in os.environ.items() if not name.startswith('LLAMA_')}
            environment.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            self.process = subprocess.Popen(self.command(self.port, key_file), stdin=subprocess.DEVNULL,
                stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True, env=environment)
            deadline = time.monotonic() + 90
            while True:
                if self.process.poll() is not None:
                    raise LocalQwenError(f'Local Qwen exited during startup. Check {self.log_path}.')
                try:
                    if self._request('/health').get('status') == 'ok':
                        break
                except HTTPError as error:
                    error.close()
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise LocalQwenError(f'Local Qwen startup timed out. Check {self.log_path}.')
                time.sleep(.1)
            properties = self._request('/props')
            if properties.get('total_slots') != 1 or Path(properties.get('model_path', '')).resolve() != MODEL.resolve():
                raise LocalQwenError('Local Qwen loaded an unexpected model or slot configuration.')
            template = self._request('/apply-template', {'messages': [{'role': 'user', 'content': 'test'}]})
            if '<think>\n\n</think>' not in template.get('prompt', ''):
                raise LocalQwenError('Local Qwen did not apply the non-thinking chat template.')
            # Pay prompt prefill before the UI becomes ready; discard warmup text.
            self.translator.translate(['Tôi', 'ăn', 'cơm'])
            self.ready = True
            return self
        except BaseException as error:
            self.close()
            if isinstance(error, (OSError, TranslationError)):
                raise LocalQwenError(f'Could not prepare local Qwen. Check {self.log_path}.') from None
            raise

    def status(self):
        available = bool(self.ready and self.process and self.process.poll() is None)
        return {'configured': available, 'language': 'Vietnamese', 'provider': 'local',
                'model': 'Qwen3-1.7B-Q8_0', 'device': 'cpu', 'threads': 2, 'slots': 1,
                'thinking': False, 'prompt_sha256': PROMPT_SHA256}

    def translate(self, words):
        if not self.status()['configured']:
            raise TranslationError('Local sentence model is unavailable. Restart the website server; your words are preserved.', 503)
        return self.translator.translate(words)

    def close(self):
        self.ready = False
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        if self._log:
            self._log.close(); self._log = None
        if self._directory:
            self._directory.cleanup(); self._directory = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
