"""Local compatible-provider and real HTTP contract checks; no external API calls."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from server import Jobs, Server
from translation import LLMConfig, TranslationError, Translator, validate_words


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append((self.path, self.headers.get('Authorization'), payload))
        if self.server.block:
            self.server.release.wait(5)
        self.send_response(self.server.code)
        if self.server.code == 302:
            self.send_header('Location', self.server.redirect)
        self.end_headers()
        self.wfile.write(self.server.body)


@contextmanager
def provider():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    server.requests, server.code, server.block = [], 200, False
    server.release = threading.Event()
    server.body = json.dumps({'choices': [{'message': {'content': 'Tôi đi học.'}, 'finish_reason': 'stop'}]}).encode()
    server.redirect = ''
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f'http://127.0.0.1:{server.server_port}/v1'
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join()


class TranslationTests(unittest.TestCase):
    def test_config_validation_and_secret_free_status(self):
        for options in ({'base_url': 'https://example.com/v1'}, {'model': 'model'},
                        {'base_url': 'https://key@example.com/v1', 'model': 'm'},
                        {'timeout': float('nan')}, {'timeout': 0}, {'api_key': 'a\nb'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                LLMConfig(**options)
        config = LLMConfig('https://example.com/v1', 'm', 'private-key')
        self.assertNotIn('private-key', repr(config))
        self.assertEqual(Translator(config).status(), {'configured': True, 'language': 'Vietnamese'})
        with patch.dict('os.environ', {'VSL_LLM_BASE_URL': 'http://localhost:1234/v1/', 'VSL_LLM_MODEL': 'local',
                                       'VSL_LLM_TIMEOUT': '15', 'VSL_LLM_LANGUAGE': 'English'}, clear=True):
            self.assertEqual(LLMConfig.from_env(), LLMConfig('http://localhost:1234/v1', 'local', timeout=15, language='English'))

    def test_word_limits_and_disabled_provider(self):
        for words in (None, [], 'hello', [1], [''], ['a\nb'], ['a' * 101], ['x'] * 101, ['x' * 100] * 41):
            with self.subTest(words=str(words)[:40]), self.assertRaises(TranslationError) as caught:
                validate_words(words)
            self.assertEqual(caught.exception.status, 422)
        self.assertEqual(validate_words([' Tôi ', 'đi', 'đi']), ['Tôi', 'đi', 'đi'])
        with self.assertRaises(TranslationError) as caught:
            Translator(LLMConfig()).translate(['Tôi'])
        self.assertEqual(caught.exception.status, 503)

    def test_actual_provider_request_and_snapshot(self):
        with provider() as (server, base):
            translator = Translator(LLMConfig(base, 'local-small', 'secret'))
            result = translator.translate(['Tôi', 'đi', 'học'])
            path, authorization, payload = server.requests[0]
            self.assertEqual((path, authorization), ('/v1/chat/completions', 'Bearer secret'))
            self.assertEqual(payload['model'], 'local-small')
            self.assertFalse(payload['stream'])
            self.assertEqual(json.loads(payload['messages'][1]['content']), result['words'])
            self.assertEqual(result['sentence'], 'Tôi đi học.')
            self.assertTrue(result['draft'])
            self.assertNotIn('secret', json.dumps(result))

    def test_invalid_provider_responses_release_capacity(self):
        with provider() as (server, base):
            translator = Translator(LLMConfig(base, 'm'))
            for body in (b'not JSON', b'{}', b'null', b'{"choices": []}', b'x' * 65537,
                         b'{"choices": [{"message": {"content": ""}}]}',
                         b'{"choices": [{"message": {"content": "half"}, "finish_reason": "length"}]}'):
                server.body = body
                with self.subTest(body=body[:30]), self.assertRaises(TranslationError):
                    translator.translate(['test'])
            server.body = b'{"choices": [{"message": {"content": "Recovered."}}]}'
            self.assertEqual(translator.translate(['test'])['sentence'], 'Recovered.')

    def test_custom_prompt_output_cap_and_non_thinking_contract(self):
        from local_qwen import PROMPT
        prompt = PROMPT.read_text(encoding='utf-8')
        with provider() as (server, base):
            translator = Translator(LLMConfig(base, 'm', system_prompt=prompt, max_tokens=128,
                                              require_non_thinking=True), capacity=1)
            translator.translate(['Tôi', 'đi', 'học'])
            payload = server.requests[-1][2]
            self.assertEqual(payload['messages'][0]['content'], prompt)
            self.assertEqual(payload['max_tokens'], 128)
            for message in ({'content': '<think>hmm</think>Tôi đi học.'},
                            {'content': 'Tôi đi học.', 'reasoning_content': 'hmm'}):
                server.body = json.dumps({'choices': [{'message': message}]}).encode()
                with self.assertRaisesRegex(TranslationError, 'reasoning'):
                    translator.translate(['Tôi'])

    def test_prompt_file_configuration(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'prompt.txt'
            with patch.dict('os.environ', {'VSL_LLM_PROMPT_FILE': str(path)}, clear=True):
                for content in (None, b'', b'x' * 32769, b'\xff'):
                    if content is not None:
                        path.write_bytes(content)
                    with self.assertRaises(ValueError):
                        LLMConfig.from_env()
                path.write_text('Viết câu tiếng Việt.', encoding='utf-8')
                self.assertEqual(LLMConfig.from_env().system_prompt, 'Viết câu tiếng Việt.')
        for value in (0, 4097, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                LLMConfig(max_tokens=value)

    def test_errors_redact_provider_body_and_do_not_follow_redirects(self):
        with provider() as (target, target_base), provider() as (server, base):
            translator = Translator(LLMConfig(base, 'm', 'private-key'))
            server.body = b'private-key with sensitive server details'
            for code, expected in ((401, 502), (403, 502), (429, 429), (500, 502), (302, 502)):
                server.code, server.redirect = code, target_base + '/chat/completions'
                with self.subTest(code=code), self.assertRaises(TranslationError) as caught:
                    translator.translate(['word'])
                self.assertEqual(caught.exception.status, expected)
                self.assertNotIn('private-key', str(caught.exception))
                self.assertNotIn(base, str(caught.exception))
            self.assertEqual(target.requests, [])

    def test_timeout_and_bounded_capacity(self):
        translator = Translator(LLMConfig('http://localhost:1234/v1', 'm'))
        with patch('translation.build_opener') as opener:
            opener.return_value.open.side_effect = TimeoutError()
            with self.assertRaises(TranslationError) as caught:
                translator.translate(['word'])
            self.assertEqual(caught.exception.status, 504)
        translator.slots.acquire(); translator.slots.acquire()
        try:
            with self.assertRaises(TranslationError) as caught:
                translator.translate(['word'])
            self.assertEqual(caught.exception.status, 429)
        finally:
            translator.slots.release(); translator.slots.release()

    def test_http_route_validation_health_and_real_provider(self):
        class Processor:
            def health(self):
                return {'status': 'ready'}
        with provider() as (upstream, base), tempfile.TemporaryDirectory() as root:
            jobs = Jobs(Processor(), root)
            server = Server(('127.0.0.1', 0), jobs, Translator(LLMConfig(base, 'm', 'server-secret')))
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            def request(method, path, body=None, content='application/json'):
                connection = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    connection.request(method, path, body, {'Content-Type': content})
                    response = connection.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    connection.close()
            try:
                status, health = request('GET', '/api/health')
                self.assertTrue(health['translation']['configured'])
                self.assertNotIn('server-secret', json.dumps(health))
                for body in ('[]', '{', '{}', '{"words": [""]}'):
                    self.assertEqual(request('POST', '/api/translate', body)[0], 422)
                self.assertEqual(request('POST', '/api/translate', '{}', 'text/plain')[0], 422)
                self.assertEqual(request('POST', '/api/translate', 'x' * 32769)[0], 422)
                status, result = request('POST', '/api/translate', json.dumps({'words': ['Tôi', 'đi', 'học']}))
                self.assertEqual(status, 200)
                self.assertEqual(result['sentence'], 'Tôi đi học.')
                self.assertEqual(len(upstream.requests), 1)
            finally:
                server.shutdown(); server.server_close(); thread.join(); jobs.close()


if __name__ == '__main__':
    unittest.main()
