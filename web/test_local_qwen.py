"""Managed CPU deployment invariants without loading model weights in unit tests."""
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import Mock, patch

from local_qwen import LocalQwen, LocalQwenError, PROMPT, PROMPT_SHA256, digest
from translation import TranslationError


class LocalQwenTests(unittest.TestCase):
    def test_pinned_cpu_command_and_canonical_prompt(self):
        command = LocalQwen.command(12345, '/tmp/key-file')
        for option, value in (('-t', '2'), ('-tb', '2'), ('-np', '1'), ('-ngl', '0'),
                              ('--host', '127.0.0.1'), ('--port', '12345'),
                              ('--reasoning-budget', '0'), ('--api-key-file', '/tmp/key-file')):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertEqual(json.loads(command[command.index('--chat-template-kwargs') + 1]), {'enable_thinking': False})
        self.assertEqual(digest(PROMPT), PROMPT_SHA256)

    def test_missing_and_changed_assets_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as root, patch('local_qwen.RUNTIME', Path(root) / 'missing'):
            with self.assertRaisesRegex(LocalQwenError, 'runtime missing'):
                LocalQwen().validate_assets()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'runtime'; path.write_text('changed')
            with patch('local_qwen.RUNTIME', path), self.assertRaisesRegex(LocalQwenError, 'checksum'):
                LocalQwen().validate_assets()

    def test_warmup_configuration_auth_and_owned_cleanup(self):
        process = Mock(pid=12345); process.poll.return_value = None
        requests = []
        def request(path, data=None):
            requests.append(path)
            return {'/health': {'status': 'ok'}, '/props': {'total_slots': 1, 'model_path': str(__import__('local_qwen').MODEL)},
                    '/apply-template': {'prompt': 'test<think>\n\n</think>'}}[path]
        with tempfile.TemporaryDirectory() as root, patch.object(LocalQwen, 'validate_assets'), \
                patch('local_qwen.subprocess.Popen', return_value=process) as launch, \
                patch.object(LocalQwen, '_request', side_effect=request), \
                patch('local_qwen.Translator.translate', return_value={'sentence': 'Tôi ăn cơm.'}) as warmup, \
                patch('local_qwen.os.killpg') as kill:
            local = LocalQwen(Path(root) / 'server.log').start()
            config = local.translator.config
            self.assertEqual(config.system_prompt, PROMPT.read_text(encoding='utf-8'))
            self.assertEqual(config.max_tokens, 128)
            self.assertTrue(config.require_non_thinking)
            warmup.assert_called_once_with(['Tôi', 'ăn', 'cơm'])
            self.assertEqual(requests, ['/health', '/props', '/apply-template'])
            key_path = Path(launch.call_args.args[0][launch.call_args.args[0].index('--api-key-file') + 1])
            self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(key_path.read_text().strip(), config.api_key)
            self.assertNotIn(config.api_key, repr(launch.call_args))
            self.assertNotIn(config.api_key, json.dumps(local.status()))
            self.assertTrue(local.status()['configured'])
            local.translator.slots.acquire()
            try:
                self.assertFalse(local.translator.slots.acquire(blocking=False))
            finally:
                local.translator.slots.release()
            local.close()
            kill.assert_called_once_with(12345, signal.SIGTERM)
            self.assertFalse(key_path.exists())
            self.assertFalse(local.status()['configured'])
            process.poll.return_value = 0
            local.close()

    def test_failed_start_cleans_child_and_key(self):
        process = Mock(pid=12346); process.poll.return_value = None
        with tempfile.TemporaryDirectory() as root, patch.object(LocalQwen, 'validate_assets'), \
                patch('local_qwen.subprocess.Popen', return_value=process) as launch, \
                patch.object(LocalQwen, '_request', side_effect=[{'status': 'ok'}, {'total_slots': 2}]), \
                patch('local_qwen.os.killpg') as kill:
            local = LocalQwen(Path(root) / 'server.log')
            with self.assertRaisesRegex(LocalQwenError, 'unexpected model or slot'):
                local.start()
            key_path = Path(launch.call_args.args[0][launch.call_args.args[0].index('--api-key-file') + 1])
            self.assertFalse(key_path.exists())
            kill.assert_called_once_with(12346, signal.SIGTERM)
            self.assertFalse(local.status()['configured'])
            with self.assertRaises(TranslationError) as caught:
                local.translate(['word'])
            self.assertEqual(caught.exception.status, 503)


if __name__ == '__main__':
    unittest.main()
