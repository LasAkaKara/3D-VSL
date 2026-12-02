import threading
import unittest

from phone_camera import PhoneCameras, TTL_SECONDS
from processing import ClipError


class PhoneCameraTest(unittest.TestCase):
    def setUp(self):
        self.now = [0.0]
        self.cameras = PhoneCameras(clock=lambda: self.now[0])
        self.pair = self.cameras.create()
        self.id, self.owner, self.phone = self.pair['id'], self.pair['owner_token'], self.pair['phone_token']

    def test_offer_answer_round_trip(self):
        self.assertEqual(self.cameras.signal(self.id, self.phone, 'offer', 'v=0 offer'), {'version': 1})
        self.assertEqual(self.cameras.wait(self.id, self.owner, after=0, timeout=0), {'version': 1, 'offer': 'v=0 offer', 'joined': True})
        self.cameras.signal(self.id, self.owner, 'answer', 'v=0 answer', version=1)
        self.assertEqual(self.cameras.wait(self.id, self.phone, after=1, timeout=0), {'version': 1, 'answer': 'v=0 answer'})

    def test_restarted_phone_invalidates_old_answer(self):
        self.cameras.signal(self.id, self.phone, 'offer', 'first')
        self.cameras.signal(self.id, self.phone, 'offer', 'second')
        with self.assertRaises(ClipError):
            self.cameras.signal(self.id, self.owner, 'answer', 'late', version=1)
        self.assertEqual(self.cameras.wait(self.id, self.owner, after=1, timeout=0)['offer'], 'second')

    def test_roles_and_tokens_are_enforced(self):
        for token, kind in ((self.owner, 'offer'), (self.phone, 'answer')):
            with self.assertRaises(ClipError):
                self.cameras.signal(self.id, token, kind, 'sdp', version=0)
        with self.assertRaises(ClipError):
            self.cameras.wait(self.id, 'wrong', timeout=0)
        with self.assertRaises(ClipError):
            self.cameras.close(self.id, self.phone)
        with self.assertRaises(ClipError):
            self.cameras.signal(self.id, self.phone, 'offer', 'x' * (64 * 1024 + 1))

    def test_wait_wakes_on_offer(self):
        result = {}
        waiter = threading.Thread(target=lambda: result.update(self.cameras.wait(self.id, self.owner, timeout=5)))
        waiter.start()
        self.cameras.signal(self.id, self.phone, 'offer', 'sdp')
        waiter.join(2)
        self.assertEqual(result.get('offer'), 'sdp')

    def test_code_joins_once_and_locks_out_guessing(self):
        joined = self.cameras.join(self.pair['code'])
        self.assertEqual(joined, {'id': self.id, 'phone_token': self.phone})
        with self.assertRaises(ClipError):
            self.cameras.join(self.pair['code'])
        other = self.cameras.create()
        wrong = f"{(int(other['code']) + 1) % 10 ** 6:06d}"
        for _ in range(20):
            with self.assertRaises(ClipError):
                self.cameras.join(wrong)
        with self.assertRaisesRegex(ClipError, 'Too many'):
            self.cameras.join(other['code'])
        self.now[0] += 61
        self.assertEqual(self.cameras.join(other['code'])['id'], other['id'])

    def test_pairs_expire(self):
        self.now[0] = TTL_SECONDS + 1
        self.cameras.create()
        with self.assertRaises(ClipError):
            self.cameras.wait(self.id, self.owner, timeout=0)


if __name__ == '__main__':
    unittest.main()
