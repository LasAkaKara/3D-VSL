"""Pair one phone camera with one Studio page: relay a single WebRTC offer/answer, nothing else.

Media never touches the server; it flows phone -> browser over the local network. ICE candidates are
gathered before the offer is sent (non-trickle), so one description each way is enough.
"""
import secrets
import threading
import time
import uuid

from processing import ClipError

TTL_SECONDS = 1800
MAX_PAIRS = 8
MAX_SDP_BYTES = 64 * 1024
WAIT_SECONDS = 20
MAX_FAILED_JOINS = 20  # wrong codes per lockout window, across all pairs
LOCKOUT_SECONDS = 60


class PhoneCameras:
    def __init__(self, clock=time.monotonic):
        self.pairs, self.clock = {}, clock
        self.failed_joins, self.failed_since = 0, clock()
        self.changed = threading.Condition()

    def _prune(self):
        now = self.clock()
        for key in [key for key, pair in self.pairs.items() if now - pair['touched'] > TTL_SECONDS]:
            del self.pairs[key]

    def create(self):
        with self.changed:
            self._prune()
            if len(self.pairs) >= MAX_PAIRS:
                raise ClipError('Too many phone cameras are paired. Close one and retry.')
            pair_id = uuid.uuid4().hex
            self.pairs[pair_id] = dict(owner=secrets.token_urlsafe(24), phone=secrets.token_urlsafe(24),
                                       code=f'{secrets.randbelow(10 ** 6):06d}', joined=False,
                                       version=0, offer=None, answer=None, touched=self.clock())
            pair = self.pairs[pair_id]
            return {'id': pair_id, 'owner_token': pair['owner'], 'phone_token': pair['phone'], 'code': pair['code']}

    def join(self, code):
        """Phone: trade the 6-digit code shown on the Studio page for the pairing (once)."""
        with self.changed:
            self._prune()
            now = self.clock()
            if now - self.failed_since > LOCKOUT_SECONDS:
                self.failed_joins, self.failed_since = 0, now
            if self.failed_joins >= MAX_FAILED_JOINS:
                raise ClipError('Too many wrong codes. Wait a minute and retry.')
            for pair_id, pair in self.pairs.items():
                if not pair['joined'] and isinstance(code, str) and code.isascii() and secrets.compare_digest(code.strip(), pair['code']):
                    pair.update(joined=True, touched=now)
                    self.changed.notify_all()
                    return {'id': pair_id, 'phone_token': pair['phone']}
            self.failed_joins += 1
            raise ClipError('That code is not valid. Check the code on the Studio page.')

    def _member(self, pair_id, token):
        pair = self.pairs.get(pair_id)
        if pair is None:
            raise ClipError('This phone pairing expired. Pair the phone again.')
        for role in ('owner', 'phone'):
            if isinstance(token, str) and secrets.compare_digest(token, pair[role]):
                pair['touched'] = self.clock()
                return pair, role
        raise ClipError('This phone pairing link is not valid.')

    def signal(self, pair_id, token, kind, sdp, version=None):
        """Phone posts a new offer (bumps the version); the page answers that exact version."""
        if not isinstance(sdp, str) or not 0 < len(sdp.encode()) <= MAX_SDP_BYTES:
            raise ClipError('Send a WebRTC session description up to 64 KiB.')
        with self.changed:
            pair, role = self._member(pair_id, token)
            if (role, kind) == ('phone', 'offer'):
                pair.update(version=pair['version'] + 1, offer=sdp, answer=None)
            elif (role, kind) == ('owner', 'answer'):
                if version != pair['version'] or pair['offer'] is None:
                    raise ClipError('The phone restarted its camera. Waiting for its new offer.')
                pair['answer'] = sdp
            else:
                raise ClipError('Unexpected signalling message.')
            self.changed.notify_all()
            return {'version': pair['version']}

    def wait(self, pair_id, token, after=0, timeout=WAIT_SECONDS):
        """Page: the next offer newer than `after`. Phone: the answer to its current offer."""
        deadline = self.clock() + timeout
        with self.changed:
            while True:
                pair, role = self._member(pair_id, token)
                if role == 'owner' and pair['offer'] and pair['version'] > after:
                    return {'version': pair['version'], 'offer': pair['offer'], 'joined': True}
                if role == 'phone' and pair['answer'] and pair['version'] == after:
                    return {'version': pair['version'], 'answer': pair['answer']}
                remaining = deadline - self.clock()
                if remaining <= 0:
                    return {'version': pair['version'], 'joined': pair['joined']}
                self.changed.wait(remaining)

    def close(self, pair_id, token):
        with self.changed:
            pair, role = self._member(pair_id, token)
            if role != 'owner':
                raise ClipError('Only the Studio page can close this pairing.')
            del self.pairs[pair_id]
            self.changed.notify_all()
            return {'closed': True}
