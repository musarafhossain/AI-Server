"""T16 regression tests: binary-frame error correlation (D1), status->code registry (D4), effective
live session limit (D5)."""
import struct
import unittest

import test_ai_socket as base
from server.api.ai_socket import _error
from test_ai_socket import frame


class BinaryErrorCorrelationTests(unittest.TestCase):
    make, setUp, tearDown, remake, connect = (base.AISocketTests.make, base.AISocketTests.setUp,
                                              base.AISocketTests.tearDown, base.AISocketTests.remake,
                                              base.AISocketTests.connect)

    def binary_error(self, peer, data):
        peer.ws.send_bytes(data)
        m = peer.next(lambda m: m.get('type') == 'error')
        return m

    def test_unparseable_header_invents_neither_id_nor_op(self):
        peer, _ = self.connect()
        bad = [b'\x00\x01', struct.pack('>I', 999) + b'{}', struct.pack('>I', 5) + b'nope!',
               frame([1, 2], b'')]
        for data in bad:
            m = self.binary_error(peer, data)
            self.assertIsNone(m['id'], m)
            self.assertIsNone(m['op'], m)
            self.assertEqual((m['error']['code'], m['error']['status']), ('bad_request', 400))

    def test_invalid_id_keeps_recoverable_op_but_never_echoes_id(self):
        peer, _ = self.connect()
        for op in ('live.audio', 'artifact.chunk'):
            m = self.binary_error(peer, frame({'v': 1, 'op': op, 'id': 'bad id!'}, b'x'))
            self.assertIsNone(m['id'], m)
            self.assertEqual(m['op'], op)
            self.assertEqual(m['error']['status'], 400)
        m = self.binary_error(peer, frame({'v': 1, 'op': 'mystery', 'id': 7}, b'x'))
        self.assertIsNone(m['id'])
        self.assertIsNone(m['op'])

    def test_valid_id_is_correlated_on_live_audio_errors(self):
        peer, _ = self.connect()
        m = self.binary_error(peer, frame({'v': 1, 'op': 'live.audio', 'id': 'aud-1', 'owner': 'user-a',
                                           'session_id': 'missing', 'seq': 0}, b'\x00\x00'))
        self.assertEqual((m['id'], m['op']), ('aud-1', 'live.audio'))


class ErrorCodeRegistryTests(unittest.TestCase):
    def test_status_fallbacks_for_410_500_504(self):
        for status, code in ((410, 'gone'), (500, 'internal'), (504, 'timeout')):
            self.assertEqual(_error('r1', 'x', status, 'msg')['error']['code'], code)

    def test_explicit_code_still_wins(self):
        self.assertEqual(_error('r1', 'x', 410, {'error': 'source_audio_expired', 'message': 'm'})
                         ['error']['code'], 'source_audio_expired')
        self.assertEqual(_error('r1', 'x', 504, {'error': 'stop_timeout', 'message': 'm'})
                         ['error']['code'], 'stop_timeout')
        self.assertEqual(_error('r1', 'x', 418, 'm')['error']['code'], 'error')


class EffectiveLiveLimitTests(unittest.TestCase):
    make, tearDown, connect = base.AISocketTests.make, base.AISocketTests.tearDown, base.AISocketTests.connect

    def setUp(self):
        pass

    def limit(self, **kw):
        self.make(**kw)
        _, ack = self.connect()
        return ack['limits']['live_max_sessions']

    def test_reports_resource_cap_when_lower_than_socket_cap(self):
        self.assertEqual(self.limit(max_live_connections=50, resource_max_live_sessions=3), 3)

    def test_defaults_to_live_sessions_and_socket_cap_bounds_it(self):
        self.assertEqual(self.limit(max_live_connections=50, live_sessions=2), 2)

    def test_socket_cap_wins_when_lowest(self):
        self.assertEqual(self.limit(max_live_connections=1, resource_max_live_sessions=8), 1)


if __name__ == '__main__':
    unittest.main()
