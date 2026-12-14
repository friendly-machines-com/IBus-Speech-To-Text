# SPDX-License-Identifier: GPL-3.0-or-later
import unittest

import numpy as np

from sttvad import STTPauseBuffer, STTVad


def tone(ms, amplitude=0.1):
    t = np.arange(ms * STTVad.SAMPLE_RATE // 1000) / STTVad.SAMPLE_RATE
    return (amplitude * np.cos(2 * np.pi * 500 * t)).astype(np.float32)


def silence(ms):
    return np.zeros(ms * STTVad.SAMPLE_RATE // 1000, dtype=np.float32)


class PauseBufferTest(unittest.TestCase):
    def setUp(self):
        self.buffer = STTPauseBuffer()

    def test_short_phrase_and_partial_packets(self):
        # A pause shorter than 400 ms must not split a phrase.
        audio = np.concatenate([tone(300), silence(380), tone(200), silence(400)])
        for block in np.array_split(audio[:-1], 43):
            self.assertEqual(self.buffer.process(block), [])
        segment, = self.buffer.process(audio[-1:])
        np.testing.assert_array_equal(segment, audio)
        self.assertIsNone(self.buffer.flush())

    def test_two_phrases_and_tail_in_one_packet(self):
        first = np.concatenate([tone(400), silence(400)])
        second = np.concatenate([tone(250, 0.002), tone(510), silence(400)])
        tail = tone(47, 0.002)
        a, b = self.buffer.process(np.concatenate([first, second, tail]))
        np.testing.assert_array_equal(a, first)
        np.testing.assert_array_equal(b, second)
        np.testing.assert_array_equal(self.buffer.flush(), tail)
        self.assertIsNone(self.buffer.flush())

    def test_six_second_fallback_for_continuous_or_undetected_speech(self):
        for level in (0.1, 0.002):
            with self.subTest(level=level):
                audio = tone(6051, level)
                split = STTVad.SAMPLE_RATE * 6
                self.assertEqual(self.buffer.process(audio[:split-1]), [])
                segment, = self.buffer.process(audio[split-1:])
                np.testing.assert_array_equal(segment, audio[:split])
                np.testing.assert_array_equal(self.buffer.flush(), audio[split:])

    def test_discard_resets_detector_and_samples(self):
        self.buffer.process(np.concatenate([tone(300), silence(391)]))
        self.buffer.reset()
        self.assertEqual(self.buffer.process(silence(13000)), [])
        self.assertIsNone(self.buffer.flush())
        self.buffer.process(tone(83))
        np.testing.assert_array_equal(self.buffer.flush(), tone(83))
