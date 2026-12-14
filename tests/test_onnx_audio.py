# SPDX-License-Identifier: GPL-3.0-or-later
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gi
import numpy as np

gi.require_version('Gst', '1.0')
from gi.repository import Gst

from sttgstonnxasr import STTGstOnnxAsr
from test_pause_buffer import silence, tone


@unittest.skipUnless(os.getenv('GSETTINGS_BACKEND') == 'memory', 'use tests/run')
class OnnxAudioTest(unittest.TestCase):
    def setUp(self):
        Gst.init(None)
        pipeline = 'fakesrc num-buffers=0 ! appsink name=OnnxAsrSink'
        with patch.multiple(STTGstOnnxAsr, _pipeline_def=pipeline, _pipeline_def_alt=pipeline,
                            _set_model=lambda self: None):
            self.engine = STTGstOnnxAsr(current_locale=Mock())
        self.addCleanup(self.engine.destroy)
        self.engine._recognizer = Mock()
        # Inspect the queue without a background reader or a real microphone.
        self.engine._process_thread = Mock()

    def feed(self, audio, change_focus=False):
        pcm = (audio * 32768).astype('<i2')
        sample = Gst.Sample.new(Gst.Buffer.new_wrapped(pcm.tobytes()), None, None, None)

        def pull(signal):
            if change_focus:
                self.engine.discard_pending()
            return sample

        result = self.engine._on_new_sample(SimpleNamespace(emit=pull))
        self.assertEqual(result, Gst.FlowReturn.OK)
        return pcm.astype(np.float32) / 32768

    def test_pause_then_stop_queues_each_sample_once(self):
        audio = self.feed(np.concatenate([tone(300), silence(400), tone(75)]))
        queue = self.engine._process_queue
        first, session = queue.get_nowait()
        self.assertEqual(session, self.engine.session_id)
        np.testing.assert_array_equal(first, audio[:11200])
        self.engine.get_final_results()
        self.engine.get_final_results()
        last, session = queue.get_nowait()
        self.assertEqual(session, self.engine.session_id)
        np.testing.assert_array_equal(last, audio[11200:])
        self.assertTrue(queue.empty())

    def test_focus_change_during_pull_discards_both_packets(self):
        self.feed(tone(300))
        self.feed(silence(400), change_focus=True)
        quiet = self.feed(tone(101, 0.001))
        self.engine.get_final_results()
        audio, session = self.engine._process_queue.get_nowait()
        self.assertEqual(session, self.engine.session_id)
        np.testing.assert_array_equal(audio, quiet)
        self.assertTrue(self.engine._process_queue.empty())
