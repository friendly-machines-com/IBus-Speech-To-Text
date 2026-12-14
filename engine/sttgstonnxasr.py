# vim:set et sts=4 sw=4:
#
# ibus-stt - Speech To Text engine for IBus
# Copyright (C) 2022 Philippe Rouquier <bonfire-app@wanadoo.fr>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import logging
import os
import threading
import queue
import numpy as np
import gc

from gi.repository import Gio, Gst, GLib
from sttutils import *
from sttgstbase import STTGstBase
from sttcurrentlocale import stt_current_locale
from sttonnxasrmodel import STTOnnxAsrModel
from sttonnxasrmodelmanagers import load_onnxasr_model
from sttvad import STTPauseBuffer, STTVad

LOG_MSG = logging.getLogger()


def _load_recognizer(model_name):
    import onnxruntime as ort

    settings = Gio.Settings.new('org.freedesktop.ibus.engine.stt')
    threads = settings.get_int('onnxasr-threads')
    if threads and hasattr(os, 'sched_getaffinity'):
        threads = min(threads, len(os.sched_getaffinity(0)))
    model = ort.SessionOptions()
    model.intra_op_num_threads = threads
    # Dictation is bursty. Sleep instead of occupying CPUs between operations.
    model.add_session_config_entry('session.intra_op.allow_spinning', '0')

    # onnx-asr creates a session for each resampling rate, even though
    # GStreamer already supplies 16 kHz. Don't allocate a pool per rate.
    resampler = ort.SessionOptions()
    resampler.intra_op_num_threads = 1
    return load_onnxasr_model(
        model_name, sess_options=model,
        resampler_config={'sess_options': resampler, 'providers': ['CPUExecutionProvider']})


class STTGstOnnxAsr(STTGstBase):
    __gtype_name__ = 'STTGstOnnxAsr'
    _pipeline_def = "pulsesrc blocksize=3200 buffer-time=9223372036854775807 ! " \
                    "audio/x-raw,format=S16LE,rate=16000,channels=1 ! " \
                    "webrtcdsp noise-suppression-level=3 echo-cancel=false ! " \
                    "queue ! " \
                    "appsink name=OnnxAsrSink emit-signals=true sync=false"

    _pipeline_def_alt = "pulsesrc blocksize=3200 buffer-time=9223372036854775807 ! " \
                        "audio/x-raw,format=S16LE,rate=16000,channels=1 ! " \
                        "queue ! " \
                        "appsink name=OnnxAsrSink emit-signals=true sync=false"

    def __init__(self, current_locale=None):
        plugin = Gst.Registry.get().find_plugin("webrtcdsp")
        if plugin is not None:
            super().__init__(pipeline_definition=STTGstOnnxAsr._pipeline_def)
            LOG_MSG.debug("using Webrtcdsp plugin")
        else:
            super().__init__(pipeline_definition=STTGstOnnxAsr._pipeline_def_alt)
            LOG_MSG.debug("not using Webrtcdsp plugin")

        if self.pipeline is None:
            LOG_MSG.error("pipeline was not created")
            return

        self._appsink = self.pipeline.get_by_name("OnnxAsrSink")
        if self._appsink is None:
            LOG_MSG.error("no appsink element!")
            return

        self._appsink.connect("new-sample", self._on_new_sample)

        if current_locale is None:
            self._current_locale = stt_current_locale()
        else:
            self._current_locale = current_locale

        self._locale_id = self._current_locale.connect("changed", self._locale_changed)

        self._model_id = 0
        self._model = None
        self._recognizer = None
        self._load_generation = 0

        self._audio_buffer = STTPauseBuffer()
        self._sample_rate = STTVad.SAMPLE_RATE
        self._process_queue = queue.Queue()
        self._process_thread = None
        self._stop_processing = False

        self._use_partial_results = False
        self._audio_lock = threading.Lock()
        self._set_model()

    def __del__(self):
        LOG_MSG.info("OnnxAsr __del__")
        self._stop_processing = True
        if self._process_thread is not None:
            self._process_thread.join(timeout=2.0)
            self._process_thread = None
        super().__del__()

    def destroy(self):
        self._stop_processing = True
        self._load_generation += 1

        while True:
            try:
                self._process_queue.get_nowait()
                self._process_queue.task_done()
            except queue.Empty:
                break

        if self._process_thread is not None:
            self._process_thread.join(timeout=2.0)
            self._process_thread = None

        self._current_locale.disconnect(self._locale_id)
        self._locale_id = 0

        if self._model_id != 0:
            self._model.disconnect(self._model_id)
            self._model_id = 0

        if self._model is not None:
            self._model.destroy()
            self._model = None

        self._appsink = None
        self._recognizer = None

        LOG_MSG.info("OnnxAsr.destroy() called")
        gc.collect()
        super().destroy()

    def _load_model_thread(self, model_name, restore_state, generation):
        recognizer = None
        try:
            LOG_MSG.info("Loading onnx-asr model: %s", model_name)
            recognizer = _load_recognizer(model_name)
            LOG_MSG.info("onnx-asr model loaded successfully")

        except Exception as e:
            LOG_MSG.error("Failed to load onnx-asr model: %s", e)

        GLib.idle_add(self._model_load_done_cb,
                      recognizer, restore_state, generation)

    def _model_load_done_cb(self, recognizer, restore_state, generation):
        if self.pipeline is None or generation != self._load_generation:
            LOG_MSG.debug("discarding stale model load")
            return False
        self._recognizer = recognizer

        if recognizer is not None:
            self.restore_state_after_load(restore_state)

        self.emit("model-changed")
        return False

    def _set_model_path(self):
        self._recognizer = None
        self.discard_pending()
        if self._model is None or self._model.available() is False:
            LOG_MSG.info("model not available (%s - %s)",
                        self._model.get_name() if self._model else "None",
                        self._model.get_path() if self._model else "None")
            self._load_generation += 1
            self.emit("model-changed")
            return

        model_name = self._model.get_path()
        LOG_MSG.debug("model ready %s", model_name)

        ret, state, pending = self.pipeline.get_state(0)
        if state >= Gst.State.READY:
            self.pipeline.set_state(Gst.State.READY)

        self._load_generation += 1
        threading.Thread(target=self._load_model_thread,
                         args=(model_name, state, self._load_generation),
                         daemon=True).start()

    def _model_changed(self, model):
        self._set_model_path()

    def _set_model(self):
        if self._model is not None and \
           self._model.get_locale() == self._current_locale.locale:
            return

        if self._model_id != 0:
            self._model.disconnect(self._model_id)
            self._model_id = 0

        if self._model is not None:
            self._model.destroy()

        self._model = STTOnnxAsrModel(locale_str=self._current_locale.locale)
        self._model_id = self._model.connect("changed", self._model_changed)
        self._set_model_path()

    def _locale_changed(self, locale):
        self._set_model()

    def _on_new_sample(self, appsink):
        """Callback when new audio sample arrives."""
        # Snapshot the session before pulling audio, since focus can change mid-pull
        session = self._session_id

        sample = appsink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK

        if self.audio_is_stale(sample):
            LOG_MSG.debug("dropping audio recorded before the focus changed")
            return Gst.FlowReturn.OK

        buf = sample.get_buffer()
        success, map_info = buf.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK

        try:
            # Own the samples before GStreamer unmaps or recycles the buffer.
            audio = np.frombuffer(map_info.data, dtype='<i2').astype(np.float32)
            audio /= 32768.0
        finally:
            buf.unmap(map_info)

        with self._audio_lock:
            if session != self._session_id or self._recognizer is None or self._stop_processing:
                return Gst.FlowReturn.OK
            for segment in self._audio_buffer.process(audio):
                self._queue_audio(segment)

        return Gst.FlowReturn.OK

    def _queue_audio(self, audio):
        # Called under _audio_lock so a focus change cannot retag old audio.
        self._process_queue.put((audio, self._session_id))
        if self._process_thread is None or not self._process_thread.is_alive():
            self._process_thread = threading.Thread(target=self._process_worker, daemon=True)
            self._process_thread.start()

    def _process_worker(self):
        """Background worker to process audio."""
        while not self._stop_processing:
            try:
                audio, session = self._process_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            recognizer = self._recognizer
            if recognizer is None:
                self._process_queue.task_done()
                continue

            if session != self._session_id:
                LOG_MSG.debug("dropping audio captured for session %i", session)
                self._process_queue.task_done()
                continue

            try:
                LOG_MSG.debug("Starting transcription of %d samples", len(audio))

                text = recognizer.recognize(audio, sample_rate=self._sample_rate)

                if isinstance(text, str):
                    text = text.strip()

                if text:
                    LOG_MSG.info("onnx-asr transcription result: '%s'", text)
                    GLib.idle_add(self._emit_text, text, session)
                else:
                    LOG_MSG.debug("No text transcribed from audio")

            except Exception as e:
                LOG_MSG.error("onnx-asr transcription error: %s", e, exc_info=True)

            self._process_queue.task_done()
            recognizer = None

    def _emit_text(self, text, session):
        if session != self._session_id:
            LOG_MSG.debug("dropping result of session %i (current is %i): '%s'",
                          session, self._session_id, text)
            return False

        self.emit("text", text)
        return False

    def discard_pending(self):
        with self._audio_lock:
            super().discard_pending()
            self._audio_buffer.reset()

    def get_final_results(self):
        # Stop commits the tail, even for speech the detector did not hear.
        with self._audio_lock:
            if self._recognizer is None or self._stop_processing:
                return
            audio = self._audio_buffer.flush()
            if audio is not None:
                self._queue_audio(audio)

    def get_results(self):
        pass

    def set_use_partial_results(self, active):
        self._use_partial_results = active

    def set_alternatives_num(self, num):
        pass

    def has_model(self):
        if self._model is None or self._model.available() is False:
            return False
        return super().has_model()

    def _stop_real(self):
        self.get_final_results()
        return super()._stop_real()
