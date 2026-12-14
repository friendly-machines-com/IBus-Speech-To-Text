# SPDX-License-Identifier: GPL-3.0-or-later
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gi.repository import GLib

import sttonnxasrmodelmanagers as managers
from sttonnxasrmodel import STTOnnxAsrModel


@unittest.skipUnless(os.getenv('GSETTINGS_BACKEND') == 'memory', 'use tests/run')
class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for attr, value in [('HF_CACHE_DIR', Path(tmp.name)),
                            ('_GLOBAL_LOCAL_MANAGER', None),
                            ('_GLOBAL_ONLINE_MANAGER', None)]:
            mock = patch.object(managers, attr, value)
            mock.start()
            self.addCleanup(mock.stop)

        # Don't let an incidental directory event fix up the chooser's state.
        managers.stt_onnxasr_local_model_manager()._monitor.cancel()
        online = managers.stt_onnxasr_online_model_manager()
        self.desc = online.get_model_description('nemo-parakeet-tdt-0.6b-v2')
        self.repo = managers._repo_cache_path(self.desc.repo_id)
        self.model = STTOnnxAsrModel('en_US')
        self.addCleanup(self.model.destroy)
        self.model.set_name(self.desc.name)
        self.changes = []
        self.model.connect('changed', lambda m: self.changes.append(m.available()))

    def until(self, condition):
        # The timeout bounds failures; synchronization uses the actual events.
        context = GLib.MainContext.default()
        expired = []
        timer = GLib.timeout_add_seconds(5, lambda: expired.append(True))
        while not condition() and not expired:
            context.iteration(True)
        self.assertFalse(expired, 'Timed out waiting for a model event')
        GLib.source_remove(timer)

    def snapshot(self):
        revision = self.repo / 'snapshots' / 'revision'
        revision.mkdir(parents=True, exist_ok=True)
        (revision / 'model.onnx').touch()

    def download(self, loader):
        with patch.dict(sys.modules, onnx_asr=SimpleNamespace(load_model=loader)):
            self.desc.start_downloading()
            self.until(lambda: self.desc.download_progress == managers.STTDownloadState.STOPPED)

    def test_completion_and_removal(self):
        # The engine has its own manager and receives only filesystem events.
        engine = managers.STTOnnxAsrLocalModelManager()
        added = []
        engine.connect('added', lambda manager, name, path: added.append(name))
        started = threading.Event()
        finish = threading.Event()

        def load(name):
            self.snapshot()
            started.set()
            if not finish.wait(5):
                raise TimeoutError('download not released')

        with patch.dict(sys.modules, onnx_asr=SimpleNamespace(load_model=load)):
            self.desc.start_downloading()
            try:
                self.assertTrue(started.wait(5))
                self.until(lambda: self.repo in engine._repo_monitors)
                self.assertFalse(self.model.available())
                self.assertFalse(added)
            finally:
                finish.set()
            self.until(lambda: self.model.available() and added)

        self.assertEqual(self.desc.paths, [str(self.repo)])
        self.assertEqual(self.model.get_path(), self.desc.name)
        self.assertEqual(added, [self.desc.name])
        self.desc.delete_paths()
        self.until(lambda: not engine.path_available(self.desc.name))
        self.assertEqual(self.changes, [True, False])
        self.assertFalse(self.desc.paths)

    def test_independent_parakeet_variants(self):
        online = managers.stt_onnxasr_online_model_manager()
        full = online.get_model_description('nemo-parakeet-tdt-0.6b-v3')
        small = online.get_model_description(managers.PARAKEET_INT8)
        self.assertEqual(full.repo_id, small.repo_id)
        full_dir = managers._repo_cache_path(full.repo_id)
        small_dir = managers._model_cache_path(small.name)
        revision = 'a' * 40
        snapshot = full_dir / 'snapshots' / revision
        self.model.set_name(full.name)
        observer = managers.STTOnnxAsrLocalModelManager()

        def download(desc, skip=None):
            def fetch(repo_id, allow_patterns, **kwargs):
                if 'local_dir' in kwargs:
                    dest = kwargs['local_dir']
                else:
                    dest = snapshot
                    dest.mkdir(parents=True, exist_ok=True)
                    (full_dir / 'refs').mkdir(exist_ok=True)
                    (full_dir / 'refs' / 'main').write_text(revision)
                for name in allow_patterns:
                    if name != skip:
                        (dest / name).write_bytes(b'test')

            with patch('huggingface_hub.snapshot_download', side_effect=fetch) as loader:
                desc.start_downloading()
                self.until(lambda: desc.download_progress == managers.STTDownloadState.STOPPED)
                self.assertEqual(loader.call_args.args, (desc.repo_id,))
                return loader.call_args.kwargs

        with self.assertLogs(managers.LOG_MSG, 'ERROR'):
            download(full, skip='encoder-model.onnx.data')
        self.assertTrue(full.download_failed)
        self.assertFalse(self.model.available())
        args = download(full)
        self.assertIn('encoder-model.onnx.data', args['allow_patterns'])
        self.assertEqual(args['cache_dir'], managers.HF_CACHE_DIR)
        self.until(lambda: observer.path_available(full.name))
        self.assertTrue(self.model.available())
        self.assertFalse(small.paths)

        with self.assertLogs(managers.LOG_MSG, 'ERROR'):
            download(small, skip='decoder_joint-model.int8.onnx')
        self.assertTrue(small.download_failed)
        self.assertFalse(small.paths)
        self.assertTrue(self.model.available())
        args = download(small)
        self.assertEqual(args['local_dir'], small_dir)
        self.assertEqual(set(args['allow_patterns']), {'encoder-model.int8.onnx',
                         'decoder_joint-model.int8.onnx', 'config.json', 'vocab.txt'})
        self.until(lambda: observer.path_available(small.name))
        self.assertEqual(self.model.get_name(), full.name)
        small.delete_paths()
        self.until(lambda: not observer.path_available(small.name))
        self.assertTrue(self.model.available())
        self.assertFalse(small_dir.exists())
        self.assertTrue(snapshot.is_dir())

        download(small)
        self.model.set_name(small.name)
        full.delete_paths()
        self.until(lambda: not observer.path_available(full.name))
        self.assertFalse(full_dir.exists())
        self.assertTrue(self.model.available())
        self.assertEqual(self.model.get_path(), small.name)
        reopened = STTOnnxAsrModel('en_US')
        self.addCleanup(reopened.destroy)
        self.assertEqual(reopened.get_path(), small.name)
        self.assertTrue(managers.STTOnnxAsrLocalModelManager().path_available(small.name))

    def test_legacy_selection_and_loader(self):
        full = managers.PARAKEET_FP32
        small = managers.PARAKEET_INT8
        self.model.set_name(full)
        with patch('onnx_asr.load_model') as load:
            managers.load_onnxasr_model(full, sess_options='test')
            load.assert_called_once_with(full, sess_options='test')
            managers.load_onnxasr_model(small, sess_options='test')
            load.assert_called_with(full, path=managers._model_cache_path(small),
                                    quantization='int8', sess_options='test')
            managers.load_onnxasr_model('owner/model')
            load.assert_called_with('owner/model')

    def test_failure_and_cancellation_allow_retry(self):
        def fail(name):
            self.snapshot()
            raise OSError('interrupted')

        with self.assertLogs(managers.LOG_MSG, 'ERROR'):
            self.download(fail)
        self.assertTrue(self.desc.download_failed)
        self.assertFalse(self.model.available())
        self.assertFalse(managers._is_repo_cached(self.desc.repo_id))
        self.download(lambda name: self.desc.stop_downloading())
        self.assertFalse(self.desc.download_failed)
        self.assertFalse(self.changes)
        self.download(lambda name: self.snapshot())
        self.assertEqual(self.changes, [True])
