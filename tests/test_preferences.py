# SPDX-License-Identifier: GPL-3.0-or-later
"""With a GTK display, set STT_TEST_RESOURCE to the built config .gresource."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.getenv('STT_TEST_RESOURCE') and os.getenv('GSETTINGS_BACKEND') == 'memory',
                     'requires a display and STT_TEST_RESOURCE')
class PreferencesTest(unittest.TestCase):
    def test_close_while_downloading(self):
        import gi
        gi.require_version('Gtk', '4.0')
        gi.require_version('Adw', '1')
        gi.require_version('Gst', '1.0')
        gi.require_version('IBus', '1.0')
        from gi.repository import Adw, Gio, GLib, Gtk

        Adw.init()
        Gio.resources_register(Gio.Resource.load(os.environ['STT_TEST_RESOURCE']))
        import sttconfigdialog as config
        import sttonnxasrmodelmanagers as managers
        from sttbackenddeps import STTBackendDependency

        settings = Gio.Settings.new('org.freedesktop.ibus.engine.stt')
        settings.set_string('locale', 'en_US')
        settings.set_string('backend', 'whisper')
        settings.reset('onnxasr-models')
        # Avoid fetching the Vosk catalog to populate the language menu.
        with patch.object(config.STTConfigDialog, '_populate_locale_list'), \
             patch.object(STTBackendDependency, 'available', return_value=True):
            window = config.STTConfigDialog()
            self.addCleanup(window.destroy)
            window.present()
            window.onnxasr_check.set_active(True)

        def chooser():
            return next(w for w in Gtk.Window.list_toplevels()
                        if isinstance(w, config.STTModelChooserDialog) and w.get_visible())

        dialog = chooser()
        rows = {r.get_desc().name: r for r in dialog._model_dict.values()}
        row = rows[managers.PARAKEET_INT8]
        full = rows[managers.PARAKEET_FP32]
        self.assertIn('INT8', row.get_title())
        self.assertIn('670 MB', row.get_subtitle())
        self.assertIn('FP32', full.get_title())
        self.assertIn('2.55 GB', full.get_subtitle())
        self.assertFalse(row.check_button.get_active())
        self.assertFalse(full.check_button.get_active())
        full.check_button.set_active(True)
        self.assertIn('FP32', window.model_info_row.get_title())
        desc = row.get_desc()
        row.check_button.set_active(True)
        self.assertFalse(full.check_button.get_active())
        self.assertIn('INT8', window.model_info_row.get_title())
        self.assertIsNotNone(window._no_model_toast)

        def fetch(repo_id, *, allow_patterns, local_dir):
            for name in allow_patterns:
                (local_dir / name).write_bytes(b'test')

        with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=fetch)):
            row.model_button.emit('clicked')
            dialog.get_widget_for_response(Gtk.ResponseType.CLOSE).emit('clicked')
            self.assertFalse(dialog.get_visible())
            expired = []
            timer = GLib.timeout_add_seconds(5, lambda: expired.append(True))
            while not window._model.available() and not expired:
                GLib.MainContext.default().iteration(True)
            self.assertFalse(expired)
            GLib.source_remove(timer)

        self.assertIsNone(window._no_model_toast)
        self.assertIn('INT8', window.model_info_row.get_title())
        window.change_model_button.emit('clicked')
        dialog = chooser()
        row = dialog._model_dict[id(desc)]
        self.assertTrue(row.check_button.get_active())
        self.assertEqual(row.model_button.get_icon_name(), 'edit-delete-symbolic')
        dialog.close()
        self.assertFalse(dialog.get_visible())
