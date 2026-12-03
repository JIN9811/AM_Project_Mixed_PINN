"""Regression tests for Windows readers temporarily denying atomic replacement."""
from pathlib import Path
import ctypes
import json
import os
import tempfile
import threading
import time
import unittest
import torch
import experiment as ex
from train import atomic_checkpoint


@unittest.skipUnless(os.name=='nt','Windows sharing semantics')
class WindowsCheckpointTests(unittest.TestCase):
    def hold_reader(self,path):
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
                                    ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        kernel.CreateFileW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        kernel.CloseHandle.restype=wintypes.BOOL
        # A legitimate reader permitting read/write but not FILE_SHARE_DELETE.
        handle=kernel.CreateFileW(str(path),0x80000000,0x1|0x2,None,3,0x80,None)
        if handle==ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        released=threading.Event()
        def release():
            time.sleep(.2)
            kernel.CloseHandle(handle)
            released.set()
        threading.Thread(target=release,daemon=True).start()
        return released

    def test_json_survives_concurrent_status_reader(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'status.json'
            ex.save_json(p,{'step':8000})
            released=self.hold_reader(p)
            error=None
            try:
                ex.save_json(p,{'step':9000})
            except OSError as exc:
                error=exc
            finally:
                self.assertTrue(released.wait(2))
            self.assertIsNone(error,'Transient reader lock must not abort training')
            self.assertEqual(json.loads(p.read_text(encoding='utf-8'))['step'],9000)

    def test_weights_survive_concurrent_checkpoint_reader(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'latest.pt'
            atomic_checkpoint(p,{'step':8000,'weight':torch.ones(2)})
            released=self.hold_reader(p)
            error=None
            try:
                atomic_checkpoint(p,{'step':9000,'weight':torch.ones(2)*2})
            except OSError as exc:
                error=exc
            finally:
                self.assertTrue(released.wait(2))
            self.assertIsNone(error,'Transient reader lock must not lose checkpoint')
            saved=torch.load(p,weights_only=True)
            self.assertEqual(saved['step'],9000)
            torch.testing.assert_close(saved['weight'],torch.ones(2)*2)


if __name__=='__main__':
    unittest.main(verbosity=2)
