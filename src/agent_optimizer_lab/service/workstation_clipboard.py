"""Copy a bearer to the local clipboard without using arguments or stdout."""

import ctypes
import os
import shutil
import subprocess
import sys
import time
from ctypes import wintypes

from agent_optimizer_lab.service.workstation import WorkstationError


def _windows_libraries() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    if sys.platform == "win32":
        return (
            ctypes.WinDLL("user32", use_last_error=True),
            ctypes.WinDLL("kernel32", use_last_error=True),
        )
    raise WorkstationError("The Windows clipboard requires Windows.")


def _windows_copy(token: str) -> None:
    user, kernel = _windows_libraries()
    user.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    user.CreateWindowExW.restype = wintypes.HWND
    user.DestroyWindow.argtypes = [wintypes.HWND]
    user.OpenClipboard.argtypes = [wintypes.HWND]
    user.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
    user.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user.SetClipboardData.restype = wintypes.HANDLE
    kernel.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel.GlobalLock.restype = wintypes.LPVOID
    kernel.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel.GlobalFree.argtypes = [wintypes.HGLOBAL]
    kernel.GlobalFree.restype = wintypes.HGLOBAL

    def publish(format_id: int, data: bytes) -> None:
        handle = kernel.GlobalAlloc(0x0002, len(data))
        if not handle:
            raise OSError("clipboard allocation failed")
        transferred = False
        try:
            address = kernel.GlobalLock(handle)
            if not address:
                raise OSError("clipboard lock failed")
            ctypes.memmove(address, data, len(data))
            kernel.GlobalUnlock(handle)
            if not user.SetClipboardData(format_id, handle):
                raise OSError("clipboard write failed")
            transferred = True
        finally:
            if not transferred:
                kernel.GlobalFree(handle)

    window = user.CreateWindowExW(
        0, "STATIC", "", 0, 0, 0, 0, 0, None, None, None, None
    )
    if not window:
        raise OSError("clipboard window unavailable")
    try:
        for _ in range(20):
            if user.OpenClipboard(window):
                break
            time.sleep(0.05)
        else:
            raise OSError("clipboard is in use")
        try:
            exclusion = user.RegisterClipboardFormatW(
                "ExcludeClipboardContentFromMonitorProcessing"
            )
            if not exclusion or not user.EmptyClipboard():
                raise OSError("clipboard privacy format unavailable")
            publish(exclusion, b"\x00")
            publish(13, (token + "\0").encode("utf-16-le"))
        finally:
            user.CloseClipboard()
    finally:
        user.DestroyWindow(window)


def copy_key(token: str) -> None:
    try:
        if os.name == "nt":
            _windows_copy(token)
            return
        if os.getenv("WAYLAND_DISPLAY") and (program := shutil.which("wl-copy")):
            command = [program, "--type", "text/plain"]
        elif os.getenv("DISPLAY") and (program := shutil.which("xclip")):
            command = [program, "-selection", "clipboard", "-in"]
        else:
            raise WorkstationError("A local desktop clipboard is unavailable.")
        subprocess.run(
            command,
            input=token.encode("ascii"),
            check=True,
            timeout=5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise WorkstationError(
            "Could not copy the key to the local clipboard."
        ) from exc
