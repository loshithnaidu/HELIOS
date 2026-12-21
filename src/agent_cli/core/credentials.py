"""Secure OS-backed credential persistence using Windows Credential Manager (ctypes, zero extra deps)."""

from __future__ import annotations

import os
import sys
from typing import Protocol

from agent_cli.core.providers import ProviderRegistry

TARGET_PREFIX = "HELIOS:"


class CredentialBackend(Protocol):
    def get(self, target_name: str) -> str | None: ...
    def set(self, target_name: str, secret: str) -> None: ...
    def delete(self, target_name: str) -> bool: ...


class WindowsCredentialManagerBackend:
    """Native Windows Credential Manager backend using advapi32.dll via stdlib ctypes."""

    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsCredentialManagerBackend is only supported on Windows.")
        import ctypes
        from ctypes import wintypes

        class _FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

        class _CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", _FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        self._ctypes = ctypes
        self._CREDENTIALW = _CREDENTIALW
        self._advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        self._advapi32.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        self._advapi32.CredWriteW.restype = wintypes.BOOL
        self._advapi32.CredReadW.argtypes = [
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.POINTER(_CREDENTIALW)),
        ]
        self._advapi32.CredReadW.restype = wintypes.BOOL
        self._advapi32.CredDeleteW.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
        self._advapi32.CredDeleteW.restype = wintypes.BOOL
        self._advapi32.CredFree.argtypes = [ctypes.c_void_p]
        self._advapi32.CredFree.restype = None

    def get(self, target_name: str) -> str | None:
        ctypes = self._ctypes
        cred_ptr = ctypes.POINTER(self._CREDENTIALW)()
        ok = self._advapi32.CredReadW(
            target_name, self.CRED_TYPE_GENERIC, 0, ctypes.byref(cred_ptr)
        )
        if not ok or not cred_ptr:
            return None
        try:
            cred = cred_ptr.contents
            size = int(cred.CredentialBlobSize)
            if size <= 0 or not cred.CredentialBlob:
                return None
            raw = ctypes.string_at(cred.CredentialBlob, size)
            return raw.decode("utf-16-le")
        finally:
            self._advapi32.CredFree(cred_ptr)

    def set(self, target_name: str, secret: str) -> None:
        ctypes = self._ctypes
        blob = secret.encode("utf-16-le")
        buf = (ctypes.c_byte * len(blob)).from_buffer_copy(blob)
        cred = self._CREDENTIALW()
        cred.Type = self.CRED_TYPE_GENERIC
        cred.TargetName = target_name
        cred.Comment = "HELIOS provider API key"
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte))
        cred.Persist = self.CRED_PERSIST_LOCAL_MACHINE
        cred.UserName = os.environ.get("USERNAME", "helios")
        ok = self._advapi32.CredWriteW(ctypes.byref(cred), 0)
        if not ok:
            err = ctypes.get_last_error()
            raise OSError(f"Windows Credential Manager write failed (error {err}).")

    def delete(self, target_name: str) -> bool:
        return bool(self._advapi32.CredDeleteW(target_name, self.CRED_TYPE_GENERIC, 0))


class CredentialStore:
    """High-level HELIOS credential store wrapping Windows Credential Manager."""

    def __init__(self, backend: CredentialBackend | None = None) -> None:
        if backend is not None:
            self._backend: CredentialBackend | None = backend
        elif sys.platform == "win32":
            try:
                self._backend = WindowsCredentialManagerBackend()
            except Exception:
                self._backend = None
        else:
            self._backend = None

    @property
    def is_available(self) -> bool:
        return self._backend is not None

    @staticmethod
    def target_for(env_var: str) -> str:
        return f"{TARGET_PREFIX}{env_var}"

    def save_key(self, env_var: str, secret: str) -> bool:
        if not self._backend or not env_var or not secret.strip():
            return False
        self._backend.set(self.target_for(env_var), secret.strip())
        return True

    def load_key(self, env_var: str) -> str | None:
        if not self._backend or not env_var:
            return None
        return self._backend.get(self.target_for(env_var))

    def delete_key(self, env_var: str) -> bool:
        if not self._backend or not env_var:
            return False
        return self._backend.delete(self.target_for(env_var))

    def restore_into_env(self, registry: ProviderRegistry | None = None) -> list[str]:
        """Restore saved provider keys into os.environ without overriding existing env vars."""
        if not self._backend:
            return []
        reg = registry or ProviderRegistry()
        restored: list[str] = []
        seen_envs: set[str] = set()
        for prov in reg.list_providers():
            env_var = prov.api_key_env
            if not env_var or env_var in seen_envs:
                continue
            seen_envs.add(env_var)
            if os.environ.get(env_var, "").strip():
                continue
            try:
                val = self.load_key(env_var)
            except Exception:
                continue
            if val:
                os.environ[env_var] = val
                restored.append(prov.id)
        return restored
