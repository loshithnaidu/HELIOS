# Security Policy

## Local-First Privacy Guarantees

- **No hidden telemetry:** HELIOS does not send usage analytics or source code to any HELIOS-owned server.
- **No plaintext key storage in repo:** API keys are never written into `.agent/`, `~/.helios/providers.json`, logs, or Git history.
- **OS-encrypted persistence:** When you enable **Remember this key** on Windows, credentials are stored in **Windows Credential Manager** (`advapi32.dll` via stdlib `ctypes`, zero third-party keyring dependencies) under `HELIOS:<ENV_VAR>`.
- **Environment precedence:** Shell environment variables take precedence over saved credentials without mutating system-wide settings.
- **Secret redaction:** Diagnostics (`HELIOS_DEBUG_INPUT=1`) log only event metadata, draft lengths, and boolean change flags—never prompt text or API keys.
- **Paid-inference protection:** Free-first routing is the default. Potentially billable requests require explicit user consent; unknown pricing is never treated as free.

## Reporting a Vulnerability

If you discover a security issue (e.g., credential leakage, command-approval bypass, or unsafe path handling):

1. **Do not** open a public issue containing exploit details or real credentials.
2. Share a minimal reproduction privately with the maintainers, including:
   - OS and Python version
   - Affected command, tool, or module
   - Expected vs. actual behavior
3. Rotate any API key you suspect may have been exposed immediately.

## Supported Versions

| Version | Supported |
|---------|-----------|
| `0.1.x` | Yes       |
