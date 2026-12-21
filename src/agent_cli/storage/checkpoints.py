"""Shadow file checkpoints for non-destructive /diff and /rewind."""

from __future__ import annotations

import difflib
import hashlib
import json
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent_cli.tools.files import resolve_workspace_path


@dataclass
class FileSnapshot:
    """Pre-edit state of a single file."""

    rel_path: str
    existed: bool
    blob_hash: str | None = None


@dataclass
class Checkpoint:
    """A named/labeled snapshot of one or more files before edits."""

    id: str
    label: str
    created_at: float
    files: list[FileSnapshot] = field(default_factory=list)
    task_id: str = ""
    requirements: list[str] = field(default_factory=list)
    verification_results: list[str] = field(default_factory=list)
    post_edit_hashes: dict[str, str] = field(default_factory=dict)


class CheckpointConflictError(RuntimeError):
    """Raised when rewinding would overwrite user edits made after the checkpoint."""

    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = conflicts
        super().__init__(
            f"Conflicting post-checkpoint edits detected in: {', '.join(conflicts)}. "
            "Confirm force=True to overwrite."
        )


class CheckpointManager:
    """Content-addressed shadow checkpoint store under ``.agent/checkpoints``."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.base_dir = self.workspace_root / ".agent" / "checkpoints"
        self.blobs_dir = self.base_dir / "blobs"
        self.manifest_path = self.base_dir / "manifest.json"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> list[Checkpoint]:
        if not self.manifest_path.exists():
            return []
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return [
            Checkpoint(
                id=item["id"],
                label=item["label"],
                created_at=float(item["created_at"]),
                files=[FileSnapshot(**f) for f in item.get("files", [])],
                task_id=str(item.get("task_id", "")),
                requirements=[str(r) for r in item.get("requirements", [])],
                verification_results=[str(v) for v in item.get("verification_results", [])],
                post_edit_hashes=dict(item.get("post_edit_hashes", {})),
            )
            for item in raw
        ]

    def _save_manifest(self, checkpoints: list[Checkpoint]) -> None:
        data = [asdict(cp) for cp in checkpoints]
        self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _store_blob(self, content: bytes) -> str:
        digest = hashlib.sha256(content).hexdigest()
        blob_path = self.blobs_dir / digest
        if not blob_path.exists():
            blob_path.write_bytes(content)
        return digest

    def _read_blob(self, digest: str) -> bytes:
        return (self.blobs_dir / digest).read_bytes()

    def create_checkpoint(
        self,
        label: str,
        paths: list[str | Path],
        *,
        task_id: str = "",
        requirements: list[str] | None = None,
    ) -> Checkpoint:
        """Snapshot ``paths`` prior to modification."""
        snapshots: list[FileSnapshot] = []
        seen: set[str] = set()
        for raw_path in paths:
            resolved = resolve_workspace_path(raw_path, self.workspace_root)
            rel = resolved.relative_to(self.workspace_root).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            if resolved.is_file():
                digest = self._store_blob(resolved.read_bytes())
                snapshots.append(FileSnapshot(rel_path=rel, existed=True, blob_hash=digest))
            else:
                snapshots.append(FileSnapshot(rel_path=rel, existed=False, blob_hash=None))

        cp = Checkpoint(
            id=f"cp_{uuid.uuid4().hex[:8]}",
            label=label,
            created_at=time.time(),
            files=snapshots,
            task_id=task_id,
            requirements=list(requirements or []),
        )
        checkpoints = self._load_manifest()
        checkpoints.append(cp)
        self._save_manifest(checkpoints)
        return cp

    def finalize_checkpoint(
        self,
        checkpoint_id: str,
        *,
        verification_results: list[str] | None = None,
    ) -> None:
        """Record post-edit file hashes and verification outcomes to detect later user edits."""
        checkpoints = self._load_manifest()
        for cp in checkpoints:
            if cp.id == checkpoint_id:
                for snap in cp.files:
                    target = self.workspace_root / snap.rel_path
                    if target.is_file():
                        cp.post_edit_hashes[snap.rel_path] = hashlib.sha256(
                            target.read_bytes()
                        ).hexdigest()
                    else:
                        cp.post_edit_hashes[snap.rel_path] = "__missing__"
                if verification_results is not None:
                    cp.verification_results = list(verification_results)
                self._save_manifest(checkpoints)
                return

    def detect_conflicts(
        self,
        checkpoint_id: str | None = None,
        *,
        only_paths: list[str] | None = None,
    ) -> list[str]:
        """Return paths modified on disk after ``finalize_checkpoint`` was recorded."""
        cp = self._get_checkpoint(checkpoint_id)
        if not cp.post_edit_hashes:
            return []
        filter_set = {p.replace("\\", "/").lstrip("./") for p in only_paths} if only_paths else None
        conflicts: list[str] = []
        for snap in cp.files:
            if filter_set is not None and snap.rel_path not in filter_set:
                continue
            expected = cp.post_edit_hashes.get(snap.rel_path)
            if expected is None:
                continue
            target = self.workspace_root / snap.rel_path
            actual = (
                hashlib.sha256(target.read_bytes()).hexdigest()
                if target.is_file()
                else "__missing__"
            )
            if actual != expected:
                conflicts.append(snap.rel_path)
        return conflicts

    def list_checkpoints(self) -> list[Checkpoint]:
        return self._load_manifest()

    def _get_checkpoint(self, checkpoint_id: str | None) -> Checkpoint:
        checkpoints = self._load_manifest()
        if not checkpoints:
            raise ValueError("No checkpoints available.")
        if checkpoint_id is None:
            return checkpoints[-1]
        for cp in checkpoints:
            if cp.id == checkpoint_id:
                return cp
        raise KeyError(f"Checkpoint not found: {checkpoint_id}")

    def diff_checkpoint(self, checkpoint_id: str | None = None) -> str:
        """Return a unified diff between the checkpointed state and current files."""
        cp = self._get_checkpoint(checkpoint_id)
        diffs: list[str] = []
        for snap in cp.files:
            target = self.workspace_root / snap.rel_path
            before_text = (
                self._read_blob(snap.blob_hash).decode("utf-8", errors="replace")
                if snap.existed and snap.blob_hash
                else ""
            )
            after_text = (
                target.read_text(encoding="utf-8", errors="replace")
                if target.is_file()
                else ""
            )
            if before_text == after_text:
                continue
            diff_lines = list(
                difflib.unified_diff(
                    before_text.splitlines(),
                    after_text.splitlines(),
                    fromfile=f"checkpoint/{snap.rel_path}",
                    tofile=f"working/{snap.rel_path}",
                    lineterm="",
                )
            )
            diffs.append("\n".join(diff_lines))
        return "\n\n".join(diffs) if diffs else "(no changes since checkpoint)"

    def rewind_checkpoint(
        self,
        checkpoint_id: str | None = None,
        *,
        only_paths: list[str] | None = None,
        force: bool = False,
    ) -> list[str]:
        """Restore workspace files (all or ``only_paths``) to the state captured in ``checkpoint_id``."""
        checkpoints = self._load_manifest()
        cp = self._get_checkpoint(checkpoint_id)

        if not force:
            conflicts = self.detect_conflicts(cp.id, only_paths=only_paths)
            if conflicts:
                raise CheckpointConflictError(conflicts)

        filter_set = {p.replace("\\", "/").lstrip("./") for p in only_paths} if only_paths else None
        restored: list[str] = []
        for snap in cp.files:
            if filter_set is not None and snap.rel_path not in filter_set:
                continue
            target = self.workspace_root / snap.rel_path
            if snap.existed and snap.blob_hash:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self._read_blob(snap.blob_hash))
                restored.append(snap.rel_path)
            else:
                if target.exists():
                    target.unlink()
                    restored.append(snap.rel_path)

        # Only trim checkpoint manifest when rewinding the entire checkpoint
        if filter_set is None:
            idx = next(i for i, item in enumerate(checkpoints) if item.id == cp.id)
            self._save_manifest(checkpoints[:idx])
        return restored


class WorktreeManager:
    """Manages speculative git worktrees under ``.agent/worktrees`` for risky refactors."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.worktrees_dir = self.workspace_root / ".agent" / "worktrees"
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)

    def _git(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.workspace_root),
            capture_output=True,
            text=True,
            check=True,
        )

    def create(self, name: str) -> Path:
        """Create a temporary git worktree and branch ``helios/<name>``."""
        wt_path = self.worktrees_dir / name
        branch = f"helios/{name}"
        self._git("worktree", "add", "-b", branch, str(wt_path))
        return wt_path

    def list_worktrees(self) -> list[dict[str, str]]:
        proc = self._git("worktree", "list", "--porcelain")
        entries: list[dict[str, str]] = []
        current: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if not line.strip():
                if current:
                    entries.append(current)
                    current = {}
                continue
            key, _, val = line.partition(" ")
            current[key] = val.strip()
        if current:
            entries.append(current)
        return entries

    def remove(self, name: str, *, force: bool = False) -> None:
        wt_path = self.worktrees_dir / name
        args = ["worktree", "remove"]
        if force:
            args.append("--force")
        args.append(str(wt_path))
        self._git(*args)
        subprocess.run(
            ["git", "branch", "-D", f"helios/{name}"],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
        )
