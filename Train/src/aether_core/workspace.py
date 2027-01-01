"""Read-only repository snapshot analysis; never executes or edits repository code."""
from collections import Counter
from hashlib import sha256
from pathlib import PurePosixPath
import ast
import difflib
import re


class ReadOnlyWorkspace:
    @staticmethod
    def _normalize(path):
        raw = str(path).replace("\\", "/")
        if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
            raise ValueError("workspace paths must be relative")
        normalized = PurePosixPath(raw)
        if ".." in normalized.parts:
            raise ValueError("workspace paths must be traversal-free")
        return str(normalized)

    def __init__(self, files):
        self.files = {}
        for path, content in files.items():
            normalized = self._normalize(path)
            if not isinstance(content, str):
                raise TypeError("workspace file contents must be text")
            self.files[normalized] = content

    @staticmethod
    def _security_findings(tree, path):
        findings = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = None
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    owner = node.func.value
                    prefix = owner.id if isinstance(owner, ast.Name) else ""
                    name = f"{prefix}.{node.func.attr}" if prefix else node.func.attr
                if name in {"eval", "exec", "__import__", "os.system", "subprocess.Popen"}:
                    findings.append({"path": path, "line": node.lineno,
                                     "kind": "dynamic_or_process_execution", "call": name})
                if name in {"subprocess.run", "subprocess.call"} and any(
                        keyword.arg == "shell" and isinstance(keyword.value, ast.Constant)
                        and keyword.value.value is True for keyword in node.keywords):
                    findings.append({"path": path, "line": node.lineno,
                                     "kind": "shell_execution", "call": name})
        return findings

    def analyze(self):
        python_files = {p: text for p, text in self.files.items() if p.endswith(".py")}
        imports = Counter()
        todos, syntax_errors, security_findings = [], [], []
        duplicate_groups = {}
        total_lines = 0
        for path, content in self.files.items():
            total_lines += len(content.splitlines())
            digest = sha256(content.encode("utf-8")).hexdigest()
            duplicate_groups.setdefault(digest, []).append(path)
            for line_no, line in enumerate(content.splitlines(), 1):
                if "TODO" in line or "FIXME" in line:
                    todos.append({"path": path, "line": line_no, "text": line.strip()[:200]})
        for path, content in python_files.items():
            try:
                tree = ast.parse(content, filename=path)
            except SyntaxError as error:
                syntax_errors.append({"path": path, "line": error.lineno,
                                      "column": error.offset, "message": error.msg})
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports[alias.name.split(".")[0]] += 1
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports[node.module.split(".")[0]] += 1
            security_findings.extend(self._security_findings(tree, path))
        duplicates = [sorted(paths) for paths in duplicate_groups.values() if len(paths) > 1]
        return {"files": len(self.files), "python_files": len(python_files),
                "total_lines": total_lines, "top_imports": dict(imports.most_common(20)),
                "todos": todos, "duplicate_files": duplicates,
                "syntax_errors": syntax_errors, "security_findings": security_findings,
                "read_only": True, "code_executed": False}

    def read(self, path):
        normalized = self._normalize(path)
        if normalized not in self.files:
            raise KeyError(path)
        return self.files[normalized]

    def compare(self, candidate_files, allowed_paths=None):
        """Return a unified diff for a proposal; do not apply or execute it."""
        allowed = {self._normalize(path) for path in allowed_paths} if allowed_paths is not None else None
        normalized_candidates = {}
        for path, content in candidate_files.items():
            normalized = self._normalize(path)
            if allowed is not None and normalized not in allowed:
                raise ValueError(f"candidate path is outside the allowed set: {normalized}")
            if not isinstance(content, str):
                raise TypeError("candidate file contents must be text")
            normalized_candidates[normalized] = content
        diffs, changed = [], []
        for path in sorted(normalized_candidates):
            before = self.files.get(path, "")
            after = normalized_candidates[path]
            if before == after:
                continue
            changed.append(path)
            diffs.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                fromfile=f"a/{path}", tofile=f"b/{path}"))
        return {"changed_files": changed, "diff": "".join(diffs),
                "applied": False, "code_executed": False}
