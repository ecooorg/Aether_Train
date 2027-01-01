"""Read-only repository snapshot analysis; never executes or edits repository code."""
from collections import Counter
from hashlib import sha256
from pathlib import PurePosixPath
import re


class ReadOnlyWorkspace:
    def __init__(self, files):
        self.files = {}
        for path, content in files.items():
            normalized = str(PurePosixPath(path))
            if normalized.startswith("/") or ".." in PurePosixPath(normalized).parts:
                raise ValueError("workspace paths must be relative and traversal-free")
            if not isinstance(content, str):
                raise TypeError("workspace file contents must be text")
            self.files[normalized] = content

    def analyze(self):
        python_files = {p: text for p, text in self.files.items() if p.endswith(".py")}
        imports = Counter()
        todos = []
        duplicate_groups = {}
        total_lines = 0
        for path, content in self.files.items():
            total_lines += len(content.splitlines())
            digest = sha256(content.encode("utf-8")).hexdigest()
            duplicate_groups.setdefault(digest, []).append(path)
            for line_no, line in enumerate(content.splitlines(), 1):
                if "TODO" in line or "FIXME" in line:
                    todos.append({"path": path, "line": line_no, "text": line.strip()[:200]})
        for content in python_files.values():
            for module in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][\w.]*)", content, re.M):
                imports[module.split(".")[0]] += 1
        duplicates = [sorted(paths) for paths in duplicate_groups.values() if len(paths) > 1]
        return {"files": len(self.files), "python_files": len(python_files),
                "total_lines": total_lines, "top_imports": dict(imports.most_common(20)),
                "todos": todos, "duplicate_files": duplicates,
                "read_only": True, "code_executed": False}

    def read(self, path):
        normalized = str(PurePosixPath(path))
        if normalized not in self.files:
            raise KeyError(path)
        return self.files[normalized]
