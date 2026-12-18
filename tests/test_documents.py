"""Offline checks for document preparation and the source panel."""

import ast
import html
import os
import re
import tempfile
import types
import unittest
from pathlib import Path


def load_functions(names, namespace):
    source = Path(__file__).parents[1] / "delta-chatbot" / "app.py"
    definitions = [
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


class FakeLoader:
    def __init__(self, path, **kwargs):
        self.path = path

    def load(self):
        with open(self.path, encoding="utf-8") as file:
            text = file.read()
        return [types.SimpleNamespace(page_content=text)] if text else []


class FakeSplitter:
    def __init__(self, **kwargs):
        pass

    def split_documents(self, documents):
        return list(documents)


class Upload:
    def __init__(self, name, text):
        self.name = name
        self._data = text.encode("utf-8")

    def getvalue(self):
        return self._data


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.ns = load_functions(
            {"prepare_documents", "format_source_documents"},
            {
                "html": html,
                "os": os,
                "tempfile": tempfile,
                "PyPDFLoader": FakeLoader,
                "TextLoader": FakeLoader,
                "CharacterTextSplitter": FakeSplitter,
            },
        )

    def test_text_uploads_are_loaded(self):
        chunks = self.ns["prepare_documents"]([Upload("notes.txt", "hello")])
        self.assertEqual([c.page_content for c in chunks], ["hello"])

    def test_uploads_without_text_raise_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "No text could be extracted"):
            self.ns["prepare_documents"]([Upload("empty.txt", "")])

    def test_unsupported_formats_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported document"):
            self.ns["prepare_documents"]([Upload("notes.docx", "x")])

    def test_source_passages_are_shown_literally(self):
        sources = [
            types.SimpleNamespace(page_content="<b>bold</b> & more"),
            types.SimpleNamespace(page_content="plain"),
        ]
        rendered = self.ns["format_source_documents"](sources)
        self.assertEqual(
            rendered,
            "1 - &lt;b&gt;bold&lt;/b&gt; &amp; more<hr>2 - plain<hr>",
        )

    def test_mixed_pdf_and_text_uploads_are_loaded_and_temp_cleaned(self):
        seen_paths = []

        class TrackingLoader(FakeLoader):
            def load(self):
                seen_paths.append(self.path)
                return super().load()

        ns = load_functions(
            {"prepare_documents"},
            {
                "html": html,
                "os": os,
                "tempfile": tempfile,
                "PyPDFLoader": TrackingLoader,
                "TextLoader": TrackingLoader,
                "CharacterTextSplitter": FakeSplitter,
            },
        )
        chunks = ns["prepare_documents"](
            [Upload("a.txt", "first doc"), Upload("b.pdf", "second doc")]
        )
        self.assertEqual(
            [c.page_content for c in chunks], ["first doc", "second doc"]
        )
        self.assertEqual(len(seen_paths), 2)
        for path in seen_paths:
            self.assertFalse(os.path.exists(path))


class DependencyInventoryTests(unittest.TestCase):
    def _locked_versions(self):
        lock_text = (Path(__file__).parents[1] / "poetry.lock").read_text(
            encoding="utf-8"
        )
        return {
            match.group(1).lower(): match.group(2)
            for match in re.finditer(
                r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"',
                lock_text,
            )
        }

    @staticmethod
    def _version_tuple(version_str):
        return tuple(int(part) for part in re.findall(r"\d+", version_str)[:3])

    def test_unused_unstructured_is_removed_from_manifest_and_lock(self):
        pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("unstructured", pyproject.lower())
        locked = self._locked_versions()
        self.assertNotIn("unstructured", locked)
        self.assertNotIn("nltk", locked)

    def test_document_runtime_lock_clears_patched_critical_floors(self):
        locked = self._locked_versions()
        minimums = {
            "langchain": (0, 0, 325),
            "pypdf": (6, 0, 0),
            "h11": (0, 16, 0),
            "certifi": (2026, 10, 18),
            "pyarrow": (14, 0, 1),
            "gitpython": (3, 1, 59),
        }
        for pkg, floor in minimums.items():
            if pkg in locked:
                self.assertGreaterEqual(
                    self._version_tuple(locked[pkg]),
                    floor,
                    f"{pkg} {locked[pkg]} is below patched floor {floor}",
                )


if __name__ == "__main__":
    unittest.main()
