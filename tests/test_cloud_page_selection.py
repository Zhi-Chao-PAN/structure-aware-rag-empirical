"""Check the cloud parser's file boundary using a local SDK stand-in."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from pypdf import PdfReader, PdfWriter

from src.parsing import generate_datasets as pipeline


class CloudPageSelection(TestCase):
    def test_only_configured_pages_reach_sdk_and_temporary_file_is_removed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "synthetic.pdf"
            writer = PdfWriter()
            for page_number in range(1, 37):
                # Each page identifies itself by its width.
                writer.add_blank_page(width=page_number, height=100)
            writer.write(str(source))

            output = root / "data/parsed/llamaparse/parsed.md"
            received = []
            load_dotenv = Mock()
            get_key = Mock(return_value="synthetic-test-value")

            def load_data(path):
                subset = Path(path)
                received.append(subset)
                self.assertNotEqual(subset, source)
                with subset.open("rb") as stream:
                    pages = PdfReader(stream).pages
                    self.assertEqual([p.mediabox.width for p in pages], [34, 35, 36])
                if len(received) == 1:
                    raise RuntimeError("simulated parsing failure")
                return [SimpleNamespace(text="Synthetic Markdown")]

            # Model the supported 0.3.0 constructor arguments explicitly.
            def create_parser(*, api_key, result_type, verbose):
                self.assertEqual(api_key, "synthetic-test-value")
                self.assertEqual(result_type, "markdown")
                return SimpleNamespace(load_data=load_data)

            modules = {
                "dotenv": SimpleNamespace(load_dotenv=load_dotenv),
                "llama_parse": SimpleNamespace(LlamaParse=create_parser),
                "nest_asyncio": SimpleNamespace(apply=lambda: None),
            }
            with (
                patch.dict(sys.modules, modules),
                patch.object(pipeline, "os", SimpleNamespace(getenv=get_key)),
                patch.object(pipeline, "PROJECT_ROOT", root),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated parsing failure"):
                    pipeline.run_llamaparse(source)
                self.assertFalse(received[0].exists())
                self.assertFalse(output.exists())

                pipeline.run_llamaparse(source)
                self.assertEqual(len(received), 2)
                self.assertFalse(received[1].exists())
                self.assertIn("Synthetic Markdown", output.read_text(encoding="utf-8"))
                load_dotenv.assert_called_with(root / ".env")
                get_key.assert_called_with("LLAMA_CLOUD_API_KEY")
