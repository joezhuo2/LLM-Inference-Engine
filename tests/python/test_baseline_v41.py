import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import baseline_v41 as b  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_events(self):
        self.assertEqual(b.parse_event(b'data: {"content": "a", "tokens": [5]}\n')["tokens"], [5])
        self.assertIsNone(b.parse_event(b"\n"))
        self.assertIsNone(b.parse_event(b"data: [DONE]\n"))
        with self.assertRaises(RuntimeError):
            b.parse_event(b'data: {"error": {"message": "no"}}\n')

    def test_proc_files(self):
        status = "Name:\tx\nRssAnon:\t    2048 kB\nRssFile:\t    1024 kB\nRssShmem:\t 0 kB\n"
        self.assertEqual(b.memory_mib(status), {"RssAnon": 2.0, "RssFile": 1.0})
        self.assertEqual(b.read_bytes("rchar: 9\nread_bytes: 4096\nwrite_bytes: 1\n"), 4096)

    def test_two_prompts_are_longer_than_the_window(self):
        longer = [p for p in b.PROMPTS if len(p["text"].split()) > 128]
        self.assertGreaterEqual(len(longer), 2)


if __name__ == "__main__":
    unittest.main()
