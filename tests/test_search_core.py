"""Offline core unit tests for aii-local-search (no live network calls)."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from search_engines import _canon_url, _unwrap_bing  # noqa: E402
from server import _looks_like_boilerplate, _reaches_private_network  # noqa: E402


class TestSearchHelpers(unittest.TestCase):
    def test_canon_url_normalizes_scheme_www_query_and_slash(self):
        a = _canon_url("https://www.isro.gov.in/mission?utm_source=x#top")
        b = _canon_url("http://isro.gov.in/mission/")
        self.assertEqual(a, "isro.gov.in/mission")
        self.assertEqual(a, b)

    def test_unwrap_bing_decodes_base64_target(self):
        import base64

        target = "https://example.org/research/paper"
        encoded = base64.urlsafe_b64encode(target.encode("utf-8")).decode("ascii").rstrip("=")
        bing_url = f"https://www.bing.com/ck/a?!&&p=123&u=a1{encoded}&ntb=1"
        self.assertEqual(_unwrap_bing(bing_url), target)

    def test_unwrap_bing_passthrough_non_bing(self):
        url = "https://arxiv.org/abs/2501.00001"
        self.assertEqual(_unwrap_bing(url), url)


class TestSSRFAndBoilerplate(unittest.TestCase):
    def test_blocks_loopback_and_private_ips(self):
        self.assertTrue(_reaches_private_network("http://127.0.0.1:8080/admin"))
        self.assertTrue(_reaches_private_network("http://169.254.169.254/latest/meta-data"))
        self.assertTrue(_reaches_private_network("http://10.0.0.5/internal"))
        self.assertTrue(_reaches_private_network("file:///etc/passwd"))
        self.assertTrue(_reaches_private_network("not-a-valid-url"))

    def test_boilerplate_detection(self):
        self.assertFalse(
            _looks_like_boilerplate(
                "Researchers published deterministic sufficiency verification benchmarks today."
            )
        )


if __name__ == "__main__":
    unittest.main()
