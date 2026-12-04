"""Preserve evidence values and keep credentials out of local turn logs."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from neo4j.spatial import WGS84Point
from neo4j.time import DateTime

from ui.turn_logging import append_event


class LoggingTests(unittest.TestCase):
    def test_concurrent_appends_redact_credentials_and_preserve_values(self):
        sensitive = "fake-credential-used-in-test"
        uri = "neo4j+s://sample.invalid"
        settings = {"NEO4J_PASSWORD": sensitive, "NEO4J_URI": uri}
        with tempfile.TemporaryDirectory() as temporary, patch.dict("os.environ", settings):
            path = Path(temporary) / "nested" / "turns.jsonl"

            def append(index):
                append_event({"turn_id": index,
                              "question": f"Contains {sensitive} and {uri}. Authorization: Bearer pasted-token",
                              "headers": {"Authorization": "Bearer example-value", "api_key": "other-secret"},
                              "rows": [{"count": np.int64(15), "date": DateTime(2023, 1, 1, 1, 2, 3, 765432109),
                                        "point": WGS84Point((1, 2))}]}, path)

            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(append, range(8)))
            payload = path.read_text(encoding="utf-8")
        self.assertNotIn(sensitive, payload)
        self.assertNotIn(uri, payload)
        self.assertNotIn("example-value", payload)
        self.assertNotIn("other-secret", payload)
        self.assertNotIn("pasted-token", payload)
        records = [json.loads(line) for line in payload.splitlines()]
        self.assertEqual(sorted(record["turn_id"] for record in records), list(range(8)))
        row = records[0]["rows"][0]
        self.assertEqual(row["count"], 15)
        self.assertIn("765432109", row["date"])
        self.assertEqual(row["point"], {"srid": 4326, "coordinates": [1, 2]})

    def test_write_failure_is_reported_without_raising(self):
        with tempfile.TemporaryDirectory() as temporary, self.assertLogs("ui.turn_logging", level="ERROR") as logs:
            append_event({"event": "chat"}, Path(temporary))
        self.assertIn("Could not write Pitwall event", logs.output[0])
