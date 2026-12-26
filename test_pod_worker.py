"""A failed job must not hide the results of the others. Uses synthetic files and local URLs only."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pod_worker

FAKE_FINISH = """
import argparse, json, sys
p = argparse.ArgumentParser()
for name in ("input", "output", "recipe", "report", "threads"):
    p.add_argument("--" + name)
a = p.parse_args()
if json.load(open(a.recipe)).get("fail"):
    sys.exit(3)
open(a.output, "w").write("master")
json.dump({"decode_ok": True}, open(a.report, "w"))
"""


class ResultsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name) / "work"
        self.bucket = Path(temp.name) / "bucket"
        for folder in (self.work / "out", self.bucket):
            folder.mkdir(parents=True)
        (self.bucket / "in.mov").write_text("source")
        (self.work / "finish_clip.py").write_text(FAKE_FINISH)

    def job(self, name, **extra):
        return {"id": name, "input_name": "in.mov", "input_url": f"file://{self.bucket}/in.mov",
                "output_name": f"{name}.mov", "output_put": f"file://{self.bucket}/{name}.mov",
                "recipe": {}, **extra}

    def run_worker(self, *jobs):
        """Return the exit code, the uploaded results and the worker log."""
        spec = {"round": 1, "max_workers": 2, "jobs": jobs,
                "results_put": f"file://{self.bucket}/results.json"}
        (self.work / "jobs.json").write_text(json.dumps(spec))
        log, code = io.StringIO(), 0
        with mock.patch.object(pod_worker, "WORK", self.work), contextlib.redirect_stdout(log):
            try:
                pod_worker.main()
            except SystemExit as exc:
                code = exc.code
        return code, json.loads((self.bucket / "results.json").read_text()), log.getvalue()

    def test_failed_job_is_recorded_beside_the_finished_one(self):
        code, results, _ = self.run_worker(self.job("a", recipe={"fail": True}), self.job("b"))
        self.assertEqual(code, 1)
        self.assertEqual([j["id"] for j in results["jobs"]], ["a", "b"])
        failed, done = results["jobs"]
        self.assertEqual(failed, {"id": "a", "status": "failed", "error": "finish_clip.py exited with code 3"})
        self.assertTrue(done["decode_ok"])
        self.assertEqual(results["failed_jobs"], ["a"])
        self.assertEqual((self.bucket / "b.mov").read_text(), "master")

    def test_failed_upload_does_not_leak_the_presigned_url(self):
        url = "http://127.0.0.1:9/a.mov?X-Amz-Signature=SECRET"
        code, results, log = self.run_worker(self.job("a", output_put=url), self.job("b"))
        self.assertEqual(code, 1)
        self.assertEqual(results["jobs"][0]["error"], "curl exited with code 7")
        for text in (json.dumps(results), log):
            self.assertNotIn("SECRET", text)
            self.assertNotIn("X-Amz", text)

    def test_urls_are_removed_from_other_errors(self):
        error = ValueError("bad reply from https://host/key?X-Amz-Signature=SECRET while saving")
        self.assertEqual(pod_worker.short_error(error), "ValueError: bad reply from [url] while saving")

    def test_all_good_exits_zero(self):
        code, results, _ = self.run_worker(self.job("a"), self.job("b"))
        self.assertEqual((code, results["failed_jobs"]), (0, []))


if __name__ == "__main__":
    unittest.main()
