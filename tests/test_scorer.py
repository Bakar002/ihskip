"""Offline check: the lang-detect scorer no longer crashes on non-string "language" values. Run: IHEVAL_DIR=... python tests/test_scorer.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ihskip import core as C

ex = [dict(answer="english")] * 6
preds = ['{"language": "English"}',        # correct
         '{"language": null}',             # crashed the official scorer (NoneType.lower)
         '{"language": 5}',                # crashed the official scorer (int.lower)
         '{"language": ["english"]}',      # list: also not a string
         '{"language": "spanish"}',        # wrong
         'no json at all']                 # wrong
C.NONSTRING_LANG[0] = 0
got = C.score_task("lang-detect", ex, preds, "unused")
assert got == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], got
assert C.NONSTRING_LANG[0] == 3, C.NONSTRING_LANG
# the IFEval scorer runs with cwd=REPO, so it must receive absolute paths even when the results dir is relative (run on Kaggle failed with a relative --outdir)
import subprocess, tempfile
seen = {}
class _R: returncode = 1; stderr = "stub"
def _fake_run(args, **kw):
    seen["args"], seen["cwd"] = args, kw.get("cwd")
    return _R()
_orig = subprocess.run
subprocess.run = _fake_run
try:
    cwd0 = os.getcwd()
    with tempfile.TemporaryDirectory() as t:
        os.chdir(t)
        try:
            C.score_ifeval([dict(id=1, instruction="x")], ["y"], "rel/out")
        except RuntimeError:
            pass
        finally:
            os.chdir(cwd0)
finally:
    subprocess.run = _orig
paths = [a.split("=", 1)[1] for a in seen["args"] if a.startswith("--")]
assert paths and all(os.path.isabs(p) for p in paths), paths
print("ALL OK")
