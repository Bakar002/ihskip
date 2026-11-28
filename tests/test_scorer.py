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
print("ALL OK")
