#!/usr/bin/env bash
# Clone the official IHEval repo at the commit used for every reported number.
set -euo pipefail
COMMIT=726a62924c3050045954df94347d53fe2bd1090d
[ -d IHEval ] || git clone https://github.com/ytyz1307zzh/IHEval.git IHEval
git -C IHEval checkout "$COMMIT"
python - <<'PY'
import nltk
for r in ("punkt_tab", "punkt"):   # needed by the IFEval scorer
    nltk.download(r, quiet=True)
PY
echo "IHEval ready at $(pwd)/IHEval ($COMMIT)"
