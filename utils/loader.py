import io
from typing import Tuple

import pandas as pd

try:
    import chardet
except ImportError:  # pragma: no cover - handled at runtime
    chardet = None


def detect_encoding(raw: bytes) -> str:
    if chardet is None:
        return "utf-8"

    try:
        r = chardet.detect(raw)
        return r.get("encoding", "utf-8") or "utf-8"
    except Exception:
        return "utf-8"


def read_dataset(uploaded_file) -> Tuple[pd.DataFrame, dict]:
    raw = uploaded_file.read()
    uploaded_file.seek(0)
    name = getattr(uploaded_file, "name", "dataset")

    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8", errors="replace")
    else:
        raw_bytes = raw

    encoding = detect_encoding(raw_bytes)

    try:
        if name.lower().endswith((".xls", ".xlsx")):
            df = pd.read_excel(io.BytesIO(raw_bytes))
        elif name.lower().endswith(".json"):
            df = pd.read_json(io.BytesIO(raw_bytes), encoding=encoding)
        else:
            df = pd.read_csv(io.StringIO(raw_bytes.decode(encoding, errors="replace")), low_memory=False)
    except Exception:
        try:
            df = pd.read_csv(io.StringIO(raw_bytes.decode(encoding, errors="replace")), low_memory=False)
        except Exception as e:
            raise e

    meta = {
        "name": name,
        "rows": df.shape[0],
        "cols": df.shape[1],
        "memory_usage": df.memory_usage(deep=True).sum(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
    }
    return df, meta


def load_dataset(uploaded_file):
    return read_dataset(uploaded_file)
