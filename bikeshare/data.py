import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "bike-sharing.zip"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def load_data():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dataset archive differs from the pinned UCI release.")
    with ZipFile(ARCHIVE) as bundle, bundle.open("hour.csv") as source:
        df = pd.read_csv(source, usecols=["dteday", "hr", "holiday", "cnt", "weathersit"])
    times = pd.to_datetime(df.pop("dteday")) + pd.to_timedelta(df.pop("hr"), unit="h")
    return df.set_index(times.rename("timestamp"), verify_integrity=True).sort_index()
