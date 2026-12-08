"""
dataset.py
==========
Loading, cleaning and splitting the data. Shared by the Phase 2 notebook and the demo.

    fetch_datasets(data_raw)                 download missing raw files from the public Drive mirror
    load_phiusiil(data_raw)                  PhiUSIIL -> one row per host, label 1 = phishing
    load_kaggle_benign(data_raw, exclude)    extra LEGIT hosts from the Kaggle "Malicious URLs" set
    load_openphish(data_raw)                 OpenPhish snapshot(s) -> list of URLs
    make_groups(hosts)                       group id per host for a leak-free split
    split_70_15_15(y, groups)                train / validation / test indices
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from feature_extractor import get_host, registered_domain

RANDOM_STATE = 42

DRIVE_FILES = {   # path inside data/raw  ->  Google Drive file id (public mirror)
    "phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv": "1Z1bl8sC20liaBjJItHhPpBKyMEFxipZo",
    "iscx/malicious_phish.csv":                   "115okhAOU-JQlPrHzymJRCnUrCl8UYmKv",
    "openphish/feed_2026-11-21.txt":              "1pl6VScQdvcaWreY57KOZ26dFB3c_iY1j",
    "tranco/top-1m.csv":                          "1vcClEsWolCJOM3dWmtXzmvTysMwuSFlZ",
}
# Real bank / login URLs used ONLY as an external false-positive check (never trained on).
BANK_URLS = [
    "https://www.cibeg.com/en/personal",
    "https://cibeg.com/en/personal/accounts-and-deposits",
    "https://online.cibeg.com/",
    "https://www.nbe.com.eg/NBE/E/#/EN/Home",
    "https://www.banquemisr.com/en/Home/PERSONAL",
    "https://www.qnbalahli.com/sites/qnb/qnbegypt/page/en/enhome.html",
    "https://www.aaib.com/personal",
    "https://www.hsbc.com.eg/accounts/",
    "https://www.alexbank.com/En/Personal",
    "https://www.chase.com/personal/checking",
    "https://secure.chase.com/web/auth/dashboard",
    "https://www.bankofamerica.com/online-banking/",
    "https://www.paypal.com/eg/signin",
    "https://login.microsoftonline.com/",
    "http://github.com/login",
]

PHIUSIIL_UCI_ZIP ="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def fetch_datasets(data_raw: Path, verbose: bool = True) -> None:
    """Download every file in DRIVE_FILES that is missing. PhiUSIIL falls back to UCI."""
    data_raw = Path(data_raw)
    for rel, file_id in DRIVE_FILES.items():
        dest = data_raw / rel
        if dest.exists() and dest.stat().st_size > 0:
            if verbose:
                print(f"✔ already here : {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        try:
            try:
                import gdown
            except ImportError:
                os.system(f"{sys.executable} -m pip install -q gdown")
                import gdown
            gdown.download(id=file_id, output=str(dest), quiet=True)
            ok = dest.exists() and dest.stat().st_size > 0
        except Exception as e:                       # noqa: BLE001
            print(f"  Drive failed for {rel}: {type(e).__name__}")
        if not ok and dest.exists():
            dest.unlink()
        if not ok and rel.startswith("phiusiil/"):
            import io, urllib.request, zipfile
            print("  falling back to UCI for PhiUSIIL ...")
            with urllib.request.urlopen(PHIUSIIL_UCI_ZIP, timeout=600) as r:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest.parent)
            ok = dest.exists()
        if verbose:
            print(f"{'✔ downloaded  ' if ok else '✘ missing     '}: {rel}")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_phiusiil(data_raw: Path) -> pd.DataFrame:
    """Same cleaning as Phase 1. Columns: url, host, label (1 = phishing), source."""
    raw = pd.read_csv(Path(data_raw) / "phiusiil" / "PhiUSIIL_Phishing_URL_Dataset.csv",
                      usecols=["URL", "label"])
    df = pd.DataFrame({"url": raw["URL"].astype(str).str.strip(),
                       "label": 1 - raw["label"]})              # PhiUSIIL: 1 = legit -> flip
    df = df.dropna().query("url != ''").drop_duplicates("url")
    df["host"] = df["url"].map(get_host)
    df = df[df["host"] != ""]
    n_labels = df.groupby("host")["label"].nunique()
    df = df[~df["host"].isin(n_labels[n_labels > 1].index)]     # conflicting labels
    df = df.drop_duplicates("host").reset_index(drop=True)
    df["source"] = "phiusiil"
    return df[["url", "host", "label", "source"]]


def load_tranco_domains(data_raw: Path) -> set[str]:
    """Registered domains of the Tranco Top-1M list (popular, real websites)."""
    top = pd.read_csv(Path(data_raw) / "tranco" / "top-1m.csv", header=None, names=["rank", "domain"])
    return set(top["domain"].astype(str).str.lower())


def load_kaggle_benign(data_raw: Path, exclude_hosts=(), max_per_domain: int = 20,
                       popular_domains: set | None = None,
                       random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Legit hosts from Kaggle 'Malicious URLs' (benign rows only).

    - a host that also appears as phishing / malware / defacement in Kaggle is dropped
    - hosts in `exclude_hosts` (e.g. every PhiUSIIL / OpenPhish host) are dropped
    - if `popular_domains` is given (Tranco Top-1M), only hosts whose registered domain is in it
      are kept. The raw Kaggle "benign" class contains obvious phishing such as
      paypal.com.us.cgi-bin.webscr...zelindaoticas.com.br; requiring a popular registered
      domain removes almost all of it.
    - at most `max_per_domain` hosts per registered domain, so blogspot.com (6k+ blogs)
      cannot dominate the legit class
    The Kaggle phishing class is NOT used: about 23% of it is label noise (wikipedia.org, ietf.org ...).
    """
    k = pd.read_csv(Path(data_raw) / "iscx" / "malicious_phish.csv")
    k["host"] = k["url"].astype(str).map(get_host)
    k = k[k["host"] != ""]
    not_benign = set(k.loc[k["type"] != "benign", "host"])
    b = k[k["type"] == "benign"].drop_duplicates("host")
    b = b[~b["host"].isin(not_benign) & ~b["host"].isin(set(exclude_hosts))]
    if popular_domains is not None:
        b = b[b["host"].map(registered_domain).isin(popular_domains)]
    b = b.sample(frac=1, random_state=random_state)              # random hosts kept per domain
    b = b[b.groupby(b["host"].map(registered_domain)).cumcount() < max_per_domain]
    out = pd.DataFrame({"url": b["url"].values, "host": b["host"].values,
                        "label": 0, "source": "kaggle_benign"})
    return out.reset_index(drop=True)


def fetch_openphish_today(data_raw: Path) -> Path | None:
    """Save today's live OpenPhish feed as data/raw/openphish/feed_<today>.txt (if not saved yet).
    Each run day adds one more snapshot for the drift test."""
    import datetime, urllib.request
    dest = Path(data_raw) / "openphish" / f"feed_{datetime.date.today().isoformat()}.txt"
    if dest.exists():
        return dest
    try:
        req = urllib.request.Request("https://openphish.com/feed.txt", headers={"User-Agent": "Mozilla/5.0"})
        text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        if text.strip():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
            return dest
    except Exception as e:                                   # noqa: BLE001
        print(f"live OpenPhish feed unavailable ({type(e).__name__})")
    return None


def load_openphish_snapshots(data_raw: Path) -> dict[str, list[str]]:
    """{date: [urls]} for every local snapshot feed_YYYY-MM-DD.txt."""
    snaps = {}
    for f in sorted((Path(data_raw) / "openphish").glob("feed_*.txt")):
        snaps[f.stem.replace("feed_", "")] = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return snaps


def load_openphish(data_raw: Path) -> list[str]:
    """All URLs from every local OpenPhish snapshot, de-duplicated."""
    urls = [u for snap in load_openphish_snapshots(data_raw).values() for u in snap]
    return list(dict.fromkeys(urls))


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def make_groups(hosts: pd.Series, shared_platform_size: int = 100) -> np.ndarray:
    """Group = registered domain, except on shared platforms (> 100 hosts, e.g. web.app),
    where each host is a different customer's site and is its own group."""
    hosts = pd.Series(hosts).reset_index(drop=True)
    reg = hosts.map(registered_domain)
    size = reg.map(reg.value_counts())
    return np.where(size > shared_platform_size, hosts, reg)


def split_70_15_15(y, groups, random_state: int = RANDOM_STATE):
    """StratifiedGroupKFold into 20 folds: 14 -> train, 3 -> validation, 3 -> test."""
    y = np.asarray(y)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=random_state)
    fold = np.empty(len(y), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[idx] = k
    return (np.where(fold >= 6)[0],                     # train
            np.where((fold >= 3) & (fold < 6))[0],      # validation
            np.where(fold < 3)[0])                      # test
