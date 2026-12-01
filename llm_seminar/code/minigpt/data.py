"""Download / load a text corpus and serve random training batches."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Small, public-domain corpora that train in minutes.
DATASETS = {
    # ~1.1 MB, all of Shakespeare's plays (Karpathy's char-rnn dataset)
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    # Grimm's fairy tales, English (Project Gutenberg #2591)
    "grimm": "https://www.gutenberg.org/cache/epub/2591/pg2591.txt",
    # Goethe, Faust I, German (Project Gutenberg #2229)
    "faust": "https://www.gutenberg.org/cache/epub/2229/pg2229.txt",
}


def _strip_gutenberg(text: str) -> str:
    """Remove the Project Gutenberg licence header and footer."""
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1:
        text = text[text.find("\n", start) + 1 :]
    if end != -1:
        text = text[: text.find("*** END OF")]
    return text.replace("\r\n", "\n").strip()


def load_text(name_or_path: str) -> str:
    """`name_or_path` is either a key of DATASETS or a path to a UTF-8 .txt file."""
    p = Path(name_or_path)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    if name_or_path not in DATASETS:
        raise ValueError(f"unknown dataset '{name_or_path}', choose {list(DATASETS)} or a file path")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"{name_or_path}.txt"
    if not cache.exists():
        url = DATASETS[name_or_path]
        print(f"downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "minigpt-seminar"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read().decode("utf-8-sig")
        except OSError as e:
            raise SystemExit(
                f"download failed ({e}).\nDownload {url} in a browser, save it as {cache} "
                f"(or anywhere) and pass the file path via --data."
            ) from e
        cache.write_text(_strip_gutenberg(raw) if "gutenberg" in url else raw, encoding="utf-8")
    return cache.read_text(encoding="utf-8")


class TokenDataset:
    """Holds the encoded corpus and samples (input, target) windows.

    For a window x_1..x_{T+1}:  input = x_1..x_T,  target = x_2..x_{T+1}.
    So position t is trained to predict token t+1 -- all T predictions at once.
    """

    def __init__(self, ids: list[int], val_fraction: float = 0.1):
        data = torch.tensor(ids, dtype=torch.long)
        n = int(len(data) * (1 - val_fraction))
        self.train, self.val = data[:n], data[n:]

    def get_batch(self, split: str, batch_size: int, block_size: int, device: str):
        data = self.train if split == "train" else self.val
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
        return x.to(device), y.to(device)
