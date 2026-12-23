"""Download and read VOT2018 (60 videos, 21,356 frames)."""

import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np

DESCRIPTION_URL = "https://data.votchallenge.net/vot2018/main/description.json"


@dataclass
class Sequence:
    name: str
    frame_paths: list
    ground_truth: np.ndarray  # (n_frames, 4, 2)

    def __len__(self):
        return len(self.ground_truth)

    @cached_property
    def frames(self):
        """All frames, decoded once. Drop the Sequence to free the memory."""
        with ThreadPoolExecutor(4) as pool:
            frames = list(pool.map(lambda p: cv2.imread(str(p)), self.frame_paths))
        if any(f is None for f in frames):
            raise OSError(f"{self.name}: unreadable frame")
        return frames


def parse_ground_truth(text):
    rows = []
    for line in text.split():
        v = np.array(line.split(","), dtype=float)
        if len(v) == 4:
            x, y, w, h = v
            v = np.array([x, y, x + w, y, x + w, y + h, x, y + h])
        rows.append(v.reshape(4, 2))
    return np.array(rows)


def load_sequence(root, name):
    folder = Path(root) / name
    gt = parse_ground_truth((folder / "groundtruth.txt").read_text())
    frames = sorted((folder / "color").glob("*.jpg"))
    if len(frames) != len(gt):
        raise ValueError(f"{name}: {len(frames)} frames but {len(gt)} annotations")
    return Sequence(name, frames, gt)


def sequence_names(root):
    return (Path(root) / "list.txt").read_text().split()


def dev_names(names):
    """Every fourth video. Settings are chosen on these; the rest are the test set."""
    return names[::4]


def _fetch(url, folder):
    archive = folder / "download.zip"
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(folder)
            break
        except (OSError, zipfile.BadZipFile):
            if attempt == 3:
                raise
        finally:
            archive.unlink(missing_ok=True)


def download(root, workers=6):
    """Fetch what is missing under `root`. Safe to stop and run again."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DESCRIPTION_URL) as r:
        entries = json.load(r)["sequences"]

    def one(entry):
        folder = root / entry["name"]
        (folder / "color").mkdir(parents=True, exist_ok=True)
        try:
            load_sequence(root, entry["name"])
            return
        except (OSError, ValueError):
            pass
        _fetch(urljoin(DESCRIPTION_URL, entry["annotations"]["url"]), folder)
        _fetch(urljoin(DESCRIPTION_URL, entry["channels"]["color"]["url"]), folder / "color")
        load_sequence(root, entry["name"])
        print(f"{entry['name']}: ready", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, entries))
    (root / "list.txt").write_text("\n".join(e["name"] for e in entries) + "\n")
