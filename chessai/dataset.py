"""Fixed-width, append-only decision records. No need to load millions into RAM."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .constants import PACKED_MASK_BYTES

RECORD_DTYPE = np.dtype([
    ("board", "u1", (18, 8, 8)),
    ("legal", "u1", (PACKED_MASK_BYTES,)),
    ("time", "<f4", (4,)),
    ("target", "<u2"),
    ("player", "<u4"),
    ("ply", "<u2"),
    ("game_id", "<u4"),
])


class DecisionDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str):
        self.path = Path(data_dir) / f"{split}.bin"
        if not self.path.exists():
            raise FileNotFoundError(f"Missing split: {self.path}. Run chessai.prepare first.")
        size = self.path.stat().st_size
        if size % RECORD_DTYPE.itemsize:
            raise ValueError(f"Corrupt record file (incorrect byte length): {self.path}")
        self.count = size // RECORD_DTYPE.itemsize
        self._records = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self._records is None:
            self._records = np.memmap(self.path, mode="r", dtype=RECORD_DTYPE)
        rec = self._records[index]
        return (rec["board"].copy(), rec["legal"].copy(), rec["time"].copy(),
                int(rec["target"]), int(rec["player"]), int(rec["ply"]))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_records"] = None  # supports Windows spawn-based DataLoader workers
        return state


def collate(batch):
    boards, packed, times, labels, players, plies = zip(*batch)
    return {
        "board": torch.from_numpy(np.stack(boards)),
        "legal": torch.from_numpy(np.unpackbits(np.stack(packed), axis=-1, count=4672, bitorder="little").astype(bool)),
        "time": torch.from_numpy(np.stack(times)),
        "target": torch.tensor(labels, dtype=torch.long),
        "player": torch.tensor(players, dtype=torch.long),
        "ply": torch.tensor(plies, dtype=torch.long),
    }
