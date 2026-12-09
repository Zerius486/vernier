#!/usr/bin/env python3
"""
训练 Vernier 超轻量装甲板数字分类 MLP（28x20 -> 64 -> 32 -> 9），
并导出为 Vernier 二进制权重格式（VRMLP001，按 [in_dim][out_dim] 行主序存放以适配 CUDA 合并访存）。

数据集目录结构（按文件夹名固定映射类别 ID，缺类不会顺延重编号）：
    dataset/
      0/  (负样本 / 非装甲板)
      1/  (1 号英雄)
      2/  (2 号工程)
      3/  (3 号步兵)
      4/  (4 号步兵)
      5/  (5 号步兵)
      6/  (前哨站)
      7/  (哨兵)
      8/  (基地)
"""

import argparse
import copy
import random
import struct
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets.folder import default_loader, is_image_file

INPUT_W = 20
INPUT_H = 28
INPUT_DIM = INPUT_W * INPUT_H  # 560
HIDDEN1 = 64
HIDDEN2 = 32
NUM_CLASSES = 9


class VernierMlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, HIDDEN1)
        self.fc2 = nn.Linear(HIDDEN1, HIDDEN2)
        self.fc3 = nn.Linear(HIDDEN2, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class FixedClassDataset(Dataset):
    """按固定标签索引加载图像样本，确保目录名直接对应 class_id。"""

    def __init__(self, samples: List[Tuple[Path, int]], transform: Optional[Callable] = None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = default_loader(str(path))
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def collect_and_split_samples(
    root: Path, val_split: float, seed: int
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[int]]:
    if not root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在: {root}")
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"--val-split 必须在 [0.0, 1.0) 范围内，当前为 {val_split}")

    per_class: List[List[Tuple[Path, int]]] = [[] for _ in range(NUM_CLASSES)]
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if not entry.name.isdigit():
            print(f"[Warn] 忽略非数字类别目录: {entry.name}")
            continue
        cid = int(entry.name)
        if str(cid) != entry.name or not (0 <= cid < NUM_CLASSES):
            print(f"[Warn] 忽略超出 0..{NUM_CLASSES - 1} 范围的目录: {entry.name}")
            continue

        files = sorted(p for p in entry.rglob("*") if p.is_file() and is_image_file(p.name))
        per_class[cid] = [(p, cid) for p in files]

    counts = [len(c) for c in per_class]
    total = sum(counts)
    if total == 0:
        raise RuntimeError(f"在 {root} 下未找到任何有效图像样本（需放在 0..{NUM_CLASSES - 1} 子目录中）")

    rng = random.Random(seed)
    train_samples: List[Tuple[Path, int]] = []
    val_samples: List[Tuple[Path, int]] = []

    for cls_items in per_class:
        if not cls_items:
            continue
        shuffled = list(cls_items)
        rng.shuffle(shuffled)
        if val_split > 0.0 and len(shuffled) >= 2:
            n_val = max(1, int(round(len(shuffled) * val_split)))
            n_val = min(n_val, len(shuffled) - 1)
            val_samples.extend(shuffled[:n_val])
            train_samples.extend(shuffled[n_val:])
        else:
            train_samples.extend(shuffled)

    return train_samples, val_samples, counts


def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            total_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += imgs.size(0)
    return total_loss / max(1, total), correct / max(1, total)


def export_vrmlp(model: VernierMlp, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        # 文件头：magic[8], input_w, input_h, hidden1, hidden2, num_classes, reserved
        f.write(
            struct.pack(
                "<8s6I", b"VRMLP001", INPUT_W, INPUT_H, HIDDEN1, HIDDEN2, NUM_CLASSES, 0
            )
        )
        # PyTorch Linear 权重形状为 [out_dim, in_dim]；转置为 [in_dim, out_dim]，
        # 使 CUDA 线程（tid -> out_dim）对全局显存达到 100% 合并访存
        for layer in (model.fc1, model.fc2, model.fc3):
            w_t = layer.weight.detach().cpu().numpy().T.astype(np.float32, copy=False)
            b = layer.bias.detach().cpu().numpy().astype(np.float32, copy=False)
            f.write(np.ascontiguousarray(w_t).tobytes())
            f.write(np.ascontiguousarray(b).tobytes())
    print(f"Exported Vernier MLP weights to {out_path} ({out_path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export Vernier 28x20 MLP")
    parser.add_argument("--data", type=Path, required=True, help="Dataset root containing 0..8 dirs")
    parser.add_argument("--out", type=Path, default=Path("models/armor_mlp.bin"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation ratio in [0, 1); 0 disables")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_samples, val_samples, counts = collect_and_split_samples(
        args.data, args.val_split, args.seed
    )
    count_str = ", ".join(f"{cid}:{cnt}" for cid, cnt in enumerate(counts))
    print(f"Class counts -> {count_str}")
    print(f"Dataset split -> train={len(train_samples)}, val={len(val_samples)}")

    tfm = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((INPUT_H, INPUT_W)),
            transforms.ToTensor(),
        ]
    )

    train_ds = FixedClassDataset(train_samples, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader: Optional[DataLoader] = None
    if val_samples:
        val_ds = FixedClassDataset(val_samples, transform=tfm)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VernierMlp().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += imgs.size(0)

        train_loss = total_loss / max(1, total)
        train_acc = correct / max(1, total)

        if val_loader is not None:
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
            )
            if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
        else:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Selected best checkpoint (val_acc={best_val_acc:.4f}, val_loss={best_val_loss:.4f})")

    export_vrmlp(model, args.out)


if __name__ == "__main__":
    main()
