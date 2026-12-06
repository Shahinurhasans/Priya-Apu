"""
Adversarial Evaluation Script for the TRADES Robust Model (FGSM & PGD, 5 Budgets)
Loads: /kaggle/working/saved_models/robust_model.pth
Evaluates on the exact same 20% stratified test split (SEED=42) with 2x T4 GPUs.

Features:
- Pure PyTorch FGSM & PGD (10 steps) in exact [0, 1] pixel space across 5 budgets:
  1/255, 2/255, 4/255, 8/255, 16/255
- Dual T4 GPU (nn.DataParallel) + FP16 autocast + frozen weights (BATCH_SIZE=64)
- Live tqdm progress bars + full vulnerability table (Accuracy, Drop, Attack Success Rate)
- Automatic Before vs. After comparison against the standard model if
  /kaggle/working/adversarial_results/attack_results.json is present
- Saves plots & JSON results to /kaggle/working/robust_adversarial_results/
"""

import os
import gc
import json
import time
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageFile
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ImageFile.LOAD_TRUNCATED_IMAGES = True


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
class RobustEvalConfig:
    ROBUST_CKPT_PATH = "/kaggle/working/saved_models/robust_model.pth"
    BASELINE_JSON_PATH = "/kaggle/working/adversarial_results/attack_results.json"
    DATA_ROOT = "/kaggle/working/binary"
    CACHE_DIR = "/kaggle/working/cached_images_512"
    OUT_DIR = "/kaggle/working/robust_adversarial_results"

    SEED = 42
    TEST_SIZE = 0.20
    BATCH_SIZE = 16        # Auto-scaled to 32 on L4 and 64 on A100
    NUM_WORKERS = 0        # Avoids Python 3.13 QueueFeederThread errors; 150 test images preload into RAM
    USE_AMP_EVAL = True
    USE_BF16 = False       # Auto-enabled on L4 / A100 (same exponent range as FP32 -> zero underflow, 3-6x faster)
    USE_GRAD_CKPT = True   # Auto-disabled on L4 / A100 for extra speedup

    # Same 5 L_inf perturbation budgets in [0, 1] pixel space
    EPSILONS = [0.00001, 0.0001, 0.001, 0.01, 0.1]
    EPS_LABELS = ["0.00001", "0.0001", "0.001", "0.01", "0.1"]

    # Same PGD hyperparameters
    PGD_STEPS = 10
    PGD_RANDOM_START = True


def configure_hardware(cfg: RobustEvalConfig):
    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    if major >= 8 and torch.cuda.is_bf16_supported():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg.USE_BF16 = True
        cfg.USE_GRAD_CKPT = False
        cfg.BATCH_SIZE = 64 if vram_gb >= 35 else (32 if vram_gb >= 20 else 16)
        print(f"[Auto-Tune] {gpu_name} ({vram_gb:.1f} GB) -> BF16 + TF32, grad_ckpt=False, batch_size={cfg.BATCH_SIZE}")
    else:
        cfg.USE_BF16 = False
        cfg.USE_GRAD_CKPT = False
        cfg.BATCH_SIZE = 16 if torch.cuda.device_count() == 1 else 32
        print(f"[Auto-Tune] {gpu_name} ({vram_gb:.1f} GB) -> Loss-Scaled FP16 Tensor Cores, grad_ckpt=False, batch_size={cfg.BATCH_SIZE}")


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2. DATASET LOADER (EXACT SAME 20% TEST SPLIT)
# =============================================================================
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def discover_dataset(root_dir: str):
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root_dir}")

    candidate_dirs = [root] + [p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts]
    for parent in candidate_dirs:
        if "__MACOSX" in parent.parts or parent.name.startswith("."):
            continue
        subdirs = sorted(
            [
                d for d in parent.iterdir()
                if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"
            ],
            key=lambda x: x.name.lower(),
        )
        valid_subdirs = [
            d for d in subdirs
            if any(f.is_file() and f.suffix.lower() in VALID_EXTS for f in d.iterdir())
        ]
        if len(valid_subdirs) == 2:
            class_names = [d.name for d in valid_subdirs]
            paths, labels = [], []
            for idx, cls_dir in enumerate(valid_subdirs):
                files = sorted(
                    [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS]
                )
                for f in files:
                    paths.append(str(f))
                    labels.append(idx)
            return class_names, np.array(paths), np.array(labels)

    raise RuntimeError(f"Could not find 2 class folders under {root_dir}")


class PixelSpaceDataset(Dataset):
    def __init__(self, image_paths, labels, img_size: int, is_cached: bool = True):
        self.image_paths = image_paths
        self.labels = labels
        self.is_cached = is_cached
        self.transform = transforms.Compose([
            transforms.Resize(int(img_size * 1.08)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),  # [0.0, 1.0]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        with Image.open(self.image_paths[idx]) as img:
            if not self.is_cached:
                img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            tensor = self.transform(img)
        return tensor, int(self.labels[idx])


# =============================================================================
# 3. NORMALIZED MODEL WRAPPER & LOADER
# =============================================================================
class NormalizedModel(nn.Module):
    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def load_robust_model(ckpt_path: str, device: torch.device, use_grad_ckpt: bool = True):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Robust model checkpoint not found at: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_model = timm.create_model(
        ckpt["model_name"], pretrained=False, num_classes=len(ckpt["class_names"])
    )
    base_model.load_state_dict(ckpt["state_dict"])
    if use_grad_ckpt and hasattr(base_model, "set_grad_checkpointing"):
        base_model.set_grad_checkpointing(True)  # Cuts FP32 activation VRAM by ~70% on T4

    wrapped = NormalizedModel(base_model, ckpt["mean"], ckpt["std"]).to(device)
    wrapped.eval()
    for p in wrapped.parameters():
        p.requires_grad = False

    if torch.cuda.device_count() > 1:
        wrapped = nn.DataParallel(wrapped)

    return wrapped, ckpt


# =============================================================================
# 4. FGSM & PGD ATTACKS (PIXEL-SPACE L_INF)
# =============================================================================
def fgsm_attack(model, images, labels, eps: float, use_bf16: bool = False):
    if eps == 0.0:
        return images.clone()

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    loss_scale = 1.0 if use_bf16 else 1024.0
    x_adv = images.clone().detach().float().requires_grad_(True)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
        logits = model(x_adv)
        loss = F.cross_entropy(logits, labels) * loss_scale

    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
    x_adv = torch.clamp(x_adv + eps * grad.sign(), 0.0, 1.0).detach()
    return x_adv


def pgd_attack(
    model,
    images,
    labels,
    eps: float,
    steps: int = 10,
    alpha: float = None,
    random_start: bool = True,
    use_bf16: bool = False,
):
    if eps == 0.0:
        return images.clone()

    if alpha is None:
        alpha = eps / 4.0

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    loss_scale = 1.0 if use_bf16 else 1024.0
    x_orig = images.clone().detach().float()
    if random_start:
        x_adv = torch.clamp(x_orig + torch.empty_like(x_orig).uniform_(-eps, eps), 0.0, 1.0)
    else:
        x_adv = x_orig.clone()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            logits = model(x_adv)
            loss = F.cross_entropy(logits, labels) * loss_scale

        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = torch.clamp(x_orig + delta, 0.0, 1.0)

    return x_adv.detach()


# =============================================================================
# 5. EVALUATION HELPERS
# =============================================================================
@torch.no_grad()
def evaluate_clean(model, loader, device, use_amp: bool = True):
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="Evaluating Clean [eps=0]", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return float(accuracy_score(all_labels, all_preds)), all_preds, all_labels


def evaluate_attack(model, loader, device, attack_name: str, eps: float, eps_label: str, clean_preds, cfg):
    all_adv_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc=f"Robust {attack_name} [eps={eps_label}]", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if attack_name == "FGSM":
            adv_images = fgsm_attack(model, images, labels, eps=eps, use_bf16=cfg.USE_BF16)
        else:
            adv_images = pgd_attack(
                model,
                images,
                labels,
                eps=eps,
                steps=cfg.PGD_STEPS,
                alpha=eps / 4.0,
                random_start=cfg.PGD_RANDOM_START,
                use_bf16=cfg.USE_BF16,
            )

        amp_dtype = torch.bfloat16 if cfg.USE_BF16 else torch.float16
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=cfg.USE_AMP_EVAL):
            logits = model(adv_images)

        all_adv_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_adv_preds = np.concatenate(all_adv_preds)
    all_labels = np.concatenate(all_labels)

    adv_acc = accuracy_score(all_labels, all_adv_preds)
    correct_mask = (clean_preds == all_labels)
    asr = float((all_adv_preds[correct_mask] != all_labels[correct_mask]).sum() / correct_mask.sum()) if correct_mask.sum() > 0 else 0.0
    return float(adv_acc), asr


# =============================================================================
# 6. PLOTS (ROBUST CURVES + BEFORE VS. AFTER COMPARISON + VISUAL EXAMPLES)
# =============================================================================
def plot_robust_curves(robust_res, out_dir: str, baseline_res=None):
    eps_labels = ["0 (Clean)"] + robust_res["eps_labels"]
    x = np.arange(len(eps_labels))

    r_fgsm = [robust_res["clean_accuracy"] * 100] + [r["accuracy"] * 100 for r in robust_res["fgsm"]]
    r_pgd = [robust_res["clean_accuracy"] * 100] + [r["accuracy"] * 100 for r in robust_res["pgd"]]
    r_fgsm_asr = [0.0] + [r["asr"] * 100 for r in robust_res["fgsm"]]
    r_pgd_asr = [0.0] + [r["asr"] * 100 for r in robust_res["pgd"]]

    # Plot 1: Robust model accuracy & ASR
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(x, r_fgsm, marker="o", linewidth=2.5, label="Robust - FGSM", color="#2ca02c")
    axes[0].plot(x, r_pgd, marker="s", linewidth=2.5, label=f"Robust - PGD ({robust_res['pgd_steps']} steps)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(eps_labels, rotation=15)
    axes[0].set_ylim(-5, 105)
    axes[0].set_xlabel("Perturbation Budget (L_inf epsilon)", fontsize=11)
    axes[0].set_ylabel("Test Accuracy (%)", fontsize=11)
    axes[0].set_title("TRADES Robust Model Accuracy under FGSM & PGD", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=10)

    axes[1].plot(x, r_fgsm_asr, marker="o", linewidth=2.5, label="Robust - FGSM ASR", color="#2ca02c")
    axes[1].plot(x, r_pgd_asr, marker="s", linewidth=2.5, label=f"Robust - PGD ASR", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(eps_labels, rotation=15)
    axes[1].set_ylim(-5, 105)
    axes[1].set_xlabel("Perturbation Budget (L_inf epsilon)", fontsize=11)
    axes[1].set_ylabel("Attack Success Rate (%)", fontsize=11)
    axes[1].set_title("TRADES Robust Model Attack Success Rate (Lower = Better)", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    p1 = os.path.join(out_dir, "robust_vulnerability_curve.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved robust vulnerability curve to: {p1}")

    # Plot 2: Standard vs. Robust Comparison (if baseline JSON exists)
    if baseline_res is not None:
        b_fgsm = [baseline_res["clean_accuracy"] * 100] + [r["accuracy"] * 100 for r in baseline_res["fgsm"]]
        b_pgd = [baseline_res["clean_accuracy"] * 100] + [r["accuracy"] * 100 for r in baseline_res["pgd"]]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(x, b_fgsm, marker="o", linestyle="--", linewidth=2.2, label="Standard Model (Before)", color="#d62728")
        axes[0].plot(x, r_fgsm, marker="o", linewidth=2.8, label="TRADES Robust Model (After)", color="#2ca02c")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(eps_labels, rotation=15)
        axes[0].set_ylim(-5, 105)
        axes[0].set_xlabel("Perturbation Budget (epsilon)", fontsize=11)
        axes[0].set_ylabel("Test Accuracy (%)", fontsize=11)
        axes[0].set_title("FGSM Robustness: Standard vs. TRADES Robust", fontsize=12, fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=10)

        axes[1].plot(x, b_pgd, marker="s", linestyle="--", linewidth=2.2, label="Standard Model (Before)", color="#d62728")
        axes[1].plot(x, r_pgd, marker="s", linewidth=2.8, label="TRADES Robust Model (After)", color="#2ca02c")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(eps_labels, rotation=15)
        axes[1].set_ylim(-5, 105)
        axes[1].set_xlabel("Perturbation Budget (epsilon)", fontsize=11)
        axes[1].set_ylabel("Test Accuracy (%)", fontsize=11)
        axes[1].set_title(f"PGD-{robust_res['pgd_steps']} Robustness: Standard vs. TRADES Robust", fontsize=12, fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=10)

        plt.tight_layout()
        p2 = os.path.join(out_dir, "before_vs_after_robustness.png")
        plt.savefig(p2, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved Before vs. After comparison plot to: {p2}")


def save_visual_examples(model, dataset, class_names, device, cfg: RobustEvalConfig, vis_eps: float = 0.01):
    n_samples = min(3, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, n_samples, dtype=int)

    images = torch.stack([dataset[i][0] for i in indices]).to(device)
    labels = torch.tensor([dataset[i][1] for i in indices], device=device)

    adv_fgsm = fgsm_attack(model, images, labels, eps=vis_eps)
    adv_pgd = pgd_attack(
        model, images, labels, eps=vis_eps, steps=cfg.PGD_STEPS, alpha=vis_eps / 4.0
    )

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=cfg.USE_AMP_EVAL):
        p_clean = F.softmax(model(images), dim=1).cpu().numpy()
        p_fgsm = F.softmax(model(adv_fgsm), dim=1).cpu().numpy()
        p_pgd = F.softmax(model(adv_pgd), dim=1).cpu().numpy()

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for row in range(n_samples):
        gt = class_names[labels[row].item()]
        img_c = images[row].cpu().permute(1, 2, 0).numpy()
        img_f = adv_fgsm[row].cpu().permute(1, 2, 0).numpy()
        img_p = adv_pgd[row].cpu().permute(1, 2, 0).numpy()
        noise = np.clip((img_p - img_c) * 10.0 + 0.5, 0.0, 1.0)

        c_idx, f_idx, p_idx = p_clean[row].argmax(), p_fgsm[row].argmax(), p_pgd[row].argmax()

        axes[row, 0].imshow(img_c)
        axes[row, 0].set_title(f"Clean (GT: {gt})\nPred: {class_names[c_idx]} ({p_clean[row][c_idx]*100:.1f}%)", fontsize=10)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(noise)
        axes[row, 1].set_title(f"PGD Noise (x10)\neps={vis_eps}", fontsize=10)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(img_f)
        axes[row, 2].set_title(f"FGSM (eps={vis_eps})\nPred: {class_names[f_idx]} ({p_fgsm[row][f_idx]*100:.1f}%)", fontsize=10)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(img_p)
        axes[row, 3].set_title(f"PGD-{cfg.PGD_STEPS} (eps={vis_eps})\nPred: {class_names[p_idx]} ({p_pgd[row][p_idx]*100:.1f}%)", fontsize=10)
        axes[row, 3].axis("off")

    plt.tight_layout()
    save_path = os.path.join(cfg.OUT_DIR, "robust_adversarial_examples.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved robust visual examples to: {save_path}")


# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================
def main():
    cfg = RobustEvalConfig()
    seed_everything(cfg.SEED)
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_hardware(cfg)
    print("=" * 88)
    print(f"TRADES Robust Model Attack Evaluation | Device: {device} | GPUs: {torch.cuda.device_count()}")
    print("=" * 88)

    # 1. Load TRADES robust model
    model, ckpt = load_robust_model(cfg.ROBUST_CKPT_PATH, device, use_grad_ckpt=cfg.USE_GRAD_CKPT)
    class_names = ckpt["class_names"]
    img_size = ckpt["img_size"]
    print(f"Loaded robust model : {ckpt['model_name']} (Epoch {ckpt['epoch']}, TRADES eps={ckpt.get('trades_eps', 8/255)*255:.0f}/255)")
    print(f"Classes             : {class_names} | Image size: {img_size}x{img_size} | Batch size: {cfg.BATCH_SIZE}")

    # 2. Exact same 20% test split
    use_cache = os.path.exists(cfg.CACHE_DIR) and any(Path(cfg.CACHE_DIR).rglob("*.jpg"))
    source_dir = cfg.CACHE_DIR if use_cache else cfg.DATA_ROOT
    _, all_paths, all_labels = discover_dataset(source_dir)
    _, test_paths, _, test_labels = train_test_split(
        all_paths, all_labels, test_size=cfg.TEST_SIZE, stratify=all_labels, random_state=cfg.SEED
    )
    print(f"Test dataset        : {len(test_paths)} images")

    test_ds = PixelSpaceDataset(test_paths, test_labels, img_size=img_size, is_cached=use_cache)
    # Preload all 150 test tensors into RAM once -> eliminates multiprocessing errors & speeds up evaluation
    preloaded_imgs = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
    preloaded_lbls = torch.tensor([test_ds[i][1] for i in range(len(test_ds))], dtype=torch.long)
    fast_ds = torch.utils.data.TensorDataset(preloaded_imgs, preloaded_lbls)
    test_loader = DataLoader(
        fast_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True
    )

    # 3. Clean baseline accuracy of robust model
    t0 = time.time()
    clean_acc, clean_preds, _ = evaluate_clean(model, test_loader, device, use_amp=cfg.USE_AMP_EVAL)
    print(f"\nRobust Model Clean Test Accuracy (eps = 0): {clean_acc * 100:.2f}%\n")

    # 4. Run FGSM & PGD across 5 budgets
    fgsm_results, pgd_results = [], []

    print("=" * 88)
    print(
        f"{'Budget (eps)':<14} | {'FGSM Acc':>10} | {'FGSM Drop':>10} | {'FGSM ASR':>9} | "
        f"{'PGD Acc':>10} | {'PGD Drop':>10} | {'PGD ASR':>9}"
    )
    print("-" * 88)

    for eps, eps_label in zip(cfg.EPSILONS, cfg.EPS_LABELS):
        fgsm_acc, fgsm_asr = evaluate_attack(model, test_loader, device, "FGSM", eps, eps_label, clean_preds, cfg)
        pgd_acc, pgd_asr = evaluate_attack(model, test_loader, device, "PGD", eps, eps_label, clean_preds, cfg)

        fgsm_drop = clean_acc - fgsm_acc
        pgd_drop = clean_acc - pgd_acc

        fgsm_results.append({"eps": eps, "eps_label": eps_label, "accuracy": fgsm_acc, "drop": fgsm_drop, "asr": fgsm_asr})
        pgd_results.append({"eps": eps, "eps_label": eps_label, "accuracy": pgd_acc, "drop": pgd_drop, "asr": pgd_asr})

        print(
            f"{eps_label:<14} | "
            f"{fgsm_acc*100:9.2f}% | {-fgsm_drop*100:+9.2f}% | {fgsm_asr*100:8.2f}% | "
            f"{pgd_acc*100:9.2f}% | {-pgd_drop*100:+9.2f}% | {pgd_asr*100:8.2f}%"
        )
        torch.cuda.empty_cache()

    print("=" * 88)
    print(f"Evaluation completed in {(time.time() - t0):.1f}s")

    # 5. Load baseline results if available and print Before vs. After comparison table
    baseline_res = None
    if os.path.exists(cfg.BASELINE_JSON_PATH):
        with open(cfg.BASELINE_JSON_PATH, "r") as f:
            baseline_res = json.load(f)

        if baseline_res.get("eps_labels") == cfg.EPS_LABELS:
            print("\n" + "=" * 96)
            print("BEFORE vs. AFTER COMPARISON (STANDARD MODEL vs. TRADES ROBUST MODEL)")
            print("=" * 96)
            print(
                f"{'Budget':<10} | {'Std FGSM':>9} | {'Rob FGSM':>9} | {'FGSM Gain':>10} | "
                f"{'Std PGD':>9} | {'Rob PGD':>9} | {'PGD Gain':>10}"
            )
            print("-" * 96)
            print(
                f"{'Clean (0)':<10} | {baseline_res['clean_accuracy']*100:8.2f}% | {clean_acc*100:8.2f}% | "
                f"{(clean_acc - baseline_res['clean_accuracy'])*100:+9.2f}% | "
                f"{baseline_res['clean_accuracy']*100:8.2f}% | {clean_acc*100:8.2f}% | "
                f"{(clean_acc - baseline_res['clean_accuracy'])*100:+9.2f}%"
            )
            for bf, rf, bp, rp in zip(baseline_res["fgsm"], fgsm_results, baseline_res["pgd"], pgd_results):
                print(
                    f"{rf['eps_label']:<10} | {bf['accuracy']*100:8.2f}% | {rf['accuracy']*100:8.2f}% | "
                    f"{(rf['accuracy'] - bf['accuracy'])*100:+9.2f}% | "
                    f"{bp['accuracy']*100:8.2f}% | {rp['accuracy']*100:8.2f}% | "
                    f"{(rp['accuracy'] - bp['accuracy'])*100:+9.2f}%"
                )
            print("=" * 96)
        else:
            print("[INFO] Skipping Before vs. After comparison because baseline JSON used different epsilons.")
            baseline_res = None

    # 6. Save JSON & plots
    robust_res = {
        "model_name": ckpt["model_name"],
        "checkpoint": cfg.ROBUST_CKPT_PATH,
        "test_samples": int(len(test_paths)),
        "clean_accuracy": float(clean_acc),
        "pgd_steps": cfg.PGD_STEPS,
        "eps_labels": cfg.EPS_LABELS,
        "fgsm": fgsm_results,
        "pgd": pgd_results,
    }
    json_path = os.path.join(cfg.OUT_DIR, "robust_attack_results.json")
    with open(json_path, "w") as f:
        json.dump(robust_res, f, indent=2)
    print(f"Saved numeric results to: {json_path}")

    plot_robust_curves(robust_res, cfg.OUT_DIR, baseline_res=baseline_res)
    save_visual_examples(model, fast_ds, class_names, device, cfg, vis_eps=0.01)


if __name__ == "__main__":
    main()
