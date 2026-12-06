"""
2-Step Hierarchical Adversarially Robust Training Script (Clean-Preserving)
for Colab / Kaggle (Auto-tunes for A100 / L4 / T4)

How 2-Step Hierarchical Training preserves ~95-97% Clean Accuracy AND strong PGD Robustness:
- STEP 1 (Clean Model / Teacher):
    Loads your existing 98% clean model (/kaggle/working/saved_models/best_model.pth) as a
    frozen Clean Teacher (or trains Step 1 cleanly from scratch if best_model.pth is missing).
- STEP 2A (Hierarchical Early-Layer Robustification - Epochs 1..5):
    Freezes deep semantic layers (stages 2-3 + head) so the 98% clean decision boundary is
    locked in, and trains ONLY the early layers (stem + stages 0-1) against FP16/BF16 PGD
    perturbations to filter out adversarial noise before it reaches deep layers.
- STEP 2B (Full-Network Clean-Anchored Robust Fine-Tuning - Epochs 6..20):
    Unfreezes all layers with gentle differential LRs + Clean Teacher Knowledge Distillation:
      Loss = 0.55*CE(clean, y) + 0.45*CE(adv, y)
             + 1.5*KL(teacher(clean) || student(clean))   <-- anchors 98% clean performance
             + 1.5*KL(student(clean) || student(adv))     <-- enforces adversarial robustness
    Saves /kaggle/working/saved_models/robust_model.pth (drop-in for evaluate_robust_model.py).
"""

import os
import gc
import copy
import json
import time
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps, ImageFile
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score

ImageFile.LOAD_TRUNCATED_IMAGES = True


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
class HierarchicalConfig:
    # Paths (compatible with both Kaggle and Colab /kaggle/working extraction)
    DATA_ROOT = "/kaggle/working/binary"
    CACHE_DIR = "/kaggle/working/cached_images_512"
    SAVE_DIR = "/kaggle/working/saved_models"
    CLEAN_CKPT_PATH = "/kaggle/working/saved_models/best_model.pth"
    ROBUST_CKPT_PATH = "/kaggle/working/saved_models/robust_model.pth"

    # Model
    MODEL_NAME = "convnext_base.fb_in22k_ft_in1k_384"
    FALLBACK_MODEL_NAME = "convnext_base"
    IMG_SIZE = 384
    CACHE_SIZE = 512
    DROP_RATE = 0.25
    DROP_PATH_RATE = 0.2

    # Split
    SEED = 42
    TEST_SIZE = 0.20

    # Step 1 (Only runs if best_model.pth does not exist yet)
    STEP1_EPOCHS = 15
    STEP1_WARMUP_EPOCHS = 2
    STEP1_PATIENCE = 5

    # Step 2 (Hierarchical Robust Fine-Tuning)
    STAGE2A_EPOCHS = 5            # Freeze deep stages 2-3 + head; robustify early stem + stages 0-1
    STAGE2B_EPOCHS = 15           # Unfreeze all with gentle differential LRs + Clean Teacher KD
    STEP2_PATIENCE = 6

    # Batching (auto-tuned per GPU to keep effective batch size = 64)
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 8

    # Clean-Preserving Adversarial Hyperparameters ([0, 1] pixel space)
    STAGE2A_EPS = 0.015           # Focus early-layer denoising around 0.01 - 0.015
    STAGE2B_EPS_MIN = 0.008       # Tighter curriculum than 0.04 so clean accuracy stays ~95%+
    STAGE2B_EPS_MAX = 0.020
    TRAIN_PGD_STEPS = 4
    VAL_PGD_EPS = 0.01
    VAL_PGD_STEPS = 5

    # Clean-Anchored Loss Weights
    CLEAN_CE_WEIGHT = 0.55
    ADV_CE_WEIGHT = 0.45
    TEACHER_KD_WEIGHT = 1.5       # Anchors student's clean predictions to the 98% Clean Teacher
    TRADES_KL_WEIGHT = 1.5        # Enforces prediction stability under adversarial attack
    KD_TEMP = 2.0

    # Learning Rates
    STAGE2A_LR = 1.5e-4           # Early layers only (stem + stages 0-1)
    STAGE2B_EARLY_LR = 5e-5       # Early layers in Stage 2B
    STAGE2B_DEEP_LR = 1.5e-5      # Very gentle LR on deep semantic layers to protect 98% clean acc
    STAGE2B_HEAD_LR = 5e-5
    WEIGHT_DECAY = 1e-2
    MAX_GRAD_NORM = 1.0
    LABEL_SMOOTHING = 0.05

    # Hardware flags (auto-configured)
    USE_BF16 = False
    USE_GRAD_CKPT = False


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def configure_hardware(cfg: HierarchicalConfig):
    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    n_gpus = torch.cuda.device_count()

    if major >= 8 and torch.cuda.is_bf16_supported():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        cfg.USE_BF16 = True
        cfg.USE_GRAD_CKPT = False
        cfg.BATCH_SIZE = 64 if vram_gb >= 35 else (32 if vram_gb >= 20 else 16)
        cfg.GRAD_ACCUM_STEPS = max(1, 64 // cfg.BATCH_SIZE)
        print(f"[Auto-Tune] {gpu_name} ({vram_gb:.1f} GB) -> BF16 + TF32, batch={cfg.BATCH_SIZE} x accum={cfg.GRAD_ACCUM_STEPS}")
    else:
        cfg.USE_BF16 = False
        cfg.USE_GRAD_CKPT = False
        cfg.BATCH_SIZE = 8 if n_gpus == 1 else 16
        cfg.GRAD_ACCUM_STEPS = 64 // cfg.BATCH_SIZE
        print(f"[Auto-Tune] {gpu_name} ({vram_gb:.1f} GB) -> Loss-Scaled FP16 Tensor Cores, batch={cfg.BATCH_SIZE} x accum={cfg.GRAD_ACCUM_STEPS}")


# =============================================================================
# 2. DATASET DISCOVERY & FAST CACHE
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
            [d for d in parent.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name != "__MACOSX"],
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
                files = sorted([f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS])
                for f in files:
                    paths.append(str(f))
                    labels.append(idx)
            return class_names, np.array(paths), np.array(labels)

    raise RuntimeError(f"Could not find 2 class folders under {root_dir}")


def _cache_one(args):
    src, dst, size = args
    if os.path.exists(dst):
        return dst, True
    try:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            scale = size / min(w, h)
            if scale < 1.0:
                img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            img.save(dst, format="JPEG", quality=95)
        return dst, True
    except Exception:
        return None, False


def get_or_build_cache(cfg: HierarchicalConfig):
    if os.path.exists(cfg.CACHE_DIR) and any(Path(cfg.CACHE_DIR).rglob("*.jpg")):
        print(f"[Preprocessing] Reusing 512px image cache: {cfg.CACHE_DIR}")
        return discover_dataset(cfg.CACHE_DIR)

    class_names, raw_paths, raw_labels = discover_dataset(cfg.DATA_ROOT)
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    tasks = [
        (src, os.path.join(cfg.CACHE_DIR, class_names[lbl], f"{idx:05d}_{Path(src).stem}.jpg"), cfg.CACHE_SIZE)
        for idx, (src, lbl) in enumerate(zip(raw_paths, raw_labels))
    ]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        results = list(tqdm(ex.map(_cache_one, tasks), total=len(tasks), desc="Caching images"))
    paths, labels = [], []
    for (dst, ok), lbl in zip(results, raw_labels):
        if ok and dst is not None:
            paths.append(dst)
            labels.append(lbl)
    return class_names, np.array(paths), np.array(labels)


# =============================================================================
# 3. PIXEL-SPACE [0, 1] DATASET (RAM-PRELOADED FOR MAX GPU UTILIZATION)
# =============================================================================
def get_pixel_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1))], p=0.5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03)], p=0.5),
        transforms.ToTensor(),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.08)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])
    return train_tf, test_tf


class PixelBinaryDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, preload_ram: bool = True):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.images_ram = None
        if preload_ram:
            def _load(p):
                with Image.open(p) as img:
                    return img.convert("RGB").copy()
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
                self.images_ram = list(ex.map(_load, image_paths))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = self.images_ram[idx] if self.images_ram is not None else Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


# =============================================================================
# 4. MODEL WRAPPER & HIERARCHICAL PARAMETER GROUPS
# =============================================================================
class NormalizedModel(nn.Module):
    def __init__(self, base_model: nn.Module, mean, std):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.base_model((x - self.mean) / self.std)


def unwrap_base(model: nn.Module) -> nn.Module:
    if isinstance(model, nn.DataParallel):
        model = model.module
    if isinstance(model, NormalizedModel):
        model = model.base_model
    return model


def split_hierarchical_params(model: nn.Module):
    """
    Splits ConvNeXt parameters into 3 hierarchical groups:
      - early_params: stem + stages.0 + stages.1  (low-level texture / noise filtering)
      - deep_params : stages.2 + stages.3 + norm  (high-level semantics -> preserves 98% clean acc)
      - head_params : classifier head
    """
    base = unwrap_base(model)
    early_params, deep_params, head_params = [], [], []
    for name, p in base.named_parameters():
        if name.startswith("head"):
            head_params.append(p)
        elif name.startswith("stem") or name.startswith("stages.0") or name.startswith("stages.1"):
            early_params.append(p)
        else:
            deep_params.append(p)
    return early_params, deep_params, head_params


# =============================================================================
# 5. FAST LOSS-SCALED PGD GENERATOR (TENSOR CORES, ZERO UNDERFLOW)
# =============================================================================
def generate_pgd_adv(model, x_clean, targets, eps: float, steps: int, use_bf16: bool = False):
    if eps <= 0.0:
        return x_clean.detach()

    alpha = eps / max(steps * 0.6, 1.0)
    was_training = model.training
    model.eval()
    saved_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    loss_scale = 1.0 if use_bf16 else 1024.0

    x_orig = x_clean.detach().float()
    x_adv = torch.clamp(x_orig + torch.empty_like(x_orig).uniform_(-eps, eps), 0.0, 1.0)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            logits = model(x_adv)
            loss = F.cross_entropy(logits, targets) * loss_scale

        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x_orig, min=-eps, max=eps)
        x_adv = torch.clamp(x_orig + delta, 0.0, 1.0)

    for p, req in zip(model.parameters(), saved_req):
        p.requires_grad_(req)
    if was_training:
        model.train()

    return x_adv.detach()


# =============================================================================
# 6. STEP 1 (CLEAN TRAINING FALLBACK IF best_model.pth DOES NOT EXIST)
# =============================================================================
def ensure_clean_teacher(cfg: HierarchicalConfig, train_loader, val_loader, class_names, class_weights, device):
    if os.path.exists(cfg.CLEAN_CKPT_PATH):
        ckpt = torch.load(cfg.CLEAN_CKPT_PATH, map_location="cpu", weights_only=False)
        print(f"\n[STEP 1] Found existing Clean Teacher: {cfg.CLEAN_CKPT_PATH} "
              f"(Epoch {ckpt['epoch']}, Clean Acc: {ckpt['tta_acc']*100:.2f}%) -> Skipping Step 1!")
        return ckpt

    print("\n" + "=" * 90)
    print("STEP 1: TRAINING CLEAN TEACHER MODEL (TARGET ~98% CLEAN ACCURACY)")
    print("=" * 90)
    base = timm.create_model(
        cfg.MODEL_NAME, pretrained=True, num_classes=len(class_names),
        drop_rate=cfg.DROP_RATE, drop_path_rate=cfg.DROP_PATH_RATE
    )
    data_cfg = timm.data.resolve_model_data_config(base)
    mean, std = data_cfg["mean"], data_cfg["std"]
    model = NormalizedModel(base, mean, std).to(device, memory_format=torch.channels_last)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    amp_dtype = torch.bfloat16 if cfg.USE_BF16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not cfg.USE_BF16)

    early_p, deep_p, head_p = split_hierarchical_params(model)
    for p in early_p + deep_p:
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(head_p, lr=1e-3, weight_decay=cfg.WEIGHT_DECAY, fused=torch.cuda.is_available())
    scheduler = None

    best_acc = -1.0
    best_ckpt = None
    no_imp = 0

    for ep in range(1, cfg.STEP1_EPOCHS + 1):
        if ep == cfg.STEP1_WARMUP_EPOCHS + 1:
            for p in early_p + deep_p:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                [{"params": early_p + deep_p, "lr": 3e-5}, {"params": head_p, "lr": 3e-4}],
                weight_decay=cfg.WEIGHT_DECAY, fused=torch.cuda.is_available()
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.STEP1_EPOCHS - cfg.STEP1_WARMUP_EPOCHS, eta_min=1e-6)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, (imgs, tgts) in enumerate(tqdm(train_loader, desc=f"Step1 Ep {ep:02d}/{cfg.STEP1_EPOCHS}", leave=False), 1):
            imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last)
            tgts = tgts.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                loss = ce(model(imgs), tgts) / cfg.GRAD_ACCUM_STEPS
            if cfg.USE_BF16:
                loss.backward()
                if step % cfg.GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            else:
                scaler.scale(loss).backward()
                if step % cfg.GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

        if scheduler:
            scheduler.step()

        model.eval()
        preds, tgts_all = [], []
        with torch.no_grad():
            for imgs, tgts in val_loader:
                imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                    p = 0.5 * (F.softmax(model(imgs), dim=1) + F.softmax(model(torch.flip(imgs, dims=[3])), dim=1))
                preds.append(p.argmax(1).cpu().numpy())
                tgts_all.append(tgts.numpy())
        acc = accuracy_score(np.concatenate(tgts_all), np.concatenate(preds))
        tag = ""
        if acc > best_acc:
            best_acc = acc
            no_imp = 0
            tag = " [BEST SAVED]"
            best_ckpt = {
                "epoch": ep, "model_name": cfg.MODEL_NAME, "img_size": cfg.IMG_SIZE,
                "class_names": class_names, "mean": mean, "std": std,
                "test_acc": float(acc), "tta_acc": float(acc),
                "state_dict": copy.deepcopy(unwrap_base(model).state_dict()),
            }
            torch.save(best_ckpt, cfg.CLEAN_CKPT_PATH)
        elif ep > cfg.STEP1_WARMUP_EPOCHS:
            no_imp += 1
        print(f"Step 1 | Ep {ep:02d}/{cfg.STEP1_EPOCHS} | Clean TTA Acc: {acc*100:.2f}%{tag}")
        if ep > cfg.STEP1_WARMUP_EPOCHS and no_imp >= cfg.STEP1_PATIENCE:
            break

    del model, optimizer, scaler
    torch.cuda.empty_cache()
    return best_ckpt


# =============================================================================
# 7. STEP 2 (HIERARCHICAL CLEAN-ANCHORED ROBUST TRAINING & EVALUATION)
# =============================================================================
def train_one_epoch_hierarchical(
    student, teacher, loader, optimizer, scaler, ce_criterion, device, cfg, epoch, total_epochs, stage_name, eps_min, eps_max
):
    student.train()
    teacher.eval()
    optimizer.zero_grad(set_to_none=True)

    amp_dtype = torch.bfloat16 if cfg.USE_BF16 else torch.float16
    loss_sum, cln_ok, adv_ok, total = 0.0, 0, 0, 0

    pbar = tqdm(enumerate(loader, 1), total=len(loader), desc=f"{stage_name} Ep {epoch:02d}/{total_epochs}", leave=False)
    for step, (images, targets) in pbar:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        batch_eps = random.uniform(eps_min, eps_max) if eps_max > eps_min else eps_min
        x_adv = generate_pgd_adv(student, images, targets, eps=batch_eps, steps=cfg.TRAIN_PGD_STEPS, use_bf16=cfg.USE_BF16)

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            teacher_logits = teacher(images)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            logits_clean = student(images)
            logits_adv = student(x_adv)

            loss_clean = ce_criterion(logits_clean, targets)
            loss_adv = ce_criterion(logits_adv, targets)

            # Anchor clean predictions to the 98% Clean Teacher
            T = cfg.KD_TEMP
            loss_kd = F.kl_div(
                F.log_softmax(logits_clean / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
                reduction="batchmean",
            ) * (T * T)

            # Enforce adversarial consistency between clean and attacked outputs
            loss_trades = F.kl_div(
                F.log_softmax(logits_adv, dim=1),
                F.softmax(logits_clean.detach(), dim=1),
                reduction="batchmean",
            )

            total_loss = (
                cfg.CLEAN_CE_WEIGHT * loss_clean
                + cfg.ADV_CE_WEIGHT * loss_adv
                + cfg.TEACHER_KD_WEIGHT * loss_kd
                + cfg.TRADES_KL_WEIGHT * loss_trades
            )
            scaled_loss = total_loss / cfg.GRAD_ACCUM_STEPS

        if cfg.USE_BF16:
            scaled_loss.backward()
            if step % cfg.GRAD_ACCUM_STEPS == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        else:
            scaler.scale(scaled_loss).backward()
            if step % cfg.GRAD_ACCUM_STEPS == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        bs = images.size(0)
        loss_sum += total_loss.item() * bs
        cln_ok += (logits_clean.argmax(1) == targets).sum().item()
        adv_ok += (logits_adv.argmax(1) == targets).sum().item()
        total += bs
        pbar.set_postfix(loss=f"{loss_sum/total:.3f}", cln=f"{100*cln_ok/total:.1f}%", adv=f"{100*adv_ok/total:.1f}%")

    return loss_sum / total, cln_ok / total, adv_ok / total


def evaluate_clean_and_pgd(model, loader, device, cfg, epoch, total_epochs):
    model.eval()
    amp_dtype = torch.bfloat16 if cfg.USE_BF16 else torch.float16
    all_t, all_p, all_pgd = [], [], []

    for images, targets in tqdm(loader, desc=f"Val Ep {epoch:02d}/{total_epochs} [Cln+PGD]", leave=False):
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            probs = F.softmax(model(images), dim=1)

        x_adv = generate_pgd_adv(model, images, targets, eps=cfg.VAL_PGD_EPS, steps=cfg.VAL_PGD_STEPS, use_bf16=cfg.USE_BF16)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
            pgd_preds = model(x_adv).argmax(1)

        all_t.append(targets.cpu().numpy())
        all_p.append(probs.cpu().numpy())
        all_pgd.append(pgd_preds.cpu().numpy())

    all_t = np.concatenate(all_t)
    all_p = np.concatenate(all_p)
    all_pgd = np.concatenate(all_pgd)
    return float(accuracy_score(all_t, all_p.argmax(1))), float(accuracy_score(all_t, all_pgd)), all_t, all_p


# =============================================================================
# 8. MAIN PIPELINE
# =============================================================================
def main():
    cfg = HierarchicalConfig()
    seed_everything(cfg.SEED)
    os.makedirs(cfg.SAVE_DIR, exist_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_hardware(cfg)

    class_names, all_paths, all_labels = get_or_build_cache(cfg)
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        all_paths, all_labels, test_size=cfg.TEST_SIZE, stratify=all_labels, random_state=cfg.SEED
    )

    train_tf, test_tf = get_pixel_transforms(cfg.IMG_SIZE)
    train_ds = PixelBinaryDataset(train_paths, train_labels, transform=train_tf, preload_ram=True)
    test_ds = PixelBinaryDataset(test_paths, test_labels, transform=test_tf, preload_ram=False)
    val_imgs = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
    val_lbls = torch.tensor([test_ds[i][1] for i in range(len(test_ds))], dtype=torch.long)
    fast_val_ds = torch.utils.data.TensorDataset(val_imgs, val_lbls)

    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(fast_val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    class_counts = np.bincount(train_labels)
    class_weights = torch.tensor(len(train_labels) / (len(class_counts) * class_counts), dtype=torch.float32, device=device)

    # ---- STEP 1: Clean Teacher ----
    clean_ckpt = ensure_clean_teacher(cfg, train_loader, val_loader, class_names, class_weights, device)
    model_name = clean_ckpt["model_name"]
    mean, std = clean_ckpt["mean"], clean_ckpt["std"]

    # Build frozen Clean Teacher + trainable Student (initialized from 98% Clean Teacher)
    teacher_base = timm.create_model(model_name, pretrained=False, num_classes=len(class_names))
    teacher_base.load_state_dict(clean_ckpt["state_dict"])
    teacher = NormalizedModel(teacher_base, mean, std).to(device, memory_format=torch.channels_last).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student_base = timm.create_model(
        model_name, pretrained=False, num_classes=len(class_names),
        drop_rate=cfg.DROP_RATE, drop_path_rate=cfg.DROP_PATH_RATE
    )
    student_base.load_state_dict(clean_ckpt["state_dict"])
    student = NormalizedModel(student_base, mean, std).to(device, memory_format=torch.channels_last)

    if torch.cuda.device_count() > 1:
        teacher = nn.DataParallel(teacher)
        student = nn.DataParallel(student)

    ce_crit = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=not cfg.USE_BF16)
    early_p, deep_p, head_p = split_hierarchical_params(student)

    total_epochs = cfg.STAGE2A_EPOCHS + cfg.STAGE2B_EPOCHS
    best_score, best_cln, best_pgd, best_ep = -1.0, 0.0, 0.0, 0
    best_t, best_p = None, None
    no_imp = 0
    t0 = time.time()

    # ---- STAGE 2A: Freeze deep semantic layers, robustify early layers ----
    print("\n" + "=" * 95)
    print(f"STEP 2A (Epochs 1-{cfg.STAGE2A_EPOCHS}): Freeze Deep Layers (stages 2-3 + head), Robustify Early Layers (stem + stages 0-1)")
    print("=" * 95)
    for p in early_p:
        p.requires_grad_(True)
    for p in deep_p + head_p:
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(early_p, lr=cfg.STAGE2A_LR, weight_decay=cfg.WEIGHT_DECAY, fused=torch.cuda.is_available())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.STAGE2A_EPOCHS, eta_min=2e-5)

    for ep in range(1, total_epochs + 1):
        ep_t = time.time()

        # Transition to Stage 2B
        if ep == cfg.STAGE2A_EPOCHS + 1:
            print("\n" + "=" * 95)
            print(f"STEP 2B (Epochs {ep}-{total_epochs}): Unfreeze Full Network with Gentle Differential LRs + Clean Teacher KD")
            print("=" * 95)
            for p in deep_p + head_p:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                [
                    {"params": early_p, "lr": cfg.STAGE2B_EARLY_LR},
                    {"params": deep_p, "lr": cfg.STAGE2B_DEEP_LR},
                    {"params": head_p, "lr": cfg.STAGE2B_HEAD_LR},
                ],
                weight_decay=cfg.WEIGHT_DECAY,
                fused=torch.cuda.is_available(),
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.STAGE2B_EPOCHS, eta_min=1e-6)
            no_imp = 0  # Reset early stopping counter for Stage 2B

        if ep <= cfg.STAGE2A_EPOCHS:
            stage = "Stage2A"
            e_min, e_max = cfg.STAGE2A_EPS, cfg.STAGE2A_EPS
        else:
            stage = "Stage2B"
            e_min, e_max = cfg.STAGE2B_EPS_MIN, cfg.STAGE2B_EPS_MAX

        tr_loss, tr_cln, tr_adv = train_one_epoch_hierarchical(
            student, teacher, train_loader, optimizer, scaler, ce_crit,
            device, cfg, ep, total_epochs, stage, e_min, e_max
        )
        val_cln, val_pgd, vt, vp = evaluate_clean_and_pgd(student, val_loader, device, cfg, ep, total_epochs)
        scheduler.step()

        # Clean-preserving robust score (55% Clean + 45% PGD@0.01)
        score = 0.55 * val_cln + 0.45 * val_pgd
        status = ""
        if score > best_score + 1e-5:
            best_score, best_cln, best_pgd, best_ep = score, val_cln, val_pgd, ep
            best_t, best_p = vt, vp
            no_imp = 0
            status = " [BEST SAVED]"
            torch.save(
                {
                    "epoch": ep,
                    "model_name": model_name,
                    "img_size": cfg.IMG_SIZE,
                    "class_names": class_names,
                    "mean": mean,
                    "std": std,
                    "test_acc": float(val_cln),
                    "tta_acc": float(val_cln),
                    "val_pgd_001_acc": float(val_pgd),
                    "trades_eps": float(cfg.STAGE2B_EPS_MAX),
                    "state_dict": unwrap_base(student).state_dict(),
                },
                cfg.ROBUST_CKPT_PATH,
            )
        elif ep > cfg.STAGE2A_EPOCHS:
            no_imp += 1
            status = f" (EarlyStop {no_imp}/{cfg.STEP2_PATIENCE})"

        print(
            f"{stage} | Ep {ep:02d}/{total_epochs} | Loss: {tr_loss:.4f} | "
            f"Train Cln/Adv: {tr_cln*100:5.1f}%/{tr_adv*100:5.1f}% | "
            f"Test Cln: {val_cln*100:6.2f}% | Test PGD(0.01): {val_pgd*100:6.2f}% | "
            f"{time.time()-ep_t:.1f}s{status}"
        )
        torch.cuda.empty_cache()

        if ep > cfg.STAGE2A_EPOCHS and no_imp >= cfg.STEP2_PATIENCE:
            print(f"\n--> Early stopping triggered at epoch {ep} (patience={cfg.STEP2_PATIENCE}).")
            break

    # ---- Final Summary ----
    best_preds = best_p.argmax(1)
    f1 = f1_score(best_t, best_preds, average="weighted")
    auc = roc_auc_score(best_t, best_p[:, 1])
    cm = confusion_matrix(best_t, best_preds)
    mins = round((time.time() - t0) / 60.0, 2)

    print("\n" + "=" * 95)
    print("2-STEP HIERARCHICAL ROBUST TRAINING COMPLETE")
    print("=" * 95)
    print(f"  Best Epoch                    : {best_ep}")
    print(f"  Clean Test Accuracy (20%)     : {best_cln*100:.2f}%")
    print(f"  Test PGD-5 Accuracy (eps=0.01): {best_pgd*100:.2f}%")
    print(f"  Clean Test F1 / ROC-AUC       : {f1*100:.2f}% / {auc:.4f}")
    print(f"  Total Training Time           : {mins:.2f} min")
    print("\nClassification Report:")
    print(classification_report(best_t, best_preds, target_names=class_names, digits=4))
    print("Confusion Matrix:\n", cm)
    print(f"\nSaved robust model: {cfg.ROBUST_CKPT_PATH}")
    print("=" * 95)


if __name__ == "__main__":
    main()
