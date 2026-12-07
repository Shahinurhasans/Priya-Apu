class SimpleGradCAM:
    '''Beginner-friendly Grad-CAM using standard PyTorch forward & backward hooks.'''
    def __init__(self, wrapped_model):
        self.model = wrapped_model
        base = unwrap_base_model(wrapped_model)
        # Hook the last convolutional stage of ConvNeXt
        target_layer = base.stages[-1]
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._save_act)
        self.h2 = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, img_tensor, target_class=None):
        self.model.zero_grad()
        x = img_tensor.unsqueeze(0).to(DEVICE).float().requires_grad_(True)
        logits = self.model(x)
        if target_class is None:
            target_class = int(logits.argmax(1).item())
        score = logits[0, target_class]
        score.backward()

        # Global-average-pool gradients over spatial H, W
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, int(logits.argmax(1).item()), float(F.softmax(logits, dim=1).max().item())

    def close(self):
        self.h1.remove()
        self.h2.remove()


def overlay_cam(img_np, cam_np, alpha=0.45):
    heatmap = plt.cm.jet(cam_np)[:, :, :3]
    blended = np.clip((1.0 - alpha) * img_np + alpha * heatmap, 0.0, 1.0)
    return blended


# Load single-GPU models cleanly for Grad-CAM hooks
def load_single_gpu_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(ckpt["class_names"]))
    base.load_state_dict(ckpt["state_dict"])
    m = NormalizedModel(base, ckpt["mean"], ckpt["std"]).to(DEVICE).eval()
    return m

m_clean = load_single_gpu_model(CLEAN_MODEL_PATH)
m_hier = load_single_gpu_model(HIER_ROBUST_PATH)

cam_clean = SimpleGradCAM(m_clean)
cam_hier = SimpleGradCAM(m_hier)

# --- Visual X-AI Comparison Grid (4 Test Images) ---
xai_ids = [0, 12, 45, 90]
fig, axes = plt.subplots(len(xai_ids), 5, figsize=(19, 3.8 * len(xai_ids)))

for row, idx in enumerate(xai_ids):
    img_t = test_tensor_main[idx]
    lbl_t = torch.tensor([test_labels[idx]], device=DEVICE)
    gt_name = CLASS_NAMES[test_labels[idx]]
    img_np = img_t.permute(1, 2, 0).numpy()

    # Generate PGD(0.01) attack for each model
    adv_c = pgd_linf_attack(m_clean, img_t.unsqueeze(0).to(DEVICE), lbl_t, eps=0.01, steps=10).squeeze(0).cpu()
    adv_h = pgd_linf_attack(m_hier,  img_t.unsqueeze(0).to(DEVICE), lbl_t, eps=0.01, steps=10).squeeze(0).cpu()

    cc_map, cc_p, cc_conf = cam_clean.generate(img_t)
    ca_map, ca_p, ca_conf = cam_clean.generate(adv_c)
    hc_map, hc_p, hc_conf = cam_hier.generate(img_t)
    ha_map, ha_p, ha_conf = cam_hier.generate(adv_h)

    panels = [
        (img_np, f"Original Image\nGT: {gt_name}"),
        (overlay_cam(img_np, cc_map), f"Clean Model (Clean)\n{CLASS_NAMES[cc_p]} ({cc_conf*100:.1f}%)"),
        (overlay_cam(adv_c.permute(1, 2, 0).numpy(), ca_map), f"Clean Model (PGD 0.01)\n{CLASS_NAMES[ca_p]} ({ca_conf*100:.1f}%)"),
        (overlay_cam(img_np, hc_map), f"Ours Robust (Clean)\n{CLASS_NAMES[hc_p]} ({hc_conf*100:.1f}%)"),
        (overlay_cam(adv_h.permute(1, 2, 0).numpy(), ha_map), f"Ours Robust (PGD 0.01)\n{CLASS_NAMES[ha_p]} ({ha_conf*100:.1f}%)"),
    ]
    for col, (arr, ttl) in enumerate(panels):
        axes[row, col].imshow(arr)
        axes[row, col].set_title(ttl, fontsize=9)
        axes[row, col].axis("off")

plt.suptitle("X-AI Grad-CAM Comparison: Clean Model vs. Ours (Hierarchical Robust) Under PGD Attack", fontsize=14, fontweight="bold")
plt.tight_layout()
save_fig("23_xai_gradcam_comparison.png")

# --- Quantitative X-AI Attention Stability Score across 30 Test Images ---
clean_stabilities = []
hier_stabilities = []
sample_30 = np.linspace(0, len(test_labels) - 1, 30, dtype=int)

for idx in tqdm(sample_30, desc="Computing X-AI Attention Stability"):
    img_t = test_tensor_main[idx]
    lbl_t = torch.tensor([test_labels[idx]], device=DEVICE)

    adv_c = pgd_linf_attack(m_clean, img_t.unsqueeze(0).to(DEVICE), lbl_t, eps=0.01, steps=10).squeeze(0).cpu()
    adv_h = pgd_linf_attack(m_hier,  img_t.unsqueeze(0).to(DEVICE), lbl_t, eps=0.01, steps=10).squeeze(0).cpu()

    cc, _, _ = cam_clean.generate(img_t)
    ca, _, _ = cam_clean.generate(adv_c)
    hc, _, _ = cam_hier.generate(img_t)
    ha, _, _ = cam_hier.generate(adv_h)

    cos_c = float(np.dot(cc.ravel(), ca.ravel()) / (np.linalg.norm(cc) * np.linalg.norm(ca) + 1e-8))
    cos_h = float(np.dot(hc.ravel(), ha.ravel()) / (np.linalg.norm(hc) * np.linalg.norm(ha) + 1e-8))
    clean_stabilities.append(cos_c)
    hier_stabilities.append(cos_h)

cam_clean.close()
cam_hier.close()
del m_clean, m_hier
clear_gpu_memory()

print(f"\nMean Grad-CAM Attention Stability (Cosine Similarity Clean vs PGD@0.01):")
print(f"  Clean Initial Model       : {np.mean(clean_stabilities):.4f} (+/- {np.std(clean_stabilities):.4f})")
print(f"  Ours (Hierarchical Robust): {np.mean(hier_stabilities):.4f} (+/- {np.std(hier_stabilities):.4f})")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
means = [np.mean(clean_stabilities), np.mean(hier_stabilities)]
stds = [np.std(clean_stabilities), np.std(hier_stabilities)]
bars = ax.bar(["Clean Initial Model", "Ours (Hierarchical Robust)"], means, yerr=stds, capsize=6, color=["#d62728", "#00a650"], width=0.45)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Grad-CAM Cosine Similarity (Higher = More Stable)")
ax.set_title("X-AI Explanation Stability Under PGD(0.01) Attack (n=30)", fontweight="bold")
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", fontweight="bold", fontsize=11)
plt.tight_layout()
save_fig("24_xai_attention_stability.png")

print("\nALL 17 SECTIONS COMPLETED!")
print("All saved models :", SAVE_DIR)
print("All 300 DPI plots:", FIG_DIR)
print("All CSV/JSON data:", RESULTS_DIR)
