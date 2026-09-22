# ASVspoof LA dev-set evaluation: confusion matrix, ROC curve, t-SNE embedding plot.
# Expects `model`, `dev_loader`, `SAVE_DIR`, `DEVICE`, `compute_eer` from train_la.py in scope.

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, classification_report
from sklearn.manifold import TSNE
from tqdm import tqdm

plt.rcParams.update({
    "font.size": 16, "font.weight": "bold",
    "axes.labelsize": 18, "axes.titlesize": 20, "axes.titleweight": "bold",
    "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.linewidth": 1.8,
})
sns.set_style("whitegrid")


def run(model, dev_loader, SAVE_DIR, DEVICE, compute_eer):
    model.load_state_dict(torch.load(f"{SAVE_DIR}/best_asvspoof2019_LA.pt"))
    model.eval()

    y_true, y_score, embeddings = [], [], []
    with torch.no_grad():
        for m1, m2, m3, y in tqdm(dev_loader, desc="Extracting DEV embeddings"):
            m1, m2, m3 = m1.to(DEVICE), m2.to(DEVICE), m3.to(DEVICE)

            z1 = model.module.enc(m1)
            z2 = model.module.enc(m2)
            z3 = model.module.enc(m3)
            Z = torch.stack([z1, z2, z3], dim=1)
            Z, _ = model.module.attn(Z, Z, Z)
            Z = Z.mean(1)
            logits = model.module.cls(Z).squeeze()

            y_true.extend(y.numpy())
            y_score.extend(torch.sigmoid(logits).cpu().numpy())
            embeddings.append(Z.cpu())

    embeddings = torch.cat(embeddings).numpy()
    y_true = np.array(y_true)
    y_pred = (np.array(y_score) > 0.5).astype(int)

    auc = roc_auc_score(y_true, y_score)
    eer = compute_eer(y_true, y_score)
    print(classification_report(y_true, y_pred, target_names=["bonafide", "spoof"], digits=4))
    print(f"AUC = {auc:.4f} | EER = {eer:.4f}")

    fig = plt.figure(figsize=(20, 6), dpi=400)

    plt.subplot(1, 3, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdBu_r", annot_kws={"size": 18, "weight": "bold"},
                xticklabels=["bonafide", "spoof"], yticklabels=["bonafide", "spoof"],
                cbar=False, linewidths=2)
    plt.title("Confusion Matrix"); plt.xlabel("Predicted Label"); plt.ylabel("True Label")

    plt.subplot(1, 3, 2)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.plot(fpr, tpr, linewidth=3, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=2, color="black", alpha=0.7)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend(fontsize=16, frameon=True); plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, init="pca", random_state=42)
    Z_2d = tsne.fit_transform(embeddings)
    plt.scatter(Z_2d[y_true == 0, 0], Z_2d[y_true == 0, 1], s=25, alpha=0.7, label="bonafide")
    plt.scatter(Z_2d[y_true == 1, 0], Z_2d[y_true == 1, 1], s=25, alpha=0.7, label="spoof")
    plt.title("t-SNE Embedding Space"); plt.legend(fontsize=16, frameon=True)
    plt.xticks([]); plt.yticks([])

    plt.tight_layout()
    plt.savefig("evaluation_asvspoof_la.pdf", dpi=600, bbox_inches="tight")
    plt.savefig("evaluation_asvspoof_la.png", dpi=600, bbox_inches="tight")
    plt.show()
