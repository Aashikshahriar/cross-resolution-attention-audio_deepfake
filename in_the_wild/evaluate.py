# In-the-Wild test evaluation: confusion matrix, ROC curve, t-SNE embedding plot.
# Expects `model`, `df_test`, `SAVE_DIR`, `DEVICE`, `BATCH_SIZE`, `InTheWildDataset` in scope
# (import from train.py). Requires model.forward(..., return_feats=True) -> (logits, z1, z2, z3).

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from sklearn.manifold import TSNE
from tqdm import tqdm

plt.rcParams.update({"font.size": 14, "font.weight": "bold", "axes.labelweight": "bold"})


def run(model, df_test, InTheWildDataset, SAVE_DIR, DEVICE, BATCH_SIZE):
    model.load_state_dict(torch.load(f"{SAVE_DIR}/best_in_the_wild.pt"))
    model.eval()

    test_loader = DataLoader(InTheWildDataset(df_test), BATCH_SIZE, shuffle=False, num_workers=0)

    y_true, y_score, embeddings = [], [], []
    with torch.no_grad():
        for m1, m2, m3, y in tqdm(test_loader):
            logits, z1, z2, z3 = model(m1, m2, m3, return_feats=True)
            prob = torch.sigmoid(logits)

            Z = torch.stack([z1, z2, z3], dim=1)
            Z, _ = model.module.attn(Z, Z, Z)
            fused = Z.mean(1)
            embeddings.append(fused.cpu())

            y_true.extend(y.numpy())
            y_score.extend(prob.cpu().numpy())

    embeddings = torch.cat(embeddings).numpy()
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    y_pred = (y_score > 0.5).astype(int)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    cm = confusion_matrix(y_true, y_pred)
    print("AUC:", auc)
    print("Confusion Matrix:\n", cm)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5), dpi=600)

    sns.heatmap(cm, annot=True, fmt="d", cmap="RdBu_r", cbar=False, ax=axs[0],
                annot_kws={"size": 16, "weight": "bold"})
    axs[0].set_title("Confusion Matrix", fontweight="bold")
    axs[0].set_xlabel("Predicted"); axs[0].set_ylabel("True")
    axs[0].set_xticklabels(["bonafide", "spoof"], fontweight="bold")
    axs[0].set_yticklabels(["bonafide", "spoof"], fontweight="bold")
    axs[0].tick_params(width=2)

    axs[1].plot(fpr, tpr, linewidth=3, label=f"AUC={auc:.3f}")
    axs[1].plot([0, 1], [0, 1], "--", color="gray")
    axs[1].set_title("ROC Curve", fontweight="bold")
    axs[1].set_xlabel("False Positive Rate"); axs[1].set_ylabel("True Positive Rate")
    axs[1].legend(); axs[1].grid(alpha=0.3); axs[1].tick_params(width=2)

    tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, init="pca", random_state=42)
    Z2 = tsne.fit_transform(embeddings)
    axs[2].scatter(Z2[y_true == 0, 0], Z2[y_true == 0, 1], s=12, alpha=0.7, label="bonafide")
    axs[2].scatter(Z2[y_true == 1, 0], Z2[y_true == 1, 1], s=12, alpha=0.7, label="spoof")
    axs[2].set_title("t-SNE Embedding", fontweight="bold")
    axs[2].legend(); axs[2].set_xticks([]); axs[2].set_yticks([])

    plt.tight_layout()
    plt.savefig("deepfake_test_visualization.png", dpi=600, bbox_inches="tight")
    plt.savefig("deepfake_test_visualization.pdf", dpi=600, bbox_inches="tight")
    plt.show()
