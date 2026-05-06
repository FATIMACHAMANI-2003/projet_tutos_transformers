import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

from dataset import load_ahtd_labels, AHTDVocabulary, AHTDDataset
from model import PseudoWordTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Train.csv")
IMG_DIR = os.path.join(BASE_DIR, "Train_preprocessed")
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

def evaluate_and_plot():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Initialisation pour l'évaluation...")

    # 1. Chargement des données
    data_dict = load_ahtd_labels(CSV_PATH)
    vocab = AHTDVocabulary()
    vocab.build_from_data(data_dict.values())

    # 2. Re-créer le sous-ensemble de validation (20%)
    # On utilise un seed fixe pour retomber sur le même split que train.py
    full_dataset = AHTDDataset(data_dict, IMG_DIR, vocab, max_label_len=80)
    generator = torch.Generator().manual_seed(42) # Seed fixe !
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    # Prendre 5 images au hasard pour la visualisation
    sample_loader = DataLoader(val_dataset, batch_size=5, shuffle=True)
    imgs, labels = next(iter(sample_loader))
    imgs = imgs.to(device)
    labels = labels.to(device)

    # 3. Chargement du modèle
    vocab_size = len(vocab.token2idx)
    model = PseudoWordTransformer(vocab_size=vocab_size, d_model=256).to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print("Fichier best_model.pth introuvable. Exécution avec un modèle non-entraîné.")
    model.eval()

    # 4. Prédiction et calcul des scores
    print("Génération des prédictions sur les échantillons...")
    with torch.no_grad():
        # Inférer séquence avec Decoder Input (Teacher Forcing pour simplifier le calcul du score)
        # Dans un vrai système de prod on utiliserait Greedy Decoding comme dans dashboard.py
        decoder_input = labels[:, :-1]
        target_labels = labels[:, 1:]
        
        predictions = model(imgs, decoder_input)
        
        # Obtenir les index prédits et leur probabilité (Softmax)
        probs = F.softmax(predictions, dim=-1)
        max_probs, preds = torch.max(probs, dim=-1)

    # 5. Visualisation Graphique (Matplotlib)
    fig, axes = plt.subplots(5, 1, figsize=(10, 15))
    fig.subplots_adjust(hspace=0.6)

    for i in range(5):
        # Image
        img_np = imgs[i].cpu().squeeze().numpy()
        axes[i].imshow(img_np, cmap="gray")
        axes[i].axis('off')
        
        # Récupération des tokens
        true_indices = target_labels[i].cpu().tolist()
        pred_indices = preds[i].cpu().tolist()
        
        # Nettoyage des PAD_TOKENS pour un affichage propre
        true_text = " ".join(vocab.decode(true_indices))
        pred_text = " ".join(vocab.decode(pred_indices))
        
        # Calcul de la confiance moyenne (score de prédiction)
        # On ignore la confiance sur les zones de Padding
        pad_idx = vocab.token2idx[vocab.PAD_TOKEN]
        valid_positions = (target_labels[i] != pad_idx)
        if valid_positions.sum() > 0:
            avg_confidence = max_probs[i][valid_positions].mean().item() * 100
        else:
            avg_confidence = 0.0

        title = f"VRAI : {true_text}\nPRÉDIT : {pred_text}\nCONFIRMATION DE L'IA : {avg_confidence:.1f}%"
        
        # Si la prédiction est parfaite (même sans padding), on l'affiche en vert, sinon en rouge
        if true_text == pred_text:
            color = "green"
        else:
            color = "red"
            
        axes[i].set_title(title, color=color, fontsize=10, loc='left')

    plt.suptitle("Évaluation Visuelle du Modèle (Projet 2)", fontsize=16, fontweight='bold')
    # Sauvegarde de l'image
    output_path = os.path.join(BASE_DIR, "evaluation_results.png")
    plt.savefig(output_path, bbox_inches='tight')
    print(f"✅ Image d'évaluation générée avec succès : {output_path}")

if __name__ == "__main__":
    evaluate_and_plot()
