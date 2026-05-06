import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import time

# Importations de nos fichiers locaux
from dataset import load_ahtd_labels, AHTDVocabulary, AHTDDataset
from model import PseudoWordTransformer

# ==========================================
# CONFIGURATION GÉNÉRALE
# ==========================================
BASE_DIR = r"c:\Users\hp\Downloads\Projet_Tutos_Transformers"
CSV_PATH = os.path.join(BASE_DIR, "Train.csv")
IMG_DIR = os.path.join(BASE_DIR, "Train_preprocessed")

BATCH_SIZE = 16          # Nombre d'images traitées en même temps (ajuster selon votre RAM)
EPOCHS = 10              # Nombre de cycles d'apprentissage
LEARNING_RATE = 1e-4     # Vitesse d'apprentissage
MAX_LABEL_LEN = 80       # Longueur maximale d'une séquence (fixé lors de l'étape 3)

# ==========================================
# FONCTION DE CALCUL DE PRÉCISION
# ==========================================
def calculate_accuracy(predictions, targets, pad_idx):
    """
    Calcule la précision (accuracy) en ignorant les tokens de remplissage (PAD).
    predictions : [Batch, SeqLen, VocabSize]
    targets     : [Batch, SeqLen]
    """
    # Prendre l'indice avec le plus haut score
    preds = torch.argmax(predictions, dim=2)
    
    # Créer un masque pour ignorer le PAD_TOKEN
    mask = (targets != pad_idx)
    
    # Comparer les prédictions et les cibles uniquement où le masque est Vrai
    correct = (preds == targets) & mask
    
    # Calcul du pourcentage
    accuracy = correct.sum().float() / mask.sum().float()
    return accuracy.item() * 100

# ==========================================
# BOUCLE PRINCIPALE D'ENTRAÎNEMENT
# ==========================================
def main():
    print("--- Préparation de l'entraînement ---")
    
    # 1. Configuration de la machine (GPU ou CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil utilisé : {device}")

    # 2. Chargement des données et création du vocabulaire
    data_dict = load_ahtd_labels(CSV_PATH)
    vocab = AHTDVocabulary()
    vocab.build_from_data(data_dict.values())
    
    # 3. Création du Dataset global
    full_dataset = AHTDDataset(data_dict, IMG_DIR, vocab, max_label_len=MAX_LABEL_LEN)
    
    # 4. Séparation Train (80%) / Validation (20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"Images pour l'entraînement : {len(train_dataset)}")
    print(f"Images pour la validation  : {len(val_dataset)}")
    
    # 5. Création des DataLoaders
    # pin_memory accélère le transfert RAM -> GPU
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    # 6. Initialisation du Modèle
    vocab_size = len(vocab.token2idx)
    model = PseudoWordTransformer(vocab_size=vocab_size, d_model=256).to(device)
    
    # 7. Optimiseur et Fonction de Perte (Loss)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # On ignore le PAD_TOKEN dans le calcul de l'erreur pour ne pas fausser le score
    pad_idx = vocab.token2idx[vocab.PAD_TOKEN]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # 8. Lancement des Époques
    best_val_loss = float('inf')
    
    print("\n--- Début de l'entraînement ---")
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # --- MODE ENTRAÎNEMENT ---
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad() # Remise à zéro des gradients
            
            # Technique de Teacher Forcing :
            # Entrée du décodeur : on donne tout sauf le dernier token
            # Cible attendue     : on s'attend à tout sauf le premier token (SOS)
            decoder_input = labels[:, :-1]
            target_labels = labels[:, 1:]
            
            # Forward pass
            predictions = model(imgs, decoder_input) # [Batch, SeqLen-1, VocabSize]
            
            # Calcul de l'erreur (Loss)
            # PyTorch attend [Batch * SeqLen, VocabSize] pour CrossEntropy
            pred_dim = predictions.view(-1, vocab_size)
            target_dim = target_labels.contiguous().view(-1)
            
            loss = criterion(pred_dim, target_dim)
            
            # Calcul de la précision
            acc = calculate_accuracy(predictions, target_labels, pad_idx)
            
            # Backward pass (Ajustement des poids)
            loss.backward()
            
            # Protection contre l'explosion des gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_acc += acc
            
            # Affichage en temps réel tous les 50 batchs
            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Batch [{batch_idx+1}/{len(train_loader)}] | "
                      f"Train Loss: {loss.item():.4f} | Train Acc: {acc:.2f}%")
                
        # Moyennes de l'époque
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = train_acc / len(train_loader)
        
        # --- MODE VALIDATION ---
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        
        with torch.no_grad(): # Pas de calcul de gradients ici (on ne fait qu'évaluer)
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                
                decoder_input = labels[:, :-1]
                target_labels = labels[:, 1:]
                
                predictions = model(imgs, decoder_input)
                
                pred_dim = predictions.view(-1, vocab_size)
                target_dim = target_labels.contiguous().view(-1)
                
                loss = criterion(pred_dim, target_dim)
                acc = calculate_accuracy(predictions, target_labels, pad_idx)
                
                val_loss += loss.item()
                val_acc += acc
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_acc = val_acc / len(val_loader)
        
        # --- RÉSULTATS DE L'ÉPOQUE ---
        epoch_mins, epoch_secs = divmod(time.time() - start_time, 60)
        print(f"\n=> FIN EPOCH {epoch+1} | Durée: {int(epoch_mins)}m {int(epoch_secs)}s")
        print(f"   STATISTIQUES | Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.2f}%")
        print(f"                | Val Loss:   {avg_val_loss:.4f} | Val Acc:   {avg_val_acc:.2f}%")
        
        # --- SAUVEGARDE ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(BASE_DIR, "best_model.pth"))
            print("   [!] Nouveau record ! Modèle sauvegardé sous 'best_model.pth'\n")
        else:
            print("\n")

if __name__ == "__main__":
    main()
