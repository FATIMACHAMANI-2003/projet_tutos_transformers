import os
import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. GESTION DU VOCABULAIRE
# ==========================================
class AHTDVocabulary:
    """
    Gère le vocabulaire pour les codes phonétiques du dataset AHTD.
    """
    PAD_TOKEN = "<PAD>"
    SOS_TOKEN = "<SOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"

    def __init__(self):
        self.token2idx = {}
        self.idx2token = {}
        self._build_base_vocab()

    def _build_base_vocab(self):
        special_tokens = [
            self.PAD_TOKEN, self.SOS_TOKEN,
            self.EOS_TOKEN, self.UNK_TOKEN
        ]
        for idx, token in enumerate(special_tokens):
            self.token2idx[token] = idx
            self.idx2token[idx] = token

    def build_from_data(self, all_tokens_lists):
        """Construit le vocabulaire à partir de la liste complète des tokens."""
        unique_tokens = set()
        for tokens in all_tokens_lists:
            unique_tokens.update(tokens)
        
        current_max = max(self.idx2token.keys()) + 1
        # Trier pour avoir un vocabulaire déterministe
        for token in sorted(unique_tokens):
            if token not in self.token2idx:
                self.token2idx[token] = current_max
                self.idx2token[current_max] = token
                current_max += 1
                
        print(f"Taille totale du vocabulaire : {len(self.token2idx)} tokens.")

    def encode(self, tokens_list, max_length=None):
        """Liste de tokens → Liste d'entiers avec SOS et EOS."""
        indices = [self.token2idx[self.SOS_TOKEN]]
        for token in tokens_list:
            indices.append(self.token2idx.get(token, self.token2idx[self.UNK_TOKEN]))
        indices.append(self.token2idx[self.EOS_TOKEN])

        if max_length:
            if len(indices) < max_length:
                indices += [self.token2idx[self.PAD_TOKEN]] * (max_length - len(indices))
            else:
                indices = indices[:max_length]
                # S'assurer que le dernier token est bien EOS si on a tronqué
                indices[-1] = self.token2idx[self.EOS_TOKEN]

        return indices

    def decode(self, indices):
        """Liste d'entiers → Liste de tokens (en ignorant PAD, SOS, EOS)."""
        skip = {self.token2idx[t] for t in [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN]}
        tokens = [self.idx2token.get(idx, self.UNK_TOKEN) for idx in indices if idx not in skip]
        return tokens


# ==========================================
# 2. LECTURE DES LABELS (CSV)
# ==========================================
def load_ahtd_labels(csv_path):
    """
    Lit le fichier CSV et retourne un dictionnaire {filename: [tokens]}.
    """
    data_dict = {}
    
    # Lire le fichier manuellement ou via pandas (pandas est robuste)
    # Le fichier a une première ligne "0,1,2,3..." que l'on ignore en skiprows=1
    # Mais par sécurité on lit tout en ignorant les entêtes
    df = pd.read_csv(csv_path, header=None, skiprows=1, dtype=str)
    
    for index, row in df.iterrows():
        # La colonne 0 contient le nom de l'image
        raw_filename = str(row[0])
        if pd.isna(raw_filename) or raw_filename.strip() == "":
            continue
            
        # Remplacer .tif par .png pour matcher avec notre dossier preprocessed
        filename = raw_filename.replace(".tif", ".png").replace(".jpg", ".png")
        
        # Le reste des colonnes (1 à fin) contient les tokens
        tokens = []
        for val in row[1:]:
            if pd.notna(val) and str(val).strip() not in ["", ";"]:
                tokens.append(str(val).strip())
                
        data_dict[filename] = tokens
        
    return data_dict


# ==========================================
# 3. PYTORCH DATASET
# ==========================================
class AHTDDataset(Dataset):
    """
    Dataset PyTorch pour l'entraînement du Transformer.
    """
    def __init__(self, data_dict, img_dir, vocab, max_label_len=100):
        # Ne garder que les éléments dont l'image existe physiquement
        self.img_dir = img_dir
        self.vocab = vocab
        self.max_label_len = max_label_len
        
        self.valid_data = []
        missing = 0
        for filename, tokens in data_dict.items():
            if os.path.exists(os.path.join(self.img_dir, filename)):
                self.valid_data.append((filename, tokens))
            else:
                missing += 1
                
        print(f"Dataset initialisé : {len(self.valid_data)} images valides trouvées.")
        if missing > 0:
            print(f"Attention : {missing} images mentionnées dans le CSV sont introuvables dans {img_dir}.")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        filename, tokens = self.valid_data[idx]
        img_path = os.path.join(self.img_dir, filename)
        
        # 1. Chargement de l'image prétraitée (qui est déjà à 64x512)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # 2. Normalisation [0, 1]
        img_float = img.astype(np.float32) / 255.0
        
        # 3. Conversion en Tenseur PyTorch (ajout de la dimension Channel : C, H, W)
        img_tensor = torch.from_numpy(img_float).unsqueeze(0)
        
        # 4. Encodage des labels
        encoded_tokens = self.vocab.encode(tokens, max_length=self.max_label_len)
        label_tensor = torch.tensor(encoded_tokens, dtype=torch.long)
        
        return img_tensor, label_tensor


# ==========================================
# TEST RAPIDE
# ==========================================
if __name__ == "__main__":
    print("--- Démarrage du Test ---")
    base_dir = r"c:\Users\hp\Downloads\Projet_Tutos_Transformers"
    csv_path = os.path.join(base_dir, "Train.csv")
    img_dir = os.path.join(base_dir, "Train_preprocessed")
    
    # 1. Charger les labels
    data_dict = load_ahtd_labels(csv_path)
    print(f"Chargé {len(data_dict)} entrées depuis le CSV.")
    
    # 2. Construire le vocabulaire
    vocab = AHTDVocabulary()
    vocab.build_from_data(data_dict.values())
    
    # 3. Créer le Dataset
    dataset = AHTDDataset(data_dict, img_dir, vocab, max_label_len=80)
    
    # 4. Tester un exemple
    if len(dataset) > 0:
        img_t, lbl_t = dataset[0]
        filename, raw_tokens = dataset.valid_data[0]
        
        print("\n--- Test sur la première image ---")
        print(f"Fichier  : {filename}")
        print(f"Tokens originaux : {raw_tokens}")
        print(f"Tenseur Image : {img_t.shape} | Type: {img_t.dtype} | Min: {img_t.min():.2f} | Max: {img_t.max():.2f}")
        print(f"Tenseur Label : {lbl_t.shape} | Valeurs: {lbl_t[:20]}...")
        
        # Test du décodage
        decoded = vocab.decode(lbl_t.tolist())
        print(f"Tokens décodés   : {decoded}")
