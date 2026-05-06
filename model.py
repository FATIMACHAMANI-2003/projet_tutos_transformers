import torch
import torch.nn as nn
import math

# ==========================================
# 1. ENCODEUR CNN (La Vision) - Étape 4
# ==========================================
class CNNEncoder(nn.Module):
    """
    Réseau de neurones convolutif (CNN) de type VGG adapté pour l'OCR.
    Il prend une image (1, 64, 512) et retourne une séquence de caractéristiques.
    """
    def __init__(self, cnn_out_dim=256):
        super(CNNEncoder, self).__init__()
        
        # Architecture inspirée de VGG/CRNN
        self.cnn = nn.Sequential(
            # Bloc 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # Sortie : (64, 32, 256)
            
            # Bloc 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # Sortie : (128, 16, 128)
            
            # Bloc 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # Pooling asymétrique (hauteur=2, largeur=1)
            # On veut garder de la largeur pour la séquence temporelle
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)), # Sortie : (256, 8, 128)
            
            # Bloc 4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)), # Sortie : (256, 4, 128)
            
            # Bloc 5
            nn.Conv2d(256, cnn_out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(cnn_out_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1))  # Sortie : (cnn_out_dim, 1, 128)
        )

    def forward(self, x):
        # x est de taille [Batch, 1, 64, 512]
        features = self.cnn(x) # -> [Batch, cnn_out_dim, 1, Seq_Length]
        
        # On supprime la dimension de hauteur (qui est à 1)
        # Et on permute pour que la Séquence (Largeur) soit au milieu : [Batch, Seq_Length, Features]
        b, c, h, w = features.size()
        features = features.squeeze(2)      # -> [Batch, cnn_out_dim, Seq_Length]
        features = features.permute(0, 2, 1) # -> [Batch, Seq_Length, cnn_out_dim]
        
        return features

# ==========================================
# 2. ENCODAGE DE POSITION
# ==========================================
class PositionalEncoding(nn.Module):
    """
    Ajoute l'information de position aux séquences pour le Transformer.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # Création de la matrice d'encodage [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # -> [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x est de taille [Batch, Seq_Length, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return x

# ==========================================
# 3. TRANSFORMER DECODER (Le Cerveau) - Étape 5
# ==========================================
class PseudoWordTransformer(nn.Module):
    """
    L'architecture finale (CNN + Transformer) spécifique pour la 
    Reconnaissance de pseudo-mots et ligatures arabes.
    """
    def __init__(self, vocab_size, d_model=256, nhead=8, num_decoder_layers=4, dim_feedforward=1024, dropout=0.1):
        super(PseudoWordTransformer, self).__init__()
        
        # 1. Extracteur Visuel (CNN)
        self.cnn_encoder = CNNEncoder(cnn_out_dim=d_model)
        
        # 2. Encodages (Mots et Positions)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Le Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True # Pour accepter le format [Batch, Seq, Features]
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        # 4. Couche de classification finale (Prédiction du mot dans le vocabulaire)
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.d_model = d_model

    def generate_square_subsequent_mask(self, sz, device):
        """
        Masque essentiel pour l'entraînement : empêche le réseau de tricher
        en regardant les tokens futurs qu'il est censé prédire.
        """
        mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src_img, tgt_text):
        """
        Passe avant (Forward pass) complet pour l'entraînement.
        - src_img  : [Batch, 1, 64, 512]
        - tgt_text : [Batch, Target_Seq_Length]
        """
        device = src_img.device
        
        # --- PARTIE VISION ---
        # Passage de l'image dans le CNN -> On obtient la "mémoire" visuelle
        memory = self.cnn_encoder(src_img)  # [Batch, Seq_Length=128, d_model=256]
        # Ajout crucial du positionnement ("GPS") aux caractéristiques visuelles
        memory = self.pos_encoder(memory)
        
        # --- PARTIE TEXTE ---
        # Préparation du texte cible (embedding + position)
        tgt_emb = self.embedding(tgt_text) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoder(tgt_emb) # [Batch, Target_Seq_Length, d_model]
        
        # Création du masque d'attention pour cacher le futur
        tgt_mask = self.generate_square_subsequent_mask(tgt_text.size(1), device)
        
        # --- LE CERVEAU ---
        # Le decoder combine l'image (memory) et le texte vu jusqu'à présent (tgt_emb)
        output = self.transformer_decoder(
            tgt=tgt_emb, 
            memory=memory, 
            tgt_mask=tgt_mask
        ) # [Batch, Target_Seq_Length, d_model]
        
        # --- PREDICTION ---
        logits = self.fc_out(output) # [Batch, Target_Seq_Length, vocab_size]
        return logits


# ==========================================
# TEST RAPIDE
# ==========================================
if __name__ == "__main__":
    print("--- Démarrage du Test du Modèle ---")
    
    # Paramètres simulés
    batch_size = 2
    vocab_size = 80  # Comme déterminé par dataset.py
    
    # 1. Création d'une "fausse" image et d'un "faux" texte
    # L'image a la dimension de nos images nettoyées
    dummy_img = torch.rand(batch_size, 1, 64, 512)
    # Le texte simule 30 tokens encodés pour chaque image du batch
    dummy_tgt = torch.randint(0, vocab_size, (batch_size, 30))
    
    # 2. Instanciation du modèle complet
    print("Construction du modèle (CNN + Transformer)...")
    model = PseudoWordTransformer(vocab_size=vocab_size, d_model=256)
    
    # 3. Passage des données (Forward Pass)
    print("Exécution d'un Forward Pass...")
    logits = model(dummy_img, dummy_tgt)
    
    # 4. Vérification
    print(f"\nDimension de l'Image en entrée : {dummy_img.shape}")
    print(f"Dimension du Texte en entrée   : {dummy_tgt.shape}")
    print(f"Dimension des Prédictions      : {logits.shape}")
    print("\nInterprétation des dimensions de prédiction :")
    print(f"  - Batch Size : {logits.shape[0]} images traitées.")
    print(f"  - Longueur   : {logits.shape[1]} prédictions par image.")
    print(f"  - Vocabulaire: {logits.shape[2]} scores pour chaque token.")
    
    print("\nTest VALIDE : Aucune erreur de dimensions (Shape Mismatch) detectee !")
