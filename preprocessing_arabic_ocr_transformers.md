# Prétraitement d'Images de Texte Arabe Manuscrit pour Transformers
### Projet 2 — Reconnaissance de pseudo-mots et ligatures avec Transformers
**Filière IID – 2ème année | Prof. Aya Bouchantouf | 2025/2026**

---

## Table des matières

1. [Vue d'ensemble du pipeline](#1-vue-densemble-du-pipeline)
2. [Étape 1 : Chargement et exploration du dataset](#2-étape-1--chargement-et-exploration-du-dataset)
3. [Étape 2 : Nettoyage des images](#3-étape-2--nettoyage-des-images)
4. [Étape 3 : Binarisation](#4-étape-3--binarisation)
5. [Étape 4 : Correction de l'orientation](#5-étape-4--correction-de-lorientation)
6. [Étape 5 : Redimensionnement et normalisation](#6-étape-5--redimensionnement-et-normalisation)
7. [Étape 6 : Segmentation des lignes](#7-étape-6--segmentation-des-lignes)
8. [Étape 7 : Data Augmentation](#8-étape-7--data-augmentation)
9. [Étape 8 : Encodage des labels (transcriptions)](#9-étape-8--encodage-des-labels-transcriptions)
10. [Étape 9 : Construction du DataLoader](#10-étape-9--construction-du-dataloader)
11. [Résumé du pipeline complet](#11-résumé-du-pipeline-complet)
12. [Checklist finale](#12-checklist-finale)

---

## 1. Vue d'ensemble du pipeline

Le prétraitement d'images de texte arabe manuscrit pour un Transformer suit ce flux général :

```
Images brutes
     │
     ▼
Exploration & audit
     │
     ▼
Nettoyage (bruit, fond, artefacts)
     │
     ▼
Binarisation (noir/blanc)
     │
     ▼
Correction orientation (deskew)
     │
     ▼
Redimensionnement + Normalisation
     │
     ▼
Segmentation des lignes (si nécessaire)
     │
     ▼
Data Augmentation (entraînement uniquement)
     │
     ▼
Encodage des labels
     │
     ▼
DataLoader PyTorch / TensorFlow
     │
     ▼
Modèle Transformer
```

> ⚠️ **Important pour l'arabe :** Le texte arabe s'écrit de **droite à gauche**. Certaines étapes (comme le padding ou la segmentation) doivent en tenir compte.

---

## 2. Étape 1 : Chargement et exploration du dataset

Avant tout prétraitement, il faut **comprendre les données**.

### Installation des dépendances

```bash
pip install opencv-python Pillow numpy matplotlib pandas
```

### Chargement et audit

```python
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

# --- Paramètres ---
DATASET_DIR = "path/to/your/dataset"  # Adapter selon votre structure
IMG_DIR     = os.path.join(DATASET_DIR, "images")
LABEL_FILE  = os.path.join(DATASET_DIR, "labels.csv")  # ou .txt selon votre dataset

# --- Chargement des labels ---
df = pd.read_csv(LABEL_FILE)
print(df.head())
print(f"\nNombre total d'exemples : {len(df)}")

# --- Analyse des dimensions des images ---
heights, widths = [], []
for img_name in df["filename"]:
    img_path = os.path.join(IMG_DIR, img_name)
    img = cv2.imread(img_path)
    if img is not None:
        h, w = img.shape[:2]
        heights.append(h)
        widths.append(w)

print(f"\nHauteur  — min: {min(heights)}, max: {max(heights)}, moyenne: {np.mean(heights):.1f}")
print(f"Largeur  — min: {min(widths)}, max: {max(widths)}, moyenne: {np.mean(widths):.1f}")

# --- Visualisation d'exemples ---
fig, axes = plt.subplots(2, 3, figsize=(15, 6))
for i, ax in enumerate(axes.flat):
    img_path = os.path.join(IMG_DIR, df["filename"].iloc[i])
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(img_rgb)
    ax.set_title(df["label"].iloc[i], fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.savefig("exploration.png")
plt.show()
```

### Ce qu'il faut vérifier

- Y a-t-il des images corrompues ou illisibles ?
- Les labels sont-ils bien en Unicode arabe (UTF-8) ?
- Quelle est la variabilité des dimensions ?
- Y a-t-il un déséquilibre entre les classes ?

---

## 3. Étape 2 : Nettoyage des images

### 2.1 Suppression du bruit (denoising)

```python
def denoise_image(img_gray):
    """
    Supprime le bruit salt-and-pepper et le bruit gaussien.
    Entrée  : image en niveaux de gris (numpy array)
    Sortie  : image débruitée
    """
    # Filtre médian — efficace contre le bruit salt-and-pepper
    img_median = cv2.medianBlur(img_gray, ksize=3)

    # Débruitage non-local (plus lent mais meilleur pour l'arabe manuscrit)
    img_denoised = cv2.fastNlMeansDenoising(
        img_median,
        h=10,           # Force du filtre (10–15 recommandé)
        templateWindowSize=7,
        searchWindowSize=21
    )
    return img_denoised
```

### 2.2 Amélioration du contraste (CLAHE)

```python
def enhance_contrast(img_gray):
    """
    CLAHE : Contrast Limited Adaptive Histogram Equalization.
    Améliore le contraste local sans sur-amplifier le bruit.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)
```

### 2.3 Suppression du fond non uniforme

```python
def remove_background(img_gray):
    """
    Soustrait le fond en utilisant un flou gaussien (top-hat morphologique).
    Utile pour les images de manuscrits avec fond texturé (parchemin, etc.).
    """
    # Estimation du fond par flou large
    background = cv2.GaussianBlur(img_gray, (51, 51), 0)
    # Soustraction du fond
    img_clean = cv2.subtract(background, img_gray)
    # Inversion pour avoir le texte en noir sur fond blanc
    img_clean = cv2.bitwise_not(img_clean)
    return img_clean
```

### 2.4 Conversion en niveaux de gris

```python
def load_and_clean(img_path):
    """Pipeline de chargement et nettoyage."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image non trouvée : {img_path}")

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Application du pipeline de nettoyage
    gray = denoise_image(gray)
    gray = enhance_contrast(gray)

    return gray
```

---

## 4. Étape 3 : Binarisation

La binarisation transforme l'image en noir/blanc, ce qui simplifie les étapes suivantes.

### 3.1 Seuillage adaptatif (recommandé pour les manuscrits)

```python
def binarize(img_gray, method="adaptive"):
    """
    Binarisation de l'image.

    method='adaptive' : recommandé pour éclairage non uniforme (manuscrits anciens)
    method='otsu'     : recommandé pour éclairage uniforme
    method='sauvola'  : recommandé pour les documents historiques (nécessite scikit-image)
    """
    if method == "adaptive":
        binary = cv2.adaptiveThreshold(
            img_gray,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=31,   # Taille du voisinage (doit être impair)
            C=10            # Constante soustraite de la moyenne
        )

    elif method == "otsu":
        _, binary = cv2.threshold(
            img_gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    elif method == "sauvola":
        from skimage.filters import threshold_sauvola
        thresh = threshold_sauvola(img_gray, window_size=25, k=0.2)
        binary = (img_gray > thresh).astype(np.uint8) * 255

    return binary
```

> 💡 **Conseil :** Pour l'écriture arabe ancienne avec fond non uniforme, privilégiez **Sauvola** ou **adaptiveThreshold**. Testez les trois méthodes et choisissez visuellement la meilleure.

---

## 5. Étape 4 : Correction de l'orientation

Les images manuscrites sont souvent légèrement inclinées (skewed).

```python
def deskew(img_binary):
    """
    Corrige l'inclinaison de l'image (deskewing).
    Fonctionne sur une image binarisée.
    """
    # Coordonnées des pixels noirs
    coords = np.column_stack(np.where(img_binary < 128))

    if len(coords) < 10:
        return img_binary  # Pas assez de pixels pour estimer l'angle

    # Calcul de l'angle avec minAreaRect
    angle = cv2.minAreaRect(coords)[-1]

    # Correction de l'angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Rotation de l'image
    (h, w) = img_binary.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    corrected = cv2.warpAffine(
        img_binary, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return corrected
```

---

## 6. Étape 5 : Redimensionnement et normalisation

### 5.1 Redimensionnement à taille fixe

Pour le Transformer, toutes les images doivent avoir la **même hauteur**. La largeur peut être fixe (avec padding) ou variable (avec bucketing).

```python
TARGET_HEIGHT = 64    # Hauteur cible en pixels
TARGET_WIDTH  = 512   # Largeur cible en pixels (à adapter selon votre dataset)

def resize_image(img, target_h=TARGET_HEIGHT, target_w=TARGET_WIDTH, keep_ratio=True):
    """
    Redimensionne l'image en préservant optionnellement le ratio hauteur/largeur.
    Applique un padding blanc si nécessaire.
    """
    h, w = img.shape[:2]

    if keep_ratio:
        # Calcul du ratio pour ajuster la hauteur
        ratio = target_h / h
        new_w = int(w * ratio)
        img_resized = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

        if new_w < target_w:
            # Padding à droite (pour l'arabe RTL, on pad à gauche si besoin)
            pad_w = target_w - new_w
            img_padded = cv2.copyMakeBorder(
                img_resized, 0, 0, 0, pad_w,
                cv2.BORDER_CONSTANT, value=255  # 255 = blanc
            )
        else:
            # Si l'image est trop large, on redimensionne la largeur aussi
            img_padded = cv2.resize(img_resized, (target_w, target_h), interpolation=cv2.INTER_AREA)

    else:
        img_padded = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    return img_padded
```

### 5.2 Normalisation des valeurs de pixels

```python
def normalize(img):
    """
    Normalise les valeurs de pixels dans [0, 1].
    Entrée  : image uint8 (0–255)
    Sortie  : image float32 (0.0–1.0)
    """
    return img.astype(np.float32) / 255.0


def normalize_mean_std(img, mean=0.5, std=0.5):
    """
    Normalisation centrée-réduite (compatible avec les Transformers pré-entraînés).
    Résultat dans [-1, 1] pour mean=0.5, std=0.5.
    """
    img_norm = img.astype(np.float32) / 255.0
    return (img_norm - mean) / std
```

---

## 7. Étape 6 : Segmentation des lignes

Si vos images contiennent **plusieurs lignes**, il faut segmenter chaque ligne séparément avant de l'envoyer au Transformer.

```python
def segment_lines(img_binary):
    """
    Segmente les lignes de texte par projection horizontale.
    Retourne une liste d'images de lignes (une par ligne détectée).
    """
    # Projection horizontale : somme des pixels noirs par ligne
    # On inverse pour avoir les pixels de texte en blanc (=1)
    inv = cv2.bitwise_not(img_binary)
    h_projection = np.sum(inv, axis=1)

    # Seuil pour détecter les zones de texte
    threshold = np.max(h_projection) * 0.05  # 5% du maximum

    in_line = False
    lines = []
    start_y = 0

    for y, val in enumerate(h_projection):
        if not in_line and val > threshold:
            in_line = True
            start_y = y
        elif in_line and val <= threshold:
            in_line = False
            end_y = y
            if end_y - start_y > 10:  # Ignorer les lignes trop petites
                lines.append(img_binary[start_y:end_y, :])

    # Cas où la dernière ligne atteint le bas de l'image
    if in_line:
        lines.append(img_binary[start_y:, :])

    return lines


def visualize_line_segmentation(img_binary, lines):
    """Visualise les lignes segmentées."""
    fig, axes = plt.subplots(len(lines) + 1, 1, figsize=(12, 2 * (len(lines) + 1)))
    axes[0].imshow(img_binary, cmap="gray")
    axes[0].set_title("Image complète")
    axes[0].axis("off")

    for i, line in enumerate(lines):
        axes[i + 1].imshow(line, cmap="gray")
        axes[i + 1].set_title(f"Ligne {i + 1}")
        axes[i + 1].axis("off")

    plt.tight_layout()
    plt.show()
```

---

## 8. Étape 7 : Data Augmentation

L'augmentation est appliquée **uniquement sur l'ensemble d'entraînement**, jamais sur la validation ou le test.

```python
import albumentations as A

# Pipeline d'augmentation pour texte arabe manuscrit
train_transform = A.Compose([

    # Légère rotation (l'arabe est sensible aux grandes rotations)
    A.Rotate(limit=3, border_mode=cv2.BORDER_REPLICATE, p=0.5),

    # Distorsion élastique (simule les déformations du papier)
    A.ElasticTransform(alpha=1, sigma=10, alpha_affine=5, p=0.3),

    # Variation de luminosité et contraste
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),

    # Flou léger (simule le flou de numérisation)
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 5), p=0.5),
        A.MotionBlur(blur_limit=3, p=0.5),
    ], p=0.3),

    # Bruit gaussien léger
    A.GaussNoise(var_limit=(5, 20), p=0.3),

    # Déformation de perspective (légère)
    A.Perspective(scale=(0.01, 0.03), p=0.3),
])

# Pipeline pour validation et test (aucune augmentation)
val_transform = A.Compose([
    # Aucune transformation aléatoire
])


def apply_augmentation(img_array, transform):
    """
    Applique une transformation albumentations sur un numpy array.
    img_array : image float32 dans [0, 1], shape (H, W) ou (H, W, C)
    """
    # Albumentations attend des uint8
    img_uint8 = (img_array * 255).astype(np.uint8)
    augmented = transform(image=img_uint8)["image"]
    return augmented.astype(np.float32) / 255.0
```

> ⚠️ **Attention :** Évitez les retournements horizontaux (flip), car l'arabe RTL rendrait le texte illisible.

---

## 9. Étape 8 : Encodage des labels (transcriptions)

Le Transformer a besoin que les transcriptions textuelles soient converties en **séquences d'entiers**.

```python
class ArabicVocabulary:
    """
    Gère le vocabulaire arabe : conversion caractères ↔ indices.
    """

    # Tokens spéciaux
    PAD_TOKEN   = "<PAD>"   # Remplissage (index 0)
    SOS_TOKEN   = "<SOS>"   # Start of sequence
    EOS_TOKEN   = "<EOS>"   # End of sequence
    UNK_TOKEN   = "<UNK>"   # Caractère inconnu

    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self._build_base_vocab()

    def _build_base_vocab(self):
        special_tokens = [
            self.PAD_TOKEN, self.SOS_TOKEN,
            self.EOS_TOKEN, self.UNK_TOKEN
        ]
        # Lettres arabes Unicode (U+0621 à U+064A)
        arabic_letters = [chr(c) for c in range(0x0621, 0x064B)]

        # Diacritiques arabes (tashkeel)
        diacritics = [chr(c) for c in range(0x064B, 0x0653)]

        # Ponctuation et espace
        extras = [" ", "،", ".", "؟", "!"]

        all_chars = special_tokens + arabic_letters + diacritics + extras
        for idx, char in enumerate(all_chars):
            self.char2idx[char] = idx
            self.idx2char[idx]  = char

    def build_from_dataset(self, transcriptions):
        """Construit le vocabulaire depuis les transcriptions réelles du dataset."""
        chars = set()
        for text in transcriptions:
            chars.update(text)

        # Ajout des caractères pas encore dans le vocab
        current_max = max(self.idx2char.keys()) + 1
        for char in sorted(chars):
            if char not in self.char2idx:
                self.char2idx[char] = current_max
                self.idx2char[current_max] = char
                current_max += 1

        print(f"Taille du vocabulaire : {len(self.char2idx)}")

    def encode(self, text, max_length=None):
        """Texte → liste d'indices (avec SOS et EOS)."""
        indices = [self.char2idx[self.SOS_TOKEN]]
        for char in text:
            indices.append(self.char2idx.get(char, self.char2idx[self.UNK_TOKEN]))
        indices.append(self.char2idx[self.EOS_TOKEN])

        if max_length:
            if len(indices) < max_length:
                indices += [self.char2idx[self.PAD_TOKEN]] * (max_length - len(indices))
            else:
                indices = indices[:max_length]

        return indices

    def decode(self, indices):
        """Liste d'indices → texte (sans tokens spéciaux)."""
        skip = {self.char2idx[t] for t in [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN]}
        chars = [self.idx2char.get(idx, self.UNK_TOKEN) for idx in indices if idx not in skip]
        return "".join(chars)


# Utilisation
vocab = ArabicVocabulary()
vocab.build_from_dataset(df["label"].tolist())

# Exemple d'encodage
sample_text = "بسم الله"
encoded = vocab.encode(sample_text, max_length=50)
decoded = vocab.decode(encoded)
print(f"Original : {sample_text}")
print(f"Encodé   : {encoded}")
print(f"Décodé   : {decoded}")
```

---

## 10. Étape 9 : Construction du DataLoader

### PyTorch Dataset

```python
import torch
from torch.utils.data import Dataset, DataLoader

class ArabicHandwritingDataset(Dataset):
    """
    Dataset PyTorch pour l'écriture arabe manuscrite.
    """

    def __init__(self, df, img_dir, vocab, transform=None,
                 target_h=64, target_w=512, max_label_len=100):
        self.df           = df.reset_index(drop=True)
        self.img_dir      = img_dir
        self.vocab        = vocab
        self.transform    = transform
        self.target_h     = target_h
        self.target_w     = target_w
        self.max_label_len = max_label_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["filename"])
        label    = row["label"]

        # 1. Chargement
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. Nettoyage
        gray = denoise_image(gray)
        gray = enhance_contrast(gray)

        # 3. Binarisation
        binary = binarize(gray, method="adaptive")

        # 4. Correction orientation
        binary = deskew(binary)

        # 5. Redimensionnement
        img_resized = resize_image(binary, self.target_h, self.target_w)

        # 6. Normalisation → [0, 1]
        img_norm = normalize(img_resized)

        # 7. Augmentation (si définie)
        if self.transform:
            img_norm = apply_augmentation(img_norm, self.transform)

        # 8. Conversion en tenseur (C, H, W) avec C=1 (niveaux de gris)
        img_tensor = torch.tensor(img_norm, dtype=torch.float32).unsqueeze(0)

        # 9. Encodage du label
        label_encoded = self.vocab.encode(label, max_length=self.max_label_len)
        label_tensor  = torch.tensor(label_encoded, dtype=torch.long)

        return img_tensor, label_tensor


# --- Création des splits ---
from sklearn.model_selection import train_test_split

df_train, df_temp = train_test_split(df, test_size=0.30, random_state=42)
df_val, df_test   = train_test_split(df_temp, test_size=0.50, random_state=42)

print(f"Train : {len(df_train)} | Val : {len(df_val)} | Test : {len(df_test)}")

# --- Instanciation des datasets ---
train_dataset = ArabicHandwritingDataset(df_train, IMG_DIR, vocab, transform=train_transform)
val_dataset   = ArabicHandwritingDataset(df_val,   IMG_DIR, vocab, transform=None)
test_dataset  = ArabicHandwritingDataset(df_test,  IMG_DIR, vocab, transform=None)

# --- DataLoaders ---
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

# --- Vérification ---
images, labels = next(iter(train_loader))
print(f"\nShape des images : {images.shape}")   # (batch, 1, 64, 512)
print(f"Shape des labels : {labels.shape}")    # (batch, max_label_len)
```

---

## 11. Résumé du pipeline complet

```python
def full_preprocessing_pipeline(img_path, vocab, target_h=64, target_w=512):
    """
    Pipeline complet de prétraitement pour une image.
    Retourne un tenseur PyTorch prêt pour le Transformer.
    """
    # 1. Chargement
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Nettoyage
    gray = denoise_image(gray)
    gray = enhance_contrast(gray)

    # 3. Binarisation
    binary = binarize(gray, method="adaptive")

    # 4. Deskew
    binary = deskew(binary)

    # 5. Redimensionnement
    resized = resize_image(binary, target_h, target_w)

    # 6. Normalisation
    normalized = normalize(resized)

    # 7. Tenseur (1, H, W)
    tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)

    return tensor
```

---

## 12. Checklist finale

Avant de lancer l'entraînement, vérifiez chaque point :

- [ ] Les images corrompues ont été supprimées du dataset
- [ ] Tous les labels sont en Unicode arabe valide (UTF-8)
- [ ] Le vocabulaire couvre **tous** les caractères présents dans les labels
- [ ] Le split train/val/test est stratifié (ou au moins aléatoire avec seed fixe)
- [ ] L'augmentation est appliquée **uniquement** sur le train set
- [ ] Les images ont toutes la **même taille** en sortie du preprocessing
- [ ] Les valeurs de pixels sont normalisées dans **[0, 1]** ou **[-1, 1]**
- [ ] Le padding des labels utilise bien l'indice `PAD_TOKEN` (0)
- [ ] Les `attention_mask` sont générés pour ignorer les positions paddées dans le Transformer

---

## Références utiles

- [OpenCV Documentation](https://docs.opencv.org/)
- [Albumentations](https://albumentations.ai/)
- [PyTorch DataLoader](https://pytorch.org/docs/stable/data.html)
- [IFN/ENIT Dataset (Arabic handwriting)](http://www.ifnenit.com/)
- [AHTD Dataset (Ancient Arabic)](https://github.com/HasanMansourKh/AHTD)

---

*Document rédigé dans le cadre du Projet 2 — Reconnaissance avec Transformers*
*Filière IID 2ème année — ENSA Khouribga — 2025/2026*
