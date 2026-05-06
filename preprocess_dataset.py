import os
import cv2
import numpy as np
from skimage.filters import threshold_sauvola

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

def enhance_contrast(img_gray):
    """
    CLAHE : Contrast Limited Adaptive Histogram Equalization.
    Améliore le contraste local sans sur-amplifier le bruit.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)

def remove_background(img_gray):
    """
    Soustrait le fond en utilisant un flou gaussien (top-hat morphologique).
    """
    # Estimation du fond par flou large
    background = cv2.GaussianBlur(img_gray, (51, 51), 0)
    # Soustraction du fond
    img_clean = cv2.subtract(background, img_gray)
    # Inversion pour avoir le texte en noir sur fond blanc
    img_clean = cv2.bitwise_not(img_clean)
    return img_clean

def binarize(img_gray, method="adaptive"):
    """
    Binarisation de l'image.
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
        thresh = threshold_sauvola(img_gray, window_size=25, k=0.2)
        binary = (img_gray > thresh).astype(np.uint8) * 255

    return binary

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

    # Si la segmentation n'a rien trouvé, on retourne l'image entière comme une seule ligne
    if not lines:
        lines.append(img_binary)

    return lines

def resize_image(img, target_h=64, target_w=512, keep_ratio=True):
    """
    Redimensionne l'image en préservant optionnellement le ratio hauteur/largeur.
    Applique un padding blanc si nécessaire.
    """
    h, w = img.shape[:2]

    if keep_ratio:
        # Calcul du ratio pour ajuster la hauteur
        ratio = target_h / h
        new_w = int(w * ratio)
        # S'assurer que les dimensions de redimensionnement sont valides
        if new_w <= 0:
            new_w = 1
        img_resized = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

        if new_w < target_w:
            # Padding à droite (pour l'arabe RTL, on pad à gauche si besoin)
            # Modif Claude : "on pad à gauche si besoin", ici c'est à droite dans le code original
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

def normalize(img):
    """
    Normalise les valeurs de pixels dans [0, 1].
    Utile pour le dataset final PyTorch, on l'inclut pour garder tout le code de Claude.
    """
    return img.astype(np.float32) / 255.0

def main():
    input_dir = r"c:\Users\hp\Downloads\Projet_Tutos_Transformers\Train_deskewed"
    output_dir = r"c:\Users\hp\Downloads\Projet_Tutos_Transformers\Train_preprocessed"
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Trouvé {len(image_files)} images à traiter dans {input_dir}.")
    
    for i, filename in enumerate(image_files):
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Erreur de lecture pour {filename}")
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Nettoyage
        clean = denoise_image(gray)
        clean = enhance_contrast(clean)
        
        # 2. Binarisation
        binary = binarize(clean, method="adaptive")
        
        # 3. Deskew
        binary = deskew(binary)
        
        # 4. Redimensionnement (Sans segmentation, car les images sont déjà d'une seule ligne)
        resized = resize_image(binary, target_h=64, target_w=512)
        
        # 5. Sauvegarde
        base_name, ext = os.path.splitext(filename)
        out_name = f"{base_name}.png"
                
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, resized)
            
        if (i+1) % 100 == 0:
            print(f"Traitement : {i+1} / {len(image_files)} images traitées...")

    print("Traitement terminé ! Les images sont sauvegardées dans :", output_dir)

if __name__ == "__main__":
    main()
