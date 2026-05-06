import os
import cv2
import torch
import gradio as gr
import numpy as np

from dataset import load_ahtd_labels, AHTDVocabulary
from model import PseudoWordTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Train.csv")
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

# ==========================================
# 1. CHARGEMENT ET PRÉPARATION
# ==========================================
print("Chargement du vocabulaire...")
data_dict = load_ahtd_labels(CSV_PATH)
vocab = AHTDVocabulary()
vocab.build_from_data(data_dict.values())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Chargement du modèle d'Intelligence Artificielle...")
vocab_size = len(vocab.token2idx)
model = PseudoWordTransformer(vocab_size=vocab_size, d_model=256).to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("Cerveau 'best_model.pth' chargé avec succès !")
else:
    print("ATTENTION : 'best_model.pth' introuvable. Le modèle sera stupide (poids aléatoires).")

model.eval() # Mode prédiction (pas d'entraînement)

# ==========================================
# 2. DICTIONNAIRE DE TRADUCTION ARABE
# ==========================================
ARABIC_MAPPING = {
    "aa": "ا", "ba": "ب", "ta": "ت", "th": "ث", "ja": "ج",
    "ha": "ح", "kh": "خ", "da": "د", "dh": "ذ", "ra": "ر",
    "za": "ز", "se": "س", "sh": "ش", "sa": "ص", "de": "ض",
    "to": "ط", "zha": "ظ", "ay": "ع", "gh": "غ", "fa": "ف",
    "ka": "ق", "ke": "ك", "la": "ل", "ma": "م", "na": "ن",
    "he": "ه", "wa": "و", "ya": "ي", "teE": "ة", "tee": "ة",
    "laaa": "لا", "ah": "أ", "ee": "إ", "ae": "ء",
    "sp": " ", "dot": ".", "col": ":", "scr": "〰️"
}

def translate_to_arabic(tokens):
    """Convertit une liste de tokens en une vraie chaîne de caractères arabes."""
    arabic_chars = []
    for token in tokens:
        if token in ARABIC_MAPPING:
            arabic_chars.append(ARABIC_MAPPING[token])
    # On joint les caractères. Le navigateur gérera automatiquement l'affichage de droite à gauche.
    return "".join(arabic_chars)

# ==========================================
# 3. LOGIQUE DE PRÉDICTION (GREEDY DECODING)
# ==========================================
def predict_image(image):
    """
    Prend une image Numpy (Gradio), la prétraite, et génère le texte.
    """
    if image is None:
        return "Aucune image fournie."

    # 1. Prétraitement de l'image pour l'IA
    # L'image venant de Gradio est en RGB, on la passe en niveaux de gris
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    # Redimensionnement forcé à 64x512
    resized = cv2.resize(gray, (512, 64))
    img_float = resized.astype(np.float32) / 255.0
    
    # Création du Tenseur [1, 1, 64, 512] -> [Batch, Channel, H, W]
    img_tensor = torch.tensor(img_float).unsqueeze(0).unsqueeze(0).to(device)
    
    # 2. La prédiction (Mot à mot)
    with torch.no_grad():
        # L'IA regarde l'image une seule fois
        memory = model.cnn_encoder(img_tensor)
        # Ajout du positionnement ("GPS") visuel
        memory = model.pos_encoder(memory)
        
        # On donne à l'IA le token de départ <SOS>
        sos_idx = vocab.token2idx[vocab.SOS_TOKEN]
        eos_idx = vocab.token2idx[vocab.EOS_TOKEN]
        
        # Séquence de départ : [[<SOS>]]
        current_seq = torch.tensor([[sos_idx]], dtype=torch.long, device=device)
        
        # L'IA va deviner les tokens un par un (jusqu'à 80 maximum)
        max_len = 80
        for _ in range(max_len):
            # Cacher le futur n'est plus utile en inférence, mais requis par l'architecture
            tgt_mask = model.generate_square_subsequent_mask(current_seq.size(1), device)
            
            # Préparation du texte actuel
            import math
            tgt_emb = model.embedding(current_seq) * math.sqrt(model.d_model)
            tgt_emb = model.pos_encoder(tgt_emb)
            
            # Réflexion du cerveau
            output = model.transformer_decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = model.fc_out(output)
            
            # Prendre la lettre la plus probable à la TOUTE DERNIÈRE position
            next_token_logits = logits[0, -1, :]
            next_token_id = torch.argmax(next_token_logits).item()
            
            # Ajouter cette lettre à notre phrase
            next_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            current_seq = torch.cat([current_seq, next_tensor], dim=1)
            
            # Si l'IA dit <EOS>, la phrase est finie !
            if next_token_id == eos_idx:
                break
                
        # 3. Traduire la réponse mathématique en mots
        predicted_indices = current_seq[0].tolist()
        predicted_tokens = vocab.decode(predicted_indices)
        
        tokens_str = " ".join(predicted_tokens)
        arabic_str = translate_to_arabic(predicted_tokens)
        
        return tokens_str, arabic_str

# ==========================================
# 4. INTERFACE GRAPHIQUE PREMIUM (GRADIO BLOCKS)
# ==========================================
print("Lancement de l'interface graphique Premium...")

custom_theme = gr.themes.Soft(
    primary_hue="slate",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
)

css = """
.arabic-text textarea {
    font-size: 38px !important;
    line-height: 1.8 !important;
    text-align: right !important;
    font-family: 'Amiri', 'Cairo', Arial, sans-serif !important;
    color: #1e1e1e !important;
    background-color: #f8fafc !important;
}
.title-container {
    text-align: center;
    margin-bottom: 2rem;
    padding: 1.5rem;
    background: linear-gradient(135deg, #1e293b 0%, #1e3a8a 100%);
    border-radius: 12px;
    color: white;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.title-container h1 {
    color: white !important;
    font-size: 2.5rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
}
.title-container p {
    font-size: 1.1rem;
    opacity: 0.9;
}
"""

with gr.Blocks(theme=custom_theme, css=css) as demo:
    gr.HTML("<div class='title-container'><h1>✨ OCR Arabe par IA ✨</h1><p>Reconnaissance de Pseudo-mots et Ligatures avec Transformers</p></div>")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📥 1. Importer le Manuscrit")
            input_image = gr.Image(label="Image (prétraitée 64x512)", type="numpy")
            submit_btn = gr.Button("🔍 Décrypter l'image", variant="primary", size="lg")
            
        with gr.Column(scale=1):
            gr.Markdown("### 📜 2. Résultat de la Traduction")
            arabic_output = gr.Textbox(label="Texte Arabe Reconstitué", rtl=True, elem_classes="arabic-text", lines=3, show_copy_button=True)
            
            with gr.Accordion("⚙️ Voir les détails techniques (Tokens)", open=False):
                token_output = gr.Textbox(label="Sortie brute du Transformer", lines=2)
                
    # Le bouton déclenche la prédiction
    submit_btn.click(
        fn=predict_image,
        inputs=input_image,
        outputs=[token_output, arabic_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)
