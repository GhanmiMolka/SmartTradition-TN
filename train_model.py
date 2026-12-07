# Importation de la bibliothèque JSON pour sauvegarder les noms des catégories dans un fichier.
import json
# Importation de Path pour gérer les chemins des fichiers.
from pathlib import Path
# Importation de TensorFlow pour créer et entraîner le modèle d'intelligence artificielle.
import tensorflow as tf

# 1. CONFIGURATION DU PROJET

DATASET_DIR = Path("dataset") # Chemin du dossier contenant les images du dataset.
MODEL_DIR = Path("model") # Chemin du dossier dans lequel le modèle sera sauvegardé.
MODEL_DIR.mkdir(exist_ok=True) # Création du dossier model s'il n'existe pas déjà.

IMAGE_SIZE = (224, 224) # Définition de la taille des images utilisées par le modèle.
BATCH_SIZE = 16 # Nombre d'images traitées dans chaque lot.
SEED = 42 # Graine aléatoire pour rendre la séparation reproductible.
EPOCHS = 10 # Nombre de passages complets sur les données d'entraînement.

# 2. Vérifier que le dataset existe
if not DATASET_DIR.exists():
    raise FileNotFoundError("Le dossier dataset est introuvable.") # Arrêt du programme si le dossier est introuvable.

# 3. Charger les images : 80 % entraînement 
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.8,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)
# 4. CHARGEMENT LES IMAGES : 20 % VALIDATION 
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)
# 5. RECUPERATION DES NOMS DES CLASSES
class_names = train_ds.class_names
print("Catégories détectées :", class_names)

# 6. OPTIMISATION DU CHARGEMENT DES IMAGES
AUTOTUNE = tf.data.AUTOTUNE # Utilisation de l'optimisation automatique de TensorFlow
train_ds = train_ds.prefetch(AUTOTUNE)  # Préchargement des données d'entraînement
val_ds = val_ds.prefetch(AUTOTUNE) # Préchargement des données de validation.

# 7. CHARGEMENT DE MOBILENETV2 : Modèle pré-entraîné : transfert d'apprentissage
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), # Dimensions des images avec trois canaux RGB
    include_top=False, # Suppression de la couche de classification originale
    weights="imagenet", # Chargement des poids appris sur ImageNet.
)
# Désactivation de l'entraînement des couches pré-entraînées. On conserve ainsi les caractéristiques déjà apprises.
base_model.trainable = False 

# 8. CONSTRUCTION DU MODELE PERSONNALISE
inputs = tf.keras.Input(shape=(224, 224, 3)) 
# Normalisation des valeurs des pixels entre -1 et 1
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(inputs)
# Extraction des caractéristiques avec MobileNetV2
x = base_model(x, training=False)
# Réduction des caractéristiques extraites.
x = tf.keras.layers.GlobalAveragePooling2D()(x)
# Désactivation aléatoire de 20 % des neurones pendant l'entraînement pour limiter le surapprentissage.
x = tf.keras.layers.Dropout(0.2)(x)
# Couche de classification finale, elle contient autant de neurones que de catégories.
outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax" # Softmax calcule une probabilité pour chaque catégorie.

)(x)
# Création du modèle complet.
model = tf.keras.Model(inputs, outputs)

# 9. COMPILATION DU MODELE
model.compile( 
    optimizer="adam", # Optimiseur Adam pour ajuster les paramètres.
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],  # Mesure de la précision du modèle.
)
# Affichage de l'architecture et des paramètres du modèle.
model.summary()

# 10. ENTRAINEMENT DU MODELE
model.fit(
    train_ds,    # Données utilisées pour apprendre.
    validation_data=val_ds, # Données utilisées pour évaluer les performances.
    epochs=EPOCHS, # Nombre d'époques.
)
# 11. EVALUATION DU MODELE

val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

# Affichage de la perte obtenue.
print("Perte de validation :", val_loss)

# Affichage de la précision en pourcentage.
print(
    "Précision de validation :",
    round(val_accuracy * 100, 2),
    "%"
)

# Sauvegarde du modèle entraîné au format Keras.
model.save(MODEL_DIR / "smart_tradition.keras")

with open(MODEL_DIR / "classes.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)
# Affichage du message de confirmation.
print("Modèle sauvegardé dans le dossier model.")
