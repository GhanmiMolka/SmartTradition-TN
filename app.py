# 1. IMPORTATION DES BIBLIOTHEQUES
import base64 # Encodage et décodage des images en Base64.
import io # Manipulation des images en mémoire.
import json # Manipulation des données au format JSON
from datetime import datetime, timezone # Gestion de la date et de l'heure
from pathlib import Path # Gestion des chemins des fichiers
import numpy as np # Bibliothèque pour manipuler les tableaux numériques.
import tensorflow as tf # Bibliothèque d'intelligence artificielle.
from flask import Flask, render_template, request, jsonify # Framework Flask pour créer l'application web.
from PIL import Image # Bibliothèque pour ouvrir et traiter les images.
from paho.mqtt.publish import single # Fonction permettant de publier directement un message MQTT.

# 2. INITIALISATION DE FLASK
app = Flask(__name__) # Création de l'application web.

MODEL_PATH = Path("model/smart_tradition.keras") # Chemin du modèle d'intelligence artificielle sauvegardé.
CLASSES_PATH = Path("model/classes.json") # Chemin du fichier contenant les noms des classes.

# 3. CHARGEMENT DU MODELE IA

# VERIFICATION DES FICHIERS
if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
    raise FileNotFoundError(
        "Modèle introuvable. Lance d'abord : python train_model.py"
    )
# Chargement du modèle entraîné une seule fois au démarrage de l'application.
model = tf.keras.models.load_model(MODEL_PATH)
# CHARGEMENT DES CATEGORIES
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

# 4. Configuration MQTT
MQTT_HOST = "localhost" # Adresse du Broker MQTT installé sur le même ordinateur.
MQTT_PORT = 1883 # port standard de communication MQTT sans chiffrement.
MQTT_TOPIC = "smarttradition/reconnaissance"  # Topic utilisé pour publier les résultats de reconnaissance.

# 5. ROUTE PRINCIPALE DE L'APPLICATION
@app.route("/")
def home(): # Fonction appelée lorsqu'on ouvre la page principale.
    return render_template("index.html") # Affichage de la page index.html.

# Création d'une route qui accepte les requêtes POST.
@app.route("/predict", methods=["POST"]) 
# Fonction responsable de la reconnaissance des images.
def predict():
    try:
        data = request.get_json(silent=True) or {}
        image_data = data.get("image", "")

        if not image_data or "," not in image_data:
            return jsonify({"error": "Image manquante."}), 400  # Retour d'une erreur HTTP 400 si l'image manque.
 # 6. PREPARATION DE L'IMAGE

        # Récupérer les données de l'image envoyée par le navigateur
        encoded_image = image_data.split(",", 1)[1] # Suppression de l'en-tête Base64.
        image_bytes = base64.b64decode(encoded_image) # Décodage des données pour récupérer les octets de l'image.

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB") # Ouverture de l'image et conversion en RGB.
        image = image.resize((224, 224))

        array = np.array(image, dtype=np.float32)  # Conversion de l'image en tableau numérique.
        array = np.expand_dims(array, axis=0) # Ajout d'une dimension pour créer un lot contenant une image.

# 7. Prédiction
        # Exécution du modèle pour obtenir les probabilités associées aux dix catégories.
        predictions = model.predict(array, verbose=0)[0]
        best_index = int(np.argmax(predictions))
        confidence = float(predictions[best_index])
        predicted_class = class_names[best_index]

        # Ne pas forcer une reconnaissance si le score est faible
        threshold = 0.70
        recognized = confidence >= threshold

        result = {
            "recognized": recognized, # Indique si l'objet a été reconnu avec suffisamment de confiance.
            "label": predicted_class if recognized else "Non reconnu", # Retourne le nom de l'objet ou un message si le score est inférieur au seuil.
            "confidence": round(confidence * 100, 2), # Conversion du score en pourcentage.
            "timestamp": datetime.now(timezone.utc).isoformat(), # Ajout de la date et de l'heure UTC.
        }
# 8. PREPARATION DU MESSAGE MQTT
        mqtt_message = json.dumps(result, ensure_ascii=False)
# Publication du résultat vers le Broker MQTT.
        try:
            single(
                topic=MQTT_TOPIC, # Nom du topic de publication.
                payload=mqtt_message, # Contenu du message JSON.
                hostname=MQTT_HOST, # Adresse du Broker.
                port=MQTT_PORT, # Port de communication.
                qos=0, # Niveau de qualité de service.
                retain=False, # Le message n'est pas conservé par le Broker.
            )
            result["mqtt"] = "Résultat publié"
        except Exception as mqtt_error:
            print("Erreur MQTT :", mqtt_error)
            result["mqtt"] = "Broker MQTT indisponible"
# 9. RETOUR DU RESULTAT AU NAVIGATEUR
        return jsonify(result)
  # GESTION DES ERREURS
    except Exception as error:
        print("Erreur de prédiction :", error)
        return jsonify({
            "error": "Impossible d'analyser cette image."
        }), 500

# 10. DEMARRAGE DE L'APPLICATION
if __name__ == "__main__":
    app.run(debug=True)
