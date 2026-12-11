# SmartTradition TN
### Application intelligente de reconnaissance du patrimoine traditionnel tunisien

**SmartTradition TN** est une application web intelligente qui utilise l'intelligence artificielle pour reconnaître des objets traditionnels tunisiens à partir d'images capturées par une webcam.

Le projet combine Deep Learning, Computer Vision, développement web et communication IoT avec MQTT afin de valoriser le patrimoine culturel tunisien grâce aux nouvelles technologies.

## 1. Présentation du projet

L'utilisateur présente un objet traditionnel devant une caméra et capture son image. Cette image est envoyée à un serveur Flask qui utilise un modèle d'intelligence artificielle entraîné avec TensorFlow/Keras pour identifier sa catégorie.

Le système retourne le résultat de la reconnaissance ainsi que son niveau de confiance. Ces informations sont également publiées via le protocole MQTT.

## 2. Fonctionnalités principales

- Accès à la webcam et capture d'images.
- Reconnaissance automatique des objets traditionnels tunisiens.
- Classification basée sur le modèle MobileNetV2.
- Affichage de la catégorie détectée et du score de confiance.
- Vérification de la reconnaissance avec un seuil de confiance de 70 %.
- Communication entre le frontend et le backend avec JSON.
- Publication des résultats via MQTT.
- Réception des résultats par un client MQTT abonné.

## 3. Catégories reconnues

Le modèle est entraîné pour reconnaître dix catégories du patrimoine traditionnel tunisien :

| Catégorie | Description |
|---|---|
| Balgha | Chaussure traditionnelle |
| Chachia | Coiffe traditionnelle |
| Dengri | Vêtement traditionnel |
| Fouta | Textile traditionnel |
| Jebba femme | Vêtement traditionnel féminin |
| Jebba homme | Vêtement traditionnel masculin |
| Khlel | Accessoire traditionnel |
| Koffa | Panier traditionnel |
| Margoum | Tapis traditionnel |
| Pull Fadhila | Vêtement traditionnel |

## 4. Architecture du projet

Le système repose sur cinq composants principaux :

1. **Frontend :** interface développée avec HTML, CSS et JavaScript. Elle permet d'accéder à la webcam, de capturer une image et d'afficher le résultat.
2. **Backend :** serveur Flask qui reçoit les images et gère les requêtes de reconnaissance.
3. **Modèle IA :** modèle TensorFlow/Keras basé sur MobileNetV2 qui analyse les images et prédit leur catégorie.
4. **Broker MQTT :** Mosquitto reçoit les résultats publiés par l'application.
5. **Subscriber MQTT :** client abonné au topic pour recevoir les résultats de reconnaissance.

### Workflow de reconnaissance

```text
Utilisateur
    |
    v
Webcam - Capture de l'image
    |
    v
Frontend (HTML / CSS / JavaScript)
    |
    v
Requête HTTP POST /predict
    |
    v
Backend Flask
    |
    v
Prétraitement de l'image (224x224)
    |
    v
Modèle IA MobileNetV2
    |
    v
Prédiction + Score de confiance
    |
    +----------------------+
    |                      |
    v                      v
Résultat JSON          Publication MQTT
    |                      |
    v                      v
Interface Web          Broker Mosquitto
                           |
                           v
                      Subscriber MQTT
```

## 5. Intelligence artificielle

Le modèle utilise **MobileNetV2**, une architecture de réseau neuronal pré-entraînée sur ImageNet.

La technique utilisée est le **Transfer Learning (apprentissage par transfert)** : les couches de base pré-entraînées sont conservées et une nouvelle couche de classification est adaptée aux dix catégories tunisiennes.

### Paramètres d'entraînement

| Paramètre | Valeur |
|---|---|
| Architecture | MobileNetV2 |
| Dataset | 1 157 images |
| Nombre de catégories | 10 |
| Taille des images | 224 × 224 pixels |
| Batch size | 16 |
| Nombre d'époques | 10 |
| Optimiseur | Adam |
| Fonction de perte | Sparse Categorical Crossentropy |
| Activation finale | Softmax |
| Répartition | 80 % entraînement / 20 % validation |

### Résultats obtenus

| Indicateur | Résultat |
|---|---:|
| Précision d'entraînement | 99,68 % |
| Précision de validation | 93,94 % |
| Perte de validation | 0,2117 |

Ces résultats montrent que le modèle a appris à distinguer les différentes catégories et obtient une bonne précision sur les données de validation.

## 6. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Langage principal |
| TensorFlow / Keras | Intelligence artificielle |
| MobileNetV2 | Classification des images |
| Flask | Backend web |
| HTML5 | Structure de l'interface |
| CSS3 | Design de l'interface |
| JavaScript | Interaction avec la webcam |
| NumPy | Traitement des données numériques |
| Pillow | Traitement des images |
| MQTT / Mosquitto | Communication IoT |
| JSON | Échange des données |

## 7. Structure du projet

```text
SmartTradition-TN/
│
├── dataset/
│   ├── balgha/
│   ├── chachia/
│   ├── dengri/
│   ├── fouta/
│   ├── jebbafemme/
│   ├── jebbahomme/
│   ├── khlel/
│   ├── koffa/
│   ├── margoum/
│   └── pullfadhila/
│
├── model/
│   ├── smart_tradition.keras
│   └── classes.json
│
├── templates/
│   └── index.html
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## 8. Installation et configuration

### Étape 1 : Cloner le dépôt GitHub

```bash
git clone https://github.com/GhanmiMolka/SmartTradition-TN.git
```

### Étape 2 : Accéder au dossier

```bash
cd SmartTradition-TN
```

### Étape 3 : Créer un environnement virtuel

```bash
python -m venv .venv
```

### Étape 4 : Activer l'environnement virtuel

Sous Windows :

```bash
.venv\Scripts\activate
```

### Étape 5 : Installer les dépendances

```bash
pip install -r requirements.txt
```

### Étape 6 : Entraîner le modèle si nécessaire

```bash
python train_model.py
```

Le modèle entraîné et les noms des classes seront sauvegardés dans le dossier `model/`.

### Étape 7 : Configurer MQTT

- Host : `localhost`
- Port : `1883`
- Topic : `smarttradition/reconnaissance`

### Étape 8 : Démarrer l'application

```bash
python app.py
```

Ouvrir ensuite le navigateur à l'adresse :

`http://127.0.0.1:5000`

## 9. Communication MQTT

Après chaque reconnaissance, le serveur Flask publie un message JSON sur le topic :

`smarttradition/reconnaissance`

Un client abonné, comme MQTT Explorer ou Mosquitto Subscriber, peut recevoir les informations relatives à la reconnaissance.

## 10. Perspectives d'amélioration

- Enrichir le dataset avec davantage d'images.
- Ajouter de nouvelles catégories d'objets traditionnels.
- Améliorer la précision du modèle.
- Enrichir les fiches culturelles avec des informations historiques, des photos et des vidéos.
- Développer de nouvelles fonctionnalités pour valoriser davantage le patrimoine tunisien.


**SmartTradition TN : La technologie au service de la préservation et de la découverte du patrimoine tunisien.**
