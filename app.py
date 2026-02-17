from flask import Flask, render_template, request, redirect, url_for, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

# Upload folder configuration
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load trained model
model = load_model("Vgg-16-nail-disease.h5")

# Automatically load class names from dataset
class_names = sorted(os.listdir("Dataset/train"))

# Disease info dictionary
disease_info = {
    "Darier_s disease": {
        "description": "A genetic skin disorder that causes wart-like blemishes on the body and nails.",
        "symptoms": "V-shaped notches on nail tips, red and white longitudinal bands, nail fragility",
        "treatment": "Retinoids, moisturizers, sunscreen protection, and proper nail care",
        "severity": "Moderate",
        "icon": "🧬"
    },
    "Muehrcke_s lines": {
        "description": "Paired white lines that run across the fingernails horizontally.",
        "symptoms": "Double white transverse bands parallel to the lunula",
        "treatment": "Treating the underlying condition (hypoalbuminemia, liver disease)",
        "severity": "Mild to Moderate",
        "icon": "📏"
    },
    "alopecia areata": {
        "description": "An autoimmune condition causing hair loss and nail changes.",
        "symptoms": "Nail pitting, roughness, ridging, brittleness, red lunulae",
        "treatment": "Corticosteroids, immunotherapy, and topical treatments",
        "severity": "Mild to Severe",
        "icon": "🔬"
    },
    "beau_s lines": {
        "description": "Deep grooved lines that run horizontally across the nail.",
        "symptoms": "Horizontal depressions across the nail plate",
        "treatment": "Treating underlying illness, proper nutrition, zinc supplements",
        "severity": "Mild",
        "icon": "📐"
    },
    "bluish nail": {
        "description": "Nails with blue discoloration indicating oxygen deprivation.",
        "symptoms": "Blue or purple discoloration of nail beds",
        "treatment": "Treating underlying cardiovascular or respiratory condition",
        "severity": "Moderate to Severe",
        "icon": "💙"
    },
    "clubbing": {
        "description": "Enlargement of fingertips and downward curving of nails.",
        "symptoms": "Bulbous enlargement of fingertips, nail curvature increase",
        "treatment": "Treating underlying lung or heart disease",
        "severity": "Severe",
        "icon": "🫁"
    },
    "eczema": {
        "description": "Inflammatory skin condition that can affect nail growth.",
        "symptoms": "Pitted nails, ridges, irregular nail surface, discoloration",
        "treatment": "Topical steroids, moisturizers, avoiding irritants",
        "severity": "Mild to Moderate",
        "icon": "🩹"
    },
    "half and half nailes (Lindsay_s nails)": {
        "description": "Nails with white proximal half and brown/pink distal half.",
        "symptoms": "Distinct dual coloration of nail plate",
        "treatment": "Managing underlying renal disease",
        "severity": "Moderate",
        "icon": "🔲"
    },
    "koilonychia": {
        "description": "Spoon-shaped nails that are thin and concave.",
        "symptoms": "Thin, concave nails with raised edges",
        "treatment": "Iron supplementation, treating anemia",
        "severity": "Mild to Moderate",
        "icon": "🥄"
    },
    "leukonychia": {
        "description": "White spots or lines on the nail plate.",
        "symptoms": "White spots, streaks or total whitening of nails",
        "treatment": "Usually resolves on its own, proper nutrition",
        "severity": "Mild",
        "icon": "⚪"
    },
    "onychogryphosis": {
        "description": "Ram's horn nails - thickened, curved nail growth.",
        "symptoms": "Extremely thickened, curved, claw-like nails",
        "treatment": "Professional nail trimming, possible surgical removal",
        "severity": "Moderate",
        "icon": "🐏"
    },
    "onycholysis": {
        "description": "Separation of nail from the nail bed.",
        "symptoms": "Painless separation of nail from bed, discoloration",
        "treatment": "Keeping nails trimmed, treating infection if present",
        "severity": "Mild to Moderate",
        "icon": "📋"
    },
    "onychomycosis": {
        "description": "Fungal infection of the nails causing discoloration.",
        "symptoms": "Thickened, discolored, brittle, crumbly nails",
        "treatment": "Antifungal medications (oral and topical)",
        "severity": "Moderate",
        "icon": "🍄"
    },
    "pale nail": {
        "description": "Extremely pale nails possibly indicating anemia.",
        "symptoms": "Very pale or white nail beds",
        "treatment": "Treating underlying anemia or nutritional deficiency",
        "severity": "Mild to Moderate",
        "icon": "🤍"
    },
    "red lunula": {
        "description": "Red discoloration of the nail's lunula (half-moon).",
        "symptoms": "Reddish discoloration of the lunula area",
        "treatment": "Evaluating and treating underlying systemic disease",
        "severity": "Moderate",
        "icon": "🔴"
    },
    "splinter hemorrhage": {
        "description": "Tiny blood clots running vertically under the nails.",
        "symptoms": "Thin reddish-brown lines under the nails",
        "treatment": "Usually resolves; evaluate for endocarditis if recurrent",
        "severity": "Mild to Severe",
        "icon": "🩸"
    },
    "terry_s nail": {
        "description": "Nails appear mostly white with a narrow pink band.",
        "symptoms": "White nails with dark band at tip, ground glass appearance",
        "treatment": "Managing underlying liver disease or diabetes",
        "severity": "Moderate to Severe",
        "icon": "🏥"
    },
    "white nail": {
        "description": "Complete whitening of the nail plate.",
        "symptoms": "Entirely white nail appearance",
        "treatment": "Treating underlying hepatic or renal conditions",
        "severity": "Moderate",
        "icon": "⬜"
    },
    "yellow nails": {
        "description": "Yellow discoloration of nails, often thickened.",
        "symptoms": "Yellow-green discoloration, thickened, slow-growing nails",
        "treatment": "Vitamin E, antifungals if infected, treating lymphedema",
        "severity": "Moderate",
        "icon": "💛"
    },
    "Normal": {
        "description": "Healthy nails with no signs of disease.",
        "symptoms": "Smooth, uniform color, no spots or discoloration",
        "treatment": "Maintain good nail hygiene and balanced diet",
        "severity": "None",
        "icon": "✅"
    }
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/nail')
def nail():
    return render_template('nailhome.html')

@app.route('/search')
def search():
    query = request.args.get('q', '').lower()
    results = []
    for name, info in disease_info.items():
        if query in name.lower() or query in info['description'].lower():
            results.append({"name": name, "info": info})
    return render_template('search.html', query=query, results=results)

@app.route('/disease/<name>')
def disease_detail(name):
    info = disease_info.get(name, None)
    return render_template('disease_detail.html', name=name, info=info)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('nail'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('nail'))

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = round(np.max(prediction) * 100, 2)

    # Get top 3 predictions
    top3_indices = np.argsort(prediction[0])[-3:][::-1]
    top3 = []
    for idx in top3_indices:
        top3.append({
            "name": class_names[idx],
            "confidence": round(prediction[0][idx] * 100, 2)
        })

    info = disease_info.get(predicted_class, {
        "description": "No additional information available.",
        "symptoms": "N/A",
        "treatment": "Consult a dermatologist.",
        "severity": "Unknown",
        "icon": "❓"
    })

    return render_template(
        'nailpred.html',
        prediction=predicted_class,
        confidence=confidence,
        image=filepath,
        info=info,
        top3=top3
    )

@app.route('/submit-feedback', methods=['POST'])
def submit_feedback():
    name = request.form.get('name')
    email = request.form.get('email')
    message = request.form.get('message')
    rating = request.form.get('rating')
    print(f"Feedback from {name} ({email}): {message} | Rating: {rating}")
    return redirect(url_for('about', feedback='success'))

if __name__ == "__main__":
    app.run(debug=True)