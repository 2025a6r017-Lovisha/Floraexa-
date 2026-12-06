
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

app = FastAPI()
templates = Jinja2Templates(directory="templates")


# =====================================
# LOAD CNN MODEL
# =====================================

MODEL_PATH = "models/plant_disease_efficientnet.keras"
model = tf.keras.models.load_model(MODEL_PATH)

print("Floraexa CNN model loaded!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)


# =====================================
# LOAD CLASS NAMES
# =====================================

CLASS_NAMES_PATH = "models/class_names.txt"

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = [
        line.strip().split(": ", 1)[1]
        for line in f
        if ": " in line
    ]

print("Number of classes:", len(class_names))


# =====================================
# SCIENTIFIC NAMES
# =====================================

SCIENTIFIC_NAMES = {
    "Apple": "Malus domestica",
    "Blueberry": "Vaccinium corymbosum",
    "Cherry (including sour)": "Prunus spp.",
    "Corn (maize)": "Zea mays",
    "Grape": "Vitis vinifera",
    "Orange": "Citrus sinensis",
    "Peach": "Prunus persica",
    "Pepper bell": "Capsicum annuum",
    "Potato": "Solanum tuberosum",
    "Raspberry": "Rubus idaeus",
    "Soybean": "Glycine max",
    "Squash": "Cucurbita pepo",
    "Strawberry": "Fragaria × ananassa",
    "Tomato": "Solanum lycopersicum"
}


# =====================================
# DISEASE INFORMATION
# =====================================

DISEASE_INFO = {
    "Apple scab": {
        "about": "Apple scab is a fungal disease affecting apple leaves and fruits.",
        "symptoms": "Olive-green or dark spots may appear on leaves.",
        "prevention": "Remove fallen infected leaves and maintain good airflow."
    },

    "Black rot": {
        "about": "Black rot is a fungal disease that can affect fruit plants.",
        "symptoms": "Dark spots and damaged plant tissue may appear.",
        "prevention": "Remove infected plant material and keep the growing area clean."
    },

    "Powdery mildew": {
        "about": "Powdery mildew is a fungal disease affecting plant leaves.",
        "symptoms": "White powder-like patches may appear on leaves.",
        "prevention": "Provide proper spacing and airflow around plants."
    },

    "Common rust": {
        "about": "Common rust is a fungal disease affecting corn plants.",
        "symptoms": "Small reddish-brown spots may appear on leaves.",
        "prevention": "Inspect plants regularly and use suitable resistant varieties."
    },

    "Northern Leaf Blight": {
        "about": "Northern Leaf Blight is a fungal disease affecting corn.",
        "symptoms": "Long grey-green or brown lesions may develop on leaves.",
        "prevention": "Maintain crop hygiene and use resistant varieties."
    },

    "Bacterial spot": {
        "about": "Bacterial spot can affect leaves and fruits.",
        "symptoms": "Small dark spots may develop on leaves.",
        "prevention": "Use clean gardening tools and avoid handling wet plants."
    },

    "Early blight": {
        "about": "Early blight is a fungal disease commonly affecting tomato and potato plants.",
        "symptoms": "Brown spots with circular ring patterns may appear on leaves.",
        "prevention": "Remove affected leaves, avoid overhead watering and maintain proper spacing."
    },

    "Late blight": {
        "about": "Late blight can spread quickly in favourable wet conditions.",
        "symptoms": "Dark patches and pale or yellow areas may appear on leaves.",
        "prevention": "Avoid prolonged leaf wetness and remove infected plant material."
    },

    "Leaf Mold": {
        "about": "Leaf mold is a fungal disease commonly affecting tomato leaves.",
        "symptoms": "Yellow patches may appear on upper leaf surfaces.",
        "prevention": "Improve ventilation and avoid excessive moisture."
    },

    "Septoria leaf spot": {
        "about": "Septoria leaf spot is a fungal disease affecting tomato plants.",
        "symptoms": "Small circular spots with dark borders may appear on leaves.",
        "prevention": "Remove infected leaves and avoid watering directly onto foliage."
    },

    "Target Spot": {
        "about": "Target spot is a fungal disease affecting tomato plants.",
        "symptoms": "Circular brown spots with concentric rings may develop.",
        "prevention": "Maintain good airflow and remove infected leaves."
    },

    "Tomato Yellow Leaf Curl Virus": {
        "about": "This viral disease affects tomato plant growth.",
        "symptoms": "Leaves may curl upward, become yellow and show reduced growth.",
        "prevention": "Control whiteflies and use suitable resistant varieties."
    },

    "Tomato mosaic virus": {
        "about": "Tomato mosaic virus is a viral disease affecting tomato plants.",
        "symptoms": "Leaves may show light and dark green mosaic patterns.",
        "prevention": "Clean tools regularly and seek expert advice about suspected infection."
    },

    "No Disease Detected": {
        "about": "The model classified the uploaded leaf as healthy.",
        "symptoms": "No disease was identified by the model prediction.",
        "prevention": "Continue proper watering, suitable sunlight and regular plant inspection."
    }
}


# =====================================
# HOME PAGE
# =====================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# =====================================
# DISEASE INFORMATION PAGE
# =====================================

@app.get("/disease-info", response_class=HTMLResponse)
async def disease_info(request: Request):

    plant_species = request.query_params.get("plant", "Unknown")
    disease_status = request.query_params.get(
        "disease", "Information not available"
    )

    scientific_name = SCIENTIFIC_NAMES.get(
        plant_species, "Not available"
    )

    information = DISEASE_INFO.get(
        disease_status,
        {
            "about": "The model has predicted this possible plant disease. Further examination may be required.",
            "symptoms": "Symptoms depend on the specific disease. Check the leaf for unusual spots or colour changes.",
            "prevention": "Maintain proper watering, suitable sunlight and clean gardening tools. Seek expert advice before treatment."
        }
    )

    return templates.TemplateResponse(
        request=request,
        name="disease_info.html",
        context={
            "plant_species": plant_species,
            "scientific_name": scientific_name,
            "disease_status": disease_status,
            "about": information["about"],
            "symptoms": information["symptoms"],
            "prevention": information["prevention"]
        }
    )


# =====================================
# IMAGE PREDICTION
# =====================================

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        await file.close()
        return HTMLResponse(
            "Please upload a valid image.",
            status_code=400
        )

    try:
        image = Image.open(file.file).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        if len(predictions) != len(class_names):
            raise ValueError("Model output and class names do not match.")

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index]) * 100

        predicted_label = class_names[predicted_index]

        parts = predicted_label.split("___", 1)

        if len(parts) == 2:
            plant_species = (
                parts[0]
                .replace("_", " ")
                .replace(",", "")
                .strip()
            )

            disease_name = (
                parts[1]
                .replace("_", " ")
                .replace(",", "")
                .strip()
            )
        else:
            plant_species = "Unknown"
            disease_name = predicted_label.replace("_", " ").strip()

        if "healthy" in disease_name.lower():
            disease_status = "No Disease Detected"
        else:
            disease_status = disease_name

        scientific_name = SCIENTIFIC_NAMES.get(
            plant_species, "Not available"
        )

        # Confidence level
        if confidence < 50:
            confidence_level = "Low Confidence"
            confidence_message = (
                "The prediction is uncertain. Please upload a clearer "
                "leaf image and verify the result with an expert."
            )

        elif confidence <= 75:
            confidence_level = "Moderate Confidence"
            confidence_message = (
                "The model shows a moderate prediction score. "
                "Further verification is recommended."
            )

        else:
            confidence_level = "Higher Model Confidence"
            confidence_message = (
                "The model gives a higher prediction score. "
                "This is still not a confirmed diagnosis."
            )

        print("Plant:", plant_species)
        print("Scientific name:", scientific_name)
        print("Disease:", disease_status)
        print("Confidence:", round(confidence, 2), "%")
        print("Confidence level:", confidence_level)

        return templates.TemplateResponse(
            request=request,
            name="result.html",
            context={
                "plant_species": plant_species,
                "scientific_name": scientific_name,
                "disease_status": disease_status,
                "confidence": round(confidence, 2),
                "confidence_level": confidence_level,
                "confidence_message": confidence_message
            }
        )

    except (UnidentifiedImageError, OSError):
        return HTMLResponse(
            "The uploaded file could not be opened as an image.",
            status_code=400
        )

    except Exception as e:
        print("Prediction error:", e)
        return HTMLResponse(
            "Could not process the image. Please try again.",
            status_code=500
        )

    finally:
        await file.close()
