# app.py
import os, json
import streamlit as st
from io import BytesIO
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from geopy.geocoders import Nominatim
from openai import OpenAI

# =========================
# 🔑 Initialize OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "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"))

# =========================
# 🔹 Functions (from your Colab)

def llm_parse_to_task(user_text, user_lang="en"):
    prompt = f"""
You are a helpful assistant. Convert the user's request into JSON with these fields:
- intent
- aoi_text
- date_start
- date_end
- index

Return ONLY valid JSON. User language is {user_lang}.
User query: \"\"\"{user_text}\"\"\"
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":"You return only JSON."},
                      {"role":"user","content":prompt}],
            max_tokens=200,
            temperature=0.0,
        )
        task = json.loads(response.choices[0].message.content.strip())
    except Exception:
        task = {
            "intent":"crop_health",
            "aoi_text":"East Godavari, Andhra Pradesh",
            "date_start":"2025-08-12",
            "date_end":"2025-08-18",
            "index":"NDVI"
        }
    return task


geolocator = Nominatim(user_agent="dreamsat-demo")

def aoi_text_to_bbox(aoi_text, box_km=10):
    loc = geolocator.geocode(aoi_text, timeout=10)
    if loc is None:
        return [82.0, 16.5, 82.5, 17.5]
    lat, lon = loc.latitude, loc.longitude
    deg_k = box_km / 111.0
    return [lon - deg_k, lat - deg_k, lon + deg_k, lat + deg_k]


def validate_task(task):
    allowed_indexes = ["NDVI", "RAIN", "TEMP"]
    if task.get('index') not in allowed_indexes:
        task['index'] = "NDVI"
    return task


def simulated_ndvi(aoi_bbox):
    arr = np.clip(0.45 + 0.15*np.random.randn(256,256), 0, 1)
    mean = float(arr.mean())
    std = float(arr.std())
    plt.figure(figsize=(4,4))
    plt.imshow(arr, cmap='RdYlGn', vmin=0, vmax=1)
    plt.axis('off')
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return buf, mean, std


def llm_explain_stats(stats, index, user_lang="en"):
    mean = stats.get('mean', 0.5)
    std = stats.get('std', 0.05)

    prompt = f"""
You are an assistant. Explain these satellite results in one short paragraph in {user_lang}.
Index: {index}
Mean: {mean:.2f}
Std: {std:.2f}

Return a short recommendation sentence for a farmer 
(e.g., 'Irrigate', 'Monitor', 'No action'), and keep it simple.
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception:
        # fallback multilingual rules
        if mean < 0.3:
            if user_lang.lower().startswith("te"):
                return "తక్కువ వృక్ష కవచం. సలహా: నీరుపోసండి."
            elif user_lang.lower().startswith("hi"):
                return "कम वनस्पति। सलाह: सिंचाई करें।"
            elif user_lang.lower().startswith("ta"):
                return "குறைந்த தாவரங்கள். பரிந்துரை: பாசனம் செய்யவும்."
            else:
                return "Low vegetation. Recommendation: Irrigate."
        elif mean < 0.6:
            if user_lang.lower().startswith("te"):
                return "మధ్యస్థ వృక్ష కవచం. సలహా: గమనించండి."
            elif user_lang.lower().startswith("hi"):
                return "मध्यम वनस्पति। सलाह: निगरानी करें।"
            elif user_lang.lower().startswith("ta"):
                return "மிதமான தாவரங்கள். பரிந்துரை: கண்காணிக்கவும்."
            else:
                return "Moderate vegetation. Recommendation: Monitor."
        else:
            if user_lang.lower().startswith("te"):
                return "ఆరోగ్యకరమైన వృక్ష కవచం. సలహా: చర్య అవసరం లేదు."
            elif user_lang.lower().startswith("hi"):
                return "स्वस्थ वनस्पति। सलाह: कोई कार्रवाई आवश्यक नहीं।"
            elif user_lang.lower().startswith("ta"):
                return "ஆரோக்கியமான தாவரங்கள். பரிந்துரை: எந்த நடவடிக்கையும் தேவையில்லை."
            else:
                return "Healthy vegetation. Recommendation: No action."

# =========================
# 🎨 Streamlit UI

st.set_page_config(page_title="DreamSat Translator MVP", layout="centered", page_icon="🛰️")
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>🚀 DreamSat Translator — Hackathon MVP</h1>", unsafe_allow_html=True)
st.caption("🌍 Multilingual Satellite Query & Translation System")

with st.sidebar:
    st.image("https://res.cloudinary.com/de0zbi6aj/image/upload/v1757877560/ChatGPT_Image_Sep_15_2025_12_48_57_AM_dkrcbe.png", width=100)
    st.markdown("### 🌐 Select Language")
    lang = st.selectbox("", ["English","Telugu","Hindi"])
    st.markdown("---")
    st.info("👩‍💻 Built for OpenAI × NxtWave Hackathon")

query = st.text_input("💡 Ask a satellite question:", "Show crop health in East Godavari last week")

if st.button("Run Analysis 🚀"):
    with st.spinner("🔎 Understanding your request..."):
        task = llm_parse_to_task(query, user_lang=lang)
        task = validate_task(task)
        bbox = aoi_text_to_bbox(task['aoi_text'])

    with st.spinner("🛰️ Fetching satellite data..."):
        buf, mean, std = simulated_ndvi(bbox)
        st.image(buf, caption="Simulated NDVI Map", use_column_width=True)

    with st.spinner("🧠 Generating Explanation..."):
        stats = {"mean": mean, "std": std}
        explanation = llm_explain_stats(stats, task['index'], user_lang=lang)

    st.success("✅ Analysis Complete")
    st.markdown("### 📊 Insights for Farmers")
    st.markdown(f"<div style='background:#f0f9f0;padding:15px;border-radius:10px;font-size:18px;'>{explanation}</div>", unsafe_allow_html=True)
    st.markdown("### 🔎 Parsed Task JSON")
    st.json(task)

