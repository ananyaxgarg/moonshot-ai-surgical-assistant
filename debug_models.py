import requests
import os

API_KEY = os.getenv("GEMINI_API_KEY", "")
url = "https://generativelanguage.googleapis.com/v1beta/models"

try:
    response = requests.get(url, headers={"x-goog-api-key": API_KEY}, timeout=10)
    if response.status_code == 200:
        print("✅ SUCCESS! Connected to Google AI.")
        models = response.json().get('models', [])
        print(f"Found {len(models)} models available:")
        for m in models:
            if 'generateContent' in m.get('supportedGenerationMethods', []):
                print(f"  - {m['name']}")
    else:
        print(f"❌ API Error {response.status_code}: {response.text}")
except Exception as e:
    print(f"❌ Connection Failed: {e}")
