"""Test script to debug TTS API"""
import httpx
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
print(f"API Key found: {bool(api_key)}")
print(f"API Key prefix: {api_key[:20]}..." if api_key else "No key")

url = "https://api.groq.com/openai/v1/audio/speech"
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}
payload = {
    "model": "canopylabs/orpheus-v1-english",
    "input": "Hello, this is a test.",
    "voice": "hannah",
    "response_format": "wav"
}

print(f"\nTesting TTS API...")
print(f"URL: {url}")
print(f"Payload: {payload}")

try:
    response = httpx.post(url, headers=headers, json=payload, timeout=30)
    print(f"\nStatus Code: {response.status_code}")
    if response.status_code == 200:
        print(f"Success! Audio size: {len(response.content)} bytes")
        with open("test_audio.wav", "wb") as f:
            f.write(response.content)
        print("Saved to test_audio.wav")
    else:
        print(f"Error Response: {response.text}")
except Exception as e:
    print(f"Exception: {e}")
