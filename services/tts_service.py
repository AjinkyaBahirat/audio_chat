"""
Text-to-Speech service supporting multiple providers:
1. Groq Orpheus (Requires API key and terms acceptance)
2. Edge-TTS (Free, high-quality, no key required)
"""
import httpx
import edge_tts
import io
from typing import AsyncGenerator

from config import config


class TTSService:
    """Text-to-Speech service with support for Groq and Edge-TTS."""
    
    # Available voices for Orpheus English TTS
    GROQ_VOICES = [
        "autumn", "diana", "hannah", "austin", "daniel", "troy"
    ]
    
    TTS_API_URL = "https://api.groq.com/openai/v1/audio/speech"
    
    def __init__(self):
        self.api_key = config.GROQ_API_KEY
        self.provider = config.TTS_PROVIDER.lower()
        
        # Default voice setup
        if self.provider == "groq":
            voice = config.GROQ_TTS_VOICE.lower() if config.GROQ_TTS_VOICE else "hannah"
            self.default_voice = voice if voice in self.GROQ_VOICES else "hannah"
        else:
            self.default_voice = config.EDGE_TTS_VOICE or "en-US-AvaNeural"
            
        self.groq_model = "canopylabs/orpheus-v1-english"
        
    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        """
        Convert text to speech audio.
        """
        if self.provider == "groq":
            return await self._synthesize_groq(text, voice)
        else:
            return await self._synthesize_edge(text, voice)
            
    async def synthesize_stream(
        self, text: str, voice: str | None = None
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream synthesized speech audio.
        """
        if self.provider == "groq":
            async for chunk in self._synthesize_stream_groq(text, voice):
                yield chunk
        else:
            async for chunk in self._synthesize_stream_edge(text, voice):
                yield chunk

    # --- Groq Implementation ---

    async def _synthesize_groq(self, text: str, voice: str | None = None) -> bytes:
        if not self.api_key:
            raise ValueError("Groq TTS requires an API key. Please set GROQ_API_KEY or switch TTS_PROVIDER to 'edge'.")
            
        voice = voice or self.default_voice
        async with httpx.AsyncClient() as client:
            response = await client.post(
                self.TTS_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.groq_model,
                    "input": text,
                    "voice": voice,
                    "response_format": "wav"
                },
                timeout=60.0
            )
            if response.status_code == 400 and "model_terms_required" in response.text:
                raise ValueError("Groq Orpheus requires accepting terms at https://console.groq.com/docs/text-to-speech/orpheus")
            response.raise_for_status()
            return response.content
            
    async def _synthesize_stream_groq(self, text: str, voice: str | None = None) -> AsyncGenerator[bytes, None]:
        if not self.api_key:
            raise ValueError("Groq TTS requires an API key.")
            
        voice = voice or self.default_voice
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                self.TTS_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.groq_model,
                    "input": text,
                    "voice": voice,
                    "response_format": "wav"
                },
                timeout=60.0
            ) as response:
                if response.status_code == 400:
                    body = await response.aread()
                    if b"model_terms_required" in body:
                        raise ValueError("Groq Orpheus requires accepting terms at https://console.groq.com/docs/text-to-speech/orpheus")
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    yield chunk

    # --- Edge-TTS Implementation ---

    async def _synthesize_edge(self, text: str, voice: str | None = None) -> bytes:
        voice = voice or self.default_voice
        communicate = edge_tts.Communicate(text, voice)
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data

    async def _synthesize_stream_edge(self, text: str, voice: str | None = None) -> AsyncGenerator[bytes, None]:
        voice = voice or self.default_voice
        communicate = edge_tts.Communicate(text, voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]
            
    def list_voices(self) -> list[str]:
        """Get list of available voices based on current provider."""
        if self.provider == "groq":
            return self.GROQ_VOICES
        else:
            # We could list all edge-tts voices but it's a huge list. 
            # Returning a subset or just the config one.
            return [self.default_voice, "en-US-AvaNeural", "en-US-AndrewNeural", "en-GB-SoniaNeural"]


# Singleton instance
tts_service = TTSService()
