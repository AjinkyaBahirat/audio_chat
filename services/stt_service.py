"""
Speech-to-Text service using Groq's Whisper API.
Uses HTTP API for better format handling.
"""
import httpx
import tempfile
import os
from config import config, LLMProvider


class STTService:
    """Speech-to-Text service using Groq Whisper via HTTP API."""
    
    STT_API_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
    
    def __init__(self):
        self.api_key = config.GROQ_API_KEY
        self.model = config.GROQ_STT_MODEL
            
    async def transcribe(self, audio_data: bytes, filename: str = "audio.webm") -> str:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Raw audio bytes
            filename: Filename with extension for format detection
            
        Returns:
            Transcribed text
        """
        if not self.api_key:
            raise ValueError("STT service requires Groq API key")
        
        # Determine content type from filename
        ext = filename.split('.')[-1].lower() if '.' in filename else 'webm'
        content_types = {
            'webm': 'audio/webm',
            'wav': 'audio/wav',
            'mp3': 'audio/mpeg',
            'ogg': 'audio/ogg',
            'm4a': 'audio/mp4',
            'flac': 'audio/flac'
        }
        content_type = content_types.get(ext, 'audio/webm')
        
        # Use multipart form upload
        async with httpx.AsyncClient() as client:
            files = {
                'file': (filename, audio_data, content_type)
            }
            data = {
                'model': self.model,
                'response_format': 'text'
            }
            
            response = await client.post(
                self.STT_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}"
                },
                files=files,
                data=data,
                timeout=30.0
            )
            
            if response.status_code != 200:
                error_detail = response.text
                raise ValueError(f"Transcription failed: {error_detail}")
                
            return response.text.strip()
    
    async def transcribe_with_details(self, audio_data: bytes, filename: str = "audio.webm") -> dict:
        """
        Transcribe audio with detailed response including timestamps.
        """
        if not self.api_key:
            raise ValueError("STT service requires Groq API key")
        
        ext = filename.split('.')[-1].lower() if '.' in filename else 'webm'
        content_types = {
            'webm': 'audio/webm',
            'wav': 'audio/wav',
            'mp3': 'audio/mpeg',
            'ogg': 'audio/ogg',
        }
        content_type = content_types.get(ext, 'audio/webm')
            
        async with httpx.AsyncClient() as client:
            files = {
                'file': (filename, audio_data, content_type)
            }
            data = {
                'model': self.model,
                'response_format': 'verbose_json'
            }
            
            response = await client.post(
                self.STT_API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}"
                },
                files=files,
                data=data,
                timeout=30.0
            )
            
            if response.status_code != 200:
                error_detail = response.text
                raise ValueError(f"Transcription failed: {error_detail}")
            
            result = response.json()
            return {
                "text": result.get("text", ""),
                "language": result.get("language"),
                "duration": result.get("duration")
            }


# Singleton instance
stt_service = STTService()
