"""
Configuration management with auto-detection of LLM provider based on env keys.
"""
import os
from enum import Enum
from dotenv import load_dotenv

load_dotenv()


class LLMProvider(Enum):
    GROQ = "groq"
    OLLAMA = "ollama"


class Config:
    """Application configuration loaded from environment variables."""
    
    # TTS settings
    TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "edge")
    
    # Groq settings
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    GROQ_LLM_MODEL: str = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
    GROQ_STT_MODEL: str = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
    GROQ_TTS_MODEL: str = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
    GROQ_TTS_VOICE: str = os.getenv("GROQ_TTS_VOICE", "hannah")
    
    # Edge TTS settings
    EDGE_TTS_VOICE: str = os.getenv("EDGE_TTS_VOICE", "en-US-AvaNeural")
    
    # Ollama settings
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    
    # Conversation settings
    MAX_CONVERSATION_TURNS: int = int(os.getenv("MAX_CONVERSATION_TURNS", "10"))
    
    @classmethod
    def get_llm_provider(cls) -> LLMProvider:
        """
        Auto-detect LLM provider based on available API keys.
        Priority: Groq > Ollama
        """
        if cls.GROQ_API_KEY and cls.GROQ_API_KEY != "your_groq_api_key_here":
            return LLMProvider.GROQ
        return LLMProvider.OLLAMA
    
    @classmethod
    def validate(cls) -> tuple[bool, str]:
        """Validate configuration and return status with message."""
        provider = cls.get_llm_provider()
        
        if provider == LLMProvider.GROQ:
            if not cls.GROQ_API_KEY:
                return False, "GROQ_API_KEY is not set"
            return True, f"Using Groq with model: {cls.GROQ_LLM_MODEL}"
        
        # For Ollama, we can't validate until we try to connect
        return True, f"Using Ollama at: {cls.OLLAMA_BASE_URL}"


# Singleton config instance
config = Config()
