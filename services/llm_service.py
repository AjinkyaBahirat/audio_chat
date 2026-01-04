"""
LLM service with support for Groq and Ollama.
Auto-selects provider based on environment configuration.
"""
import uuid
from typing import AsyncGenerator
from collections import defaultdict

import httpx
from groq import Groq

from config import config, LLMProvider
from models import ChatMessage


class LLMService:
    """LLM chat service with Groq and Ollama support."""
    
    SYSTEM_PROMPT = """You are a friendly and helpful voice assistant. 
Keep your responses concise and conversational since they will be spoken aloud.
Avoid using markdown, bullet points, or special formatting.
Respond naturally as if having a spoken conversation."""
    
    def __init__(self):
        self.provider = config.get_llm_provider()
        self.conversations: dict[str, list[ChatMessage]] = defaultdict(list)
        
        if self.provider == LLMProvider.GROQ:
            self.groq_client = Groq(api_key=config.GROQ_API_KEY)
        else:
            self.groq_client = None
            
    def _get_conversation_messages(self, conversation_id: str) -> list[dict]:
        """Get conversation history as list of message dicts."""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        
        # Get last N turns
        history = self.conversations[conversation_id]
        max_turns = config.MAX_CONVERSATION_TURNS * 2  # Each turn = user + assistant
        recent_history = history[-max_turns:] if len(history) > max_turns else history
        
        for msg in recent_history:
            messages.append({"role": msg.role, "content": msg.content})
            
        return messages
    
    def _add_to_conversation(self, conversation_id: str, role: str, content: str):
        """Add a message to conversation history."""
        self.conversations[conversation_id].append(
            ChatMessage(role=role, content=content)
        )
        
    async def chat(self, message: str, conversation_id: str | None = None) -> tuple[str, str]:
        """
        Send a message and get a response.
        
        Args:
            message: User message
            conversation_id: Optional conversation ID for context
            
        Returns:
            Tuple of (response_text, conversation_id)
        """
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
            
        # Add user message to history
        self._add_to_conversation(conversation_id, "user", message)
        messages = self._get_conversation_messages(conversation_id)
        
        if self.provider == LLMProvider.GROQ:
            response = await self._chat_groq(messages)
        else:
            response = await self._chat_ollama(messages)
            
        # Add assistant response to history
        self._add_to_conversation(conversation_id, "assistant", response)
        
        return response, conversation_id
    
    async def chat_stream(
        self, message: str, conversation_id: str | None = None
    ) -> AsyncGenerator[tuple[str, str], None]:
        """
        Stream a chat response.
        
        Yields:
            Tuples of (text_chunk, conversation_id)
        """
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
            
        self._add_to_conversation(conversation_id, "user", message)
        messages = self._get_conversation_messages(conversation_id)
        
        full_response = ""
        
        if self.provider == LLMProvider.GROQ:
            async for chunk in self._stream_groq(messages):
                full_response += chunk
                yield chunk, conversation_id
        else:
            async for chunk in self._stream_ollama(messages):
                full_response += chunk
                yield chunk, conversation_id
                
        self._add_to_conversation(conversation_id, "assistant", full_response)
    
    async def _chat_groq(self, messages: list[dict]) -> str:
        """Chat using Groq API."""
        response = self.groq_client.chat.completions.create(
            model=config.GROQ_LLM_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )
        return response.choices[0].message.content
    
    async def _stream_groq(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        """Stream response from Groq API."""
        stream = self.groq_client.chat.completions.create(
            model=config.GROQ_LLM_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=500,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    async def _chat_ollama(self, messages: list[dict]) -> str:
        """Chat using Ollama API."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{config.OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": config.OLLAMA_MODEL,
                    "messages": messages,
                    "stream": False
                },
                timeout=60.0
            )
            response.raise_for_status()
            return response.json()["message"]["content"]
    
    async def _stream_ollama(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        """Stream response from Ollama API."""
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{config.OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": config.OLLAMA_MODEL,
                    "messages": messages,
                    "stream": True
                },
                timeout=60.0
            ) as response:
                async for line in response.aiter_lines():
                    if line:
                        import json
                        data = json.loads(line)
                        if "message" in data and "content" in data["message"]:
                            yield data["message"]["content"]
    
    def clear_conversation(self, conversation_id: str):
        """Clear conversation history."""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]


# Singleton instance
llm_service = LLMService()
