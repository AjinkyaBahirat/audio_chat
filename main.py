"""
Real-Time Audio Chatbot API

FastAPI application with WebSocket support for real-time voice conversations.
Uses Groq for STT, LLM, and TTS with automatic fallback to Ollama for LLM.
"""
import base64
import json
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from config import config, LLMProvider
from models import ChatRequest, ChatResponse, TranscriptionResponse, TTSRequest, ProviderInfo
from services.stt_service import stt_service
from services.llm_service import llm_service
from services.tts_service import tts_service


class AudioSequencer:
    """Ensures audio chunks are sent to the client in the correct sequential order."""
    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.next_index = 0
        self.pending_chunks = {}  # index -> (audio_data, text)
        self.lock = asyncio.Lock()

    async def push(self, index: int, text: str):
        """Synthesize text and queue it for ordered delivery."""
        try:
            audio_data = b""
            async for chunk in tts_service.synthesize_stream(text):
                audio_data += chunk
            
            if not audio_data:
                # Still push to maintain sequence index if synthesis failed or returned empty
                async with self.lock:
                    self.pending_chunks[index] = (b"", text)
                    await self._process_queue()
                return

            async with self.lock:
                self.pending_chunks[index] = (audio_data, text)
                await self._process_queue()
        except Exception as e:
            print(f"TTS push failed for index {index}: {e}")
            # Ensure sequence isn't blocked on error
            async with self.lock:
                if index not in self.pending_chunks:
                    self.pending_chunks[index] = (b"", text)
                    await self._process_queue()

    async def _process_queue(self):
        """Send all chunks that are now in order."""
        while self.next_index in self.pending_chunks:
            audio_data, text = self.pending_chunks.pop(self.next_index)
            if audio_data:
                await self.websocket.send_json({
                    "type": "audio_chunk",
                    "data": base64.b64encode(audio_data).decode(),
                    "text": text
                })
            self.next_index += 1


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    is_valid, message = config.validate()
    provider = config.get_llm_provider()
    print(f"\n🎙️  Audio Chatbot Starting...")
    print(f"📡 Provider: {provider.value.upper()}")
    print(f"ℹ️  {message}")
    
    if provider == LLMProvider.GROQ:
        print(f"🗣️  STT Model: {config.GROQ_STT_MODEL}")
        print(f"🤖 LLM Model: {config.GROQ_LLM_MODEL}")
    else:
        print(f"🤖 Ollama Model: {config.OLLAMA_MODEL}")
        print(f"⚠️  Note: STT requires Groq API key")
        
    if config.TTS_PROVIDER == "groq":
        print(f"🔊 TTS Provider: GROQ ({config.GROQ_TTS_MODEL}) - Voice: {config.GROQ_TTS_VOICE}")
    else:
        print(f"🔊 TTS Provider: EDGE (Free) - Voice: {config.EDGE_TTS_VOICE}")
    
    print(f"\n🌐 Open http://localhost:8000 in your browser\n")
    
    yield
    
    # Shutdown
    print("\n👋 Shutting down Audio Chatbot...")


app = FastAPI(
    title="Audio Chatbot API",
    description="Real-time voice conversation API with streaming audio support",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for web client
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Transcription", "X-Response", "X-Conversation-Id"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


# ============ HTTP Endpoints ============

@app.get("/")
async def root():
    """Serve the web client."""
    return FileResponse("static/index.html")


@app.get("/api/info")
async def get_info():
    """Get current provider information."""
    provider = config.get_llm_provider()
    model = config.GROQ_LLM_MODEL if provider == LLMProvider.GROQ else config.OLLAMA_MODEL
    _, status = config.validate()
    
    return {
        "provider": provider.value,
        "model": model,
        "status": status,
        "tts_provider": config.TTS_PROVIDER,
        "tts_voice": config.GROQ_TTS_VOICE if config.TTS_PROVIDER == "groq" else config.EDGE_TTS_VOICE
    }


@app.get("/api/voices")
async def list_voices() -> list[str]:
    """Get list of available TTS voices."""
    return tts_service.list_voices()


@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)) -> TranscriptionResponse:
    """
    Transcribe uploaded audio file to text.
    Supports: FLAC, MP3, MP4, MPEG, M4A, OGG, WAV, WebM
    """
    if config.get_llm_provider() != LLMProvider.GROQ:
        raise HTTPException(400, "STT requires Groq API key")
    
    audio_data = await audio.read()
    text = await stt_service.transcribe(audio_data, audio.filename or "audio.webm")
    
    return TranscriptionResponse(text=text)


@app.post("/api/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    """Text-based chat endpoint."""
    response, conv_id = await llm_service.chat(request.message, request.conversation_id)
    return ChatResponse(response=response, conversation_id=conv_id)


@app.post("/api/tts")
async def text_to_speech(request: TTSRequest):
    """
    Convert text to speech audio.
    Returns WAV audio file.
    """
    if not config.GROQ_API_KEY:
        raise HTTPException(400, "TTS requires Groq API key")
    
    async def audio_stream():
        async for chunk in tts_service.synthesize_stream(request.text, request.voice):
            yield chunk
    
    return StreamingResponse(
        audio_stream(),
        media_type="audio/wav",
        headers={"Content-Disposition": "inline; filename=response.wav"}
    )


@app.post("/api/voice-chat")
async def voice_chat(audio: UploadFile = File(...), conversation_id: str | None = None):
    """
    Complete voice chat: Audio in → Text → LLM → Audio out
    Returns streaming audio response.
    """
    if not config.GROQ_API_KEY:
        raise HTTPException(400, "Voice chat requires Groq API key")
    
    # 1. Transcribe audio
    audio_data = await audio.read()
    user_text = await stt_service.transcribe(audio_data, audio.filename or "audio.webm")
    
    # 2. Get LLM response
    response_text, conv_id = await llm_service.chat(user_text, conversation_id)
    
    # 3. Convert to speech and stream
    async def audio_stream():
        async for chunk in tts_service.synthesize_stream(response_text):
            yield chunk
    
    return StreamingResponse(
        audio_stream(),
        media_type="audio/wav",
        headers={
            "Content-Disposition": "inline; filename=response.wav",
            "X-Transcription": base64.b64encode(user_text.encode()).decode(),
            "X-Response": base64.b64encode(response_text.encode()).decode(),
            "X-Conversation-Id": conv_id
        }
    )


# ============ WebSocket Endpoint ============

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time voice conversation.
    
    Protocol:
    - Client sends: {"type": "audio", "data": "<base64 audio>", "conversation_id": "..."}
    - Server sends: {"type": "transcription", "text": "..."}
    - Server sends: {"type": "response", "text": "..."}
    - Server sends: {"type": "audio", "data": "<base64 audio>"}
    - Server sends: {"type": "done", "conversation_id": "..."}
    """
    await websocket.accept()
    conversation_id = None
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message.get("type") == "audio":
                # Decode audio
                audio_data = base64.b64decode(message["data"])
                conversation_id = message.get("conversation_id", conversation_id)
                mime_type = message.get("mime_type", "audio/webm")
                
                # Determine extension from mime type
                ext = "webm"
                if "ogg" in mime_type: ext = "ogg"
                elif "mp4" in mime_type: ext = "mp4"
                elif "mpeg" in mime_type: ext = "mp3"
                elif "wav" in mime_type: ext = "wav"
                
                # Check for empty/too small audio (at least 1KB)
                if len(audio_data) < 1024:
                    print(f"Skipping tiny audio: {len(audio_data)} bytes")
                    continue

                # 1. Transcribe
                try:
                    user_text = await stt_service.transcribe(audio_data, filename=f"audio.{ext}")
                    await websocket.send_json({
                        "type": "transcription",
                        "text": user_text
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "error",
                        "message": f"Transcription failed: {str(e)}"
                    })
                    continue
                
                # 2. Get LLM response (streaming) and process sentences concurrently
                full_response = ""
                sentence_buffer = ""
                sequencer = AudioSequencer(websocket)
                sentence_index = 0
                
                # Sentence terminators for splitting (improved logic)
                # We want to split on .!? followed by space or newline, or just newline
                import re
                sentence_pattern = re.compile(r'([.!?]+[\s\n]+|\n+)')

                async for chunk, conv_id in llm_service.chat_stream(user_text, conversation_id):
                    full_response += chunk
                    sentence_buffer += chunk
                    
                    # Stream text chunk immediately
                    await websocket.send_json({
                        "type": "response_chunk",
                        "text": chunk
                    })
                    
                    # Check for sentence end in buffer
                    matches = list(sentence_pattern.finditer(sentence_buffer))
                    if matches:
                        # Extract the first complete sentence
                        last_match = matches[0]
                        end_pos = last_match.end()
                        
                        text_to_synthesize = sentence_buffer[:end_pos].strip()
                        if len(text_to_synthesize) > 1:
                            asyncio.create_task(sequencer.push(sentence_index, text_to_synthesize))
                            sentence_index += 1
                            sentence_buffer = sentence_buffer[end_pos:]
                
                # Process remaining buffer
                if sentence_buffer.strip():
                    asyncio.create_task(sequencer.push(sentence_index, sentence_buffer.strip()))
                
                conversation_id = conv_id
                
                # Wait a bit for remaining audio tasks if any (optional, but 'done' should ideally wait for sequencer)
                # For a truly gapless feel, 'done' can just be sent. 
                # If we want to be sure, we could wait for sequencer.next_index == sentence_index + 1
                
                await websocket.send_json({
                    "type": "done",
                    "conversation_id": conversation_id,
                    "full_text": full_response
                })
                
            elif message.get("type") == "text":
                # Text-only mode
                user_text = message["text"]
                conversation_id = message.get("conversation_id", conversation_id)
                
                response_text, conv_id = await llm_service.chat(user_text, conversation_id)
                conversation_id = conv_id
                
                await websocket.send_json({
                    "type": "response",
                    "text": response_text,
                    "conversation_id": conversation_id
                })
                
            elif message.get("type") == "clear":
                # Clear conversation
                if conversation_id:
                    llm_service.clear_conversation(conversation_id)
                    conversation_id = None
                await websocket.send_json({"type": "cleared"})
                
    except WebSocketDisconnect:
        print(f"WebSocket disconnected (conversation: {conversation_id})")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "message": str(e)
            })
        except:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
