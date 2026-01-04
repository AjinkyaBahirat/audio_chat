# Gemini-Style Immersive Audio Chatbot

An advanced, real-time audio chatbot inspired by Gemini Live. This project focuses on high-performance, low-latency voice interaction, featuring hands-free Voice Activity Detection (VAD), synchronized text-audio streaming, and an interactive animated UI.

## 🚀 Key Features

### 🎙️ Hands-Free Interaction (VAD)
Built-in client-side **Voice Activity Detection** allows for a completely hands-free experience. The application automatically detects when you start and stop speaking, managing the recording and processing loop without user intervention.

### ⚡ Ultra-Low Latency Architecture
- **Concurrent Streaming**: LLM text, transcription results, and synthesized audio chunks are streamed concurrently.
- **Async Sentence Processing**: The backend splits LLM responses into sentences and begins TTS synthesis immediately for the first sentence while the rest of the response is still generating.
- **Audio Sequencer**: A custom indexing system ensures that audio chunks are delivered and played in the exact order they were generated, preventing "jumbled" speech.

### 🎭 Gemini-Inspired Immersive UI
- **Reactive Orb**: A central animated pulse/orb that reacts to audio frequencies (both user input and assistant output) using the Web Audio API.
- **Glassmorphism**: A sleek, modern aesthetic with blurred backdrops, vibrant gradients, and minimalist typography.
- **Synchronized Subtitles**: Text is revealed "word-by-word" in perfect sync with the audio playback, matching the duration of the speech for a natural feel.
- **Interruption Support**: If you speak while the bot is talking, it immediately stops playback and adjusts to listening mode, enabling a fluid, human-like conversation.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python), WebSockets for real-time bidirectional communication.
- **LLM/AI**: 
  - **Transcription (STT)**: Whisper (via Groq).
  - **Reasoning (LLM)**: Llama 3 (via Groq or Ollama).
  - **Speech (TTS)**: Groq TTS or Edge-TTS (Free).
- **Frontend**: Vanilla JavaScript (ES6+), Web Audio API, Canvas API for visualizations, CSS3 with advanced animations.

## 🏗️ System Architecture

### 1. High-Level Data Flow
The system follows a sequential yet highly optimized pipeline to minimize perceived latency.

![flow](flow.png)

### 2. The Real-Time Loop (Optimized)
1.  **Frontend (LISTENING)**: VAD detects speech -> Records audio blob.
2.  **Frontend (THINKING)**: Sends audio blob via WebSocket.
3.  **Backend (PROCESSING)**:
    *   **STT**: Converts audio to text using Groq's high-speed Whisper implementation.
    *   **LLM**: Streams response. As soon as a sentence terminator (., ?, !) is detected, the `AudioSequencer` kicks in.
    *   **Concurrent TTS**: The backend doesn't wait for the full LLM response. It synthesizes each sentence *as it's generated* in parallel tasks.
4.  **Backend -> Frontend**: Streams text and audio chunks as they become available.
5.  **Frontend (SPEAKING)**: Decoded into a queue. Plays gaplessly using the Web Audio API and syncs subtitle reveal to the audio duration.

## 🛠️ Technology Rationale

### Why Groq?
We chose **Groq** as the primary infrastructure provider for several critical reasons:
- **LPUs (Language Processing Units)**: Groq's hardware provides industry-leading speeds (hundreds of tokens per second), which is essential for "Live" voice feels.
- **Low Latency STT/TTS**: Their Whisper and TTS implementations are significantly faster than traditional cloud providers.
- **Accessibility**: Currently, Groq offers a generous free tier for developers to test and build high-performance AI applications without upfront costs.

### Why Web Audio API?
The native browser **Web Audio API** was used instead of simple `<audio>` tags to allow:
- **Gapless Playback**: Scheduling audio buffers to start at precise timestamps.
- **Visualizations**: Real-time frequency analysis for the animated orb.
- **Hardware Integration**: High-quality ECHO cancellation and noise suppression for cleaner VAD.

## 📂 Project Structure

### Prerequisites
- Python 3.9+
- A [Groq Cloud API Key](https://console.groq.com/)

### installation
1. **Clone the repository**:
   ```bash
   git clone https://github.com/AjinkyaBahirat/audio_chat.git
   cd audio_chat
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment**:
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_key_here
   LLM_PROVIDER=GROQ
   TTS_PROVIDER=EDGE
   STT_PROVIDER=GROQ
   ```

4. **Run the Application**:
   ```bash
   python main.py
   ```
   Open `http://localhost:8000` in your browser.

## 📂 Project Structure

- `main.py`: Entry point, FastAPI app, and WebSocket logic.
- `config.py`: Configuration and environment validation.
- `services/`: 
  - `llm_service.py`: LLM streaming integration.
  - `stt_service.py`: Speech-to-text processing.
  - `tts_service.py`: Text-to-speech engine (Groq/Edge).
- `static/`:
  - `index.html`: The entire frontend (HTML/CSS/JS).
- `models.py`: Pydantic models for data validation.

## 📜 License
MIT License. Feel free to use and modify!
