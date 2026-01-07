"""
vLLM Backend for WhisperLive

This backend enables WhisperLive to use a remote vLLM server running Whisper
via the OpenAI-compatible API endpoint (/v1/audio/transcriptions).

Architecture:
    ┌─────────────────────────────────┐
    │  WhisperLive Server (CPU)       │
    │  - WebSocket connections        │
    │  - Audio buffering              │
    │  - Timestamp offset tracking    │
    │  - Segment stitching            │
    └───────────────┬─────────────────┘
                    │ HTTP (async)
                    ▼
    ┌─────────────────────────────────┐
    │  vLLM Server (GPU)              │
    │  - Continuous batching          │
    │  - OpenAI-compatible API        │
    └─────────────────────────────────┘

Benefits:
    - Decouples WebSocket handling from GPU inference
    - vLLM handles cross-client batching automatically
    - Horizontal scaling: multiple WhisperLive instances can share vLLM cluster
    - Non-blocking async HTTP calls for better concurrency
"""

import asyncio
import io
import json
import logging
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import soundfile as sf
from openai import AsyncOpenAI

from whisper_live.backend.base import ServeClientBase


@dataclass
class VLLMSegment:
    """
    A segment returned from vLLM transcription, compatible with ServeClientBase.update_segments().
    
    Attributes:
        text: The transcribed text
        start: Start time in seconds (relative to the audio chunk sent)
        end: End time in seconds (relative to the audio chunk sent)
        no_speech_prob: Probability that the segment contains no speech (0.0 for vLLM)
    """
    text: str
    start: float
    end: float
    no_speech_prob: float = 0.0


class ServeClientVLLM(ServeClientBase):
    """
    A WhisperLive backend that delegates transcription to a vLLM server
    running Whisper via the OpenAI-compatible API.
    
    This allows you to:
    - Run WhisperLive on CPU-only servers for WebSocket handling
    - Leverage vLLM's continuous batching for efficient GPU utilization
    - Scale inference independently from connection handling
    
    Example:
        # Start vLLM server (separate process/machine):
        # vllm serve openai/whisper-large-v3 --task transcription
        
        # Configure WhisperLive to use vLLM:
        server.run(
            host="0.0.0.0",
            port=9090,
            backend="vllm",
            vllm_base_url="http://gpu-server:8000/v1",
            vllm_model="openai/whisper-large-v3"
        )
    """

    def __init__(
        self,
        websocket,
        task: str = "transcribe",
        language: Optional[str] = None,
        client_uid: Optional[str] = None,
        vllm_base_url: str = "http://localhost:8000/v1",
        vllm_model: str = "openai/whisper-large-v3",
        vllm_api_key: Optional[str] = None,
        vllm_timeout: float = 30.0,
        send_last_n_segments: int = 10,
        no_speech_thresh: float = 0.45,
        clip_audio: bool = False,
        same_output_threshold: int = 10,
        translation_queue=None,
    ):
        """
        Initialize a vLLM-backed transcription client.
        
        Args:
            websocket: The WebSocket connection for the client.
            task: The task type - "transcribe" or "translate". Defaults to "transcribe".
            language: The language code for transcription (e.g., "en", "es"). 
                     None for auto-detection.
            client_uid: A unique identifier for the client.
            vllm_base_url: The base URL of the vLLM OpenAI-compatible API.
                          Example: "http://localhost:8000/v1"
            vllm_model: The model name as configured in vLLM.
                       Example: "openai/whisper-large-v3"
            vllm_api_key: Optional API key if vLLM server requires authentication.
            vllm_timeout: Timeout in seconds for API calls. Defaults to 30.0.
            send_last_n_segments: Number of recent segments to send to client.
            no_speech_thresh: Threshold for no-speech probability filtering.
            clip_audio: Whether to clip audio with no valid segments.
            same_output_threshold: Repetitions before forcing segment completion.
            translation_queue: Optional queue for translation pipeline.
        """
        super().__init__(
            client_uid,
            websocket,
            send_last_n_segments,
            no_speech_thresh,
            clip_audio,
            same_output_threshold,
            translation_queue,
        )
        
        self.task = task
        self.language = language
        self.vllm_model = vllm_model
        self.vllm_timeout = vllm_timeout
        
        # Initialize async OpenAI client pointing to vLLM server
        self.vllm_client = AsyncOpenAI(
            base_url=vllm_base_url,
            api_key=vllm_api_key or "EMPTY",  # vLLM doesn't require a real key by default
            timeout=vllm_timeout,
        )
        
        # Create event loop for async operations in the transcription thread
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        
        logging.info("Initialized async vLLM client: %s, model: %s",
                     vllm_base_url, vllm_model)
        
        # Start transcription thread
        self.trans_thread = threading.Thread(target=self.speech_to_text)
        self.trans_thread.start()
        
        # Notify client that server is ready
        self.websocket.send(
            json.dumps({
                "uid": self.client_uid,
                "message": self.SERVER_READY,
                "backend": "vllm"
            })
        )

    def _numpy_to_wav_bytes(self, audio_np: np.ndarray) -> bytes:
        """
        Convert a numpy array of audio samples to WAV format bytes.
        
        Args:
            audio_np: Audio samples as float32 numpy array, expected sample rate 16kHz.
            
        Returns:
            WAV file content as bytes.
        """
        buffer = io.BytesIO()
        sf.write(buffer, audio_np, self.RATE, format='WAV', subtype='PCM_16')
        buffer.seek(0)
        return buffer.read()

    def _get_or_create_event_loop(self) -> asyncio.AbstractEventLoop:
        """Get existing event loop or create a new one for this thread."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        return self._loop

    def transcribe_audio(self, input_sample: np.ndarray) -> Optional[List[VLLMSegment]]:
        """
        Send audio to vLLM server for transcription.
        
        This method converts the numpy audio to WAV format and sends it to
        the vLLM server's OpenAI-compatible transcription endpoint using
        async HTTP for non-blocking I/O.
        
        Args:
            input_sample: Audio chunk as float32 numpy array (16kHz sample rate).
            
        Returns:
            List of VLLMSegment objects, or None if transcription failed.
        """
        loop = self._get_or_create_event_loop()
        return loop.run_until_complete(self._transcribe_audio_async(input_sample))

    async def _transcribe_audio_async(
        self, input_sample: np.ndarray
    ) -> Optional[List[VLLMSegment]]:
        """
        Async implementation of audio transcription via vLLM API.
        
        Args:
            input_sample: Audio chunk as float32 numpy array (16kHz sample rate).
            
        Returns:
            List of VLLMSegment objects, or None if transcription failed.
        """
        try:
            # Convert numpy audio to WAV bytes
            wav_bytes = self._numpy_to_wav_bytes(input_sample)
            duration = len(input_sample) / self.RATE
            
            # Create a file-like object for the API
            audio_file = io.BytesIO(wav_bytes)
            audio_file.name = "audio.wav"  # OpenAI client needs a filename
            
            # Build request parameters
            request_params = {
                "model": self.vllm_model,
                "file": audio_file,
                "response_format": "verbose_json",
            }
            
            # Add optional parameters
            if self.language:
                request_params["language"] = self.language
            
            # Note: OpenAI's API uses "task" but vLLM might not support translate
            # For now, we focus on transcription
            
            # Request segment-level timestamps
            # This is supported by OpenAI API and should work with vLLM
            request_params["timestamp_granularities"] = ["segment"]
            
            # Make the async API call
            response = await self.vllm_client.audio.transcriptions.create(
                **request_params
            )
            
            # Parse response into segments
            segments = self._parse_response(response, duration)
            
            # Update language if auto-detected
            if self.language is None and hasattr(response, 'language'):
                self.language = response.language
                logging.info("Detected language: %s", self.language)
                self.websocket.send(json.dumps({
                    "uid": self.client_uid,
                    "language": self.language,
                    "language_prob": 1.0  # vLLM doesn't provide probability
                }))
            
            return segments
            
        except Exception as e:
            logging.error("vLLM transcription failed: %s", e)
            return None

    def _parse_response(self, response, duration: float) -> List[VLLMSegment]:
        """
        Parse the vLLM/OpenAI API response into VLLMSegment objects.
        
        Handles two response formats:
        1. verbose_json with segments (preferred - has timestamps)
        2. Simple text response (fallback - treat entire chunk as one segment)
        
        Args:
            response: The API response object.
            duration: Duration of the audio chunk in seconds.
            
        Returns:
            List of VLLMSegment objects.
        """
        segments = []
        
        # Try to get segments with timestamps (verbose_json format)
        if hasattr(response, 'segments') and response.segments:
            for seg in response.segments:
                segment = VLLMSegment(
                    text=seg.get('text', seg.text) if hasattr(seg, 'text') else seg.get('text', ''),
                    start=seg.get('start', 0.0) if isinstance(seg, dict) else getattr(seg, 'start', 0.0),
                    end=seg.get('end', duration) if isinstance(seg, dict) else getattr(seg, 'end', duration),
                    no_speech_prob=seg.get('no_speech_prob', 0.0) if isinstance(seg, dict) else getattr(seg, 'no_speech_prob', 0.0),
                )
                segments.append(segment)
        
        # Fallback: treat entire response as one segment
        elif hasattr(response, 'text') and response.text:
            text = response.text.strip()
            if text:
                segments.append(VLLMSegment(
                    text=text,
                    start=0.0,
                    end=duration,
                    no_speech_prob=0.0,
                ))
        
        return segments

    def handle_transcription_output(self, result: List[VLLMSegment], duration: float):
        """
        Process transcription results and send to client.
        
        Uses the base class's update_segments() for stitching logic,
        then sends the prepared segments to the client.
        
        Args:
            result: List of VLLMSegment objects from transcribe_audio().
            duration: Duration of the transcribed audio chunk.
        """
        segments = []
        if result and len(result) > 0:
            self.t_start = None
            last_segment = self.update_segments(result, duration)
            segments = self.prepare_segments(last_segment)
        
        if segments:
            self.send_transcription_to_client(segments)

    def cleanup(self):
        """
        Clean up resources including the async event loop and HTTP client.
        """
        super().cleanup()
        
        # Close the async client
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.run_until_complete(self.vllm_client.close())
            except Exception as e:
                logging.warning("Error closing vLLM client: %s", e)
            finally:
                self._loop.close()
                self._loop = None

