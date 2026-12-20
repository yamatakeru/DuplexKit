"""
Route-B: Streaming KV Continuous-Context Full-Duplex Runtime.

Connects to the Windows-native `streaming_kv_server.py` (llama.dll + mtmd.dll)
over Keep-Alive HTTP/SSE (`TCP_NODELAY`) and drives `StreamingVocalCordBuffer` +
Zero-Shot TTS (`speech.cpp` / `Irodori-TTS`) on the 80ms real-time loop WITHOUT
silence-duration EoT timers.

Drop-in compatible with `NativeAudioDuplexEngine`, `LocalFullDuplexAudioIO`,
and `FullDuplexWebServer` (`scripts/web_server.py`).
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import http.client
import json
from queue import Empty, Queue
import re
import socket
import struct
import threading
from threading import Lock, Thread
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import torch
import torch.nn.functional as F

from duplex_kit.llm.backends import ClauseStreamParser, LLMStreamEvent, SpeechStyleDirective
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.native_audio_duplex import (
    NativeAudioDuplexEngine,
    NativeAudioSessionContext,
    NativeFrameStepResult,
    _resample_24k_to_16k_antialias,
)
from duplex_kit.runtime.tool_executor import AsyncToolExecutor
from duplex_kit.tts.zero_shot_tts import BaseZeroShotTTSBackend


def _pcm_24k_to_16k_f32_bytes(wav_24k_1d: torch.Tensor, gain: float = 1.0) -> bytes:
    """Fast 24kHz -> 16kHz Float32 PCM antialias resample + DC removal + safe gain."""
    if wav_24k_1d.numel() == 0:
        return b""
    x = wav_24k_1d.detach().to(dtype=torch.float32, device="cpu").view(-1)
    x = x - x.mean()
    if gain != 1.0:
        x = x * float(gain)
    peak = float(x.abs().max().item())
    if peak > 0.95:
        x = x * (0.95 / peak)
    y = _resample_24k_to_16k_antialias(x)
    y = torch.clamp(y, -1.0, 1.0).contiguous()
    return y.numpy().astype("<f4", copy=False).tobytes()


def _pcm_24k_to_16k_f32_b64(wav_24k_1d: torch.Tensor, gain: float = 1.0) -> str:
    """Fast 24kHz -> 16kHz Float32 PCM antialias resample + DC removal + safe gain + base64."""
    raw = _pcm_24k_to_16k_f32_bytes(wav_24k_1d, gain=gain)
    return base64.b64encode(raw).decode("ascii") if raw else ""


class StreamingKVBrainClient:
    """Low-latency Keep-Alive HTTP/SSE client to `streaming_kv_server.py`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_sec: float = 15.0):
        parsed = urlparse(base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8080
        self.timeout_sec = timeout_sec
        self._conn_lock = Lock()
        self._conn: Optional[http.client.HTTPConnection] = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            self._conn = conn
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        with self._conn_lock:
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("POST", path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"POST {path} HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        return {}

    def post_sse(self, path: str, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=max(30.0, self.timeout_sec))
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "Content-Length": str(len(body)),
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                err = resp.read().decode("utf-8", "replace")
                raise RuntimeError(f"SSE {path} HTTP {resp.status}: {err}")
            while True:
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                data_str = text[5:].strip()
                if not data_str:
                    continue
                yield json.loads(data_str)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def get_json(self, path: str) -> Dict[str, Any]:
        with self._conn_lock:
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("GET", path, headers={"Connection": "keep-alive"})
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"GET {path} HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        return {}

    def get_profile(self) -> Dict[str, Any]:
        return self.get_json("/v1/duplex/profile")

    def reset(
        self,
        persona_prompt: str,
        step_ms: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"persona_prompt": persona_prompt}
        if step_ms is not None:
            payload["step_ms"] = int(step_ms)
        if tools is not None:
            payload["tools"] = tools
        return self.post_json("/v1/duplex/reset", payload)

    def turn_push_probe(
        self,
        pcm_f32_b64: str = "",
        generate_bc: bool = False,
        pcm_f32_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        b64 = pcm_f32_b64 or (base64.b64encode(pcm_f32_bytes).decode("ascii") if pcm_f32_bytes else "")
        return self.post_json(
            "/v1/duplex/turn/push_probe",
            {"pcm_f32_b64": b64, "generate_bc": generate_bc},
        )

    def turn_generate_backchannel(self, avoid_words: Optional[List[str]] = None) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/turn/gen_bc", {"avoid_words": avoid_words or []})

    def turn_prefetch_first_clause(
        self,
        recent_bc: Optional[List[str]] = None,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/prefetch_first_clause",
            {"recent_bc": recent_bc or [], "temperature": temperature},
        )

    def turn_cancel(self) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/turn/cancel", {})

    def turn_sync_interrupt(
        self,
        action: str,
        spoken_text: str = "",
        steered_text: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/sync_interrupt",
            {
                "action": action,
                "spoken_text": spoken_text,
                "steered_text": steered_text,
                "user_note": user_note,
            },
        )

    def turn_speak_stream(
        self,
        max_tokens: int = 180,
        temperature: float = 0.35,
        recent_bc: Optional[List[str]] = None,
        prefill_text: str = "",
        prefill_is_complete: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/turn/speak_stream",
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "recent_bc": recent_bc or [],
                "prefill_text": prefill_text,
                "prefill_is_complete": prefill_is_complete,
            },
        )

    def turn_tool_result_stream(
        self,
        tool_name: str,
        result_json: str,
        max_tokens: int = 160,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/turn/tool_result_stream",
            {
                "tool_name": tool_name,
                "result_json": result_json,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def overlap_begin(self, ai_spoken: str, ai_remaining: str) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/overlap/begin",
            {"ai_spoken": ai_spoken, "ai_remaining": ai_remaining},
        )

    def overlap_push_probe(
        self,
        pcm_f32_b64: str = "",
        pcm_f32_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        b64 = pcm_f32_b64 or (base64.b64encode(pcm_f32_bytes).decode("ascii") if pcm_f32_bytes else "")
        return self.post_json("/v1/duplex/overlap/push_probe", {"pcm_f32_b64": b64})

    def overlap_steer_stream(self, max_tokens: int = 120, temperature: float = 0.35) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/overlap/steer_stream",
            {"max_tokens": max_tokens, "temperature": temperature},
        )

    def overlap_end(self) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/overlap/end", {})


class InProcessKVBrainClient:
    """Zero-overhead in-process adapter wrapping `StreamingKVBrain` directly (no HTTP / base64)."""

    def __init__(self, brain: Any):
        self.brain = brain

    def get_profile(self) -> Dict[str, Any]:
        return self.brain.get_profile_info()

    def reset(
        self,
        persona_prompt: str,
        step_ms: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return self.brain.reset_session(persona_prompt=persona_prompt, step_ms=step_ms, tools=tools)

    def turn_push_probe(
        self,
        pcm_f32_b64: str = "",
        generate_bc: bool = False,
        pcm_f32_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        raw = pcm_f32_bytes if pcm_f32_bytes is not None else (base64.b64decode(pcm_f32_b64) if pcm_f32_b64 else b"")
        return self.brain.turn_push_probe(pcm_f32_bytes=raw, generate_bc=generate_bc)

    def turn_generate_backchannel(self, avoid_words: Optional[List[str]] = None) -> Dict[str, Any]:
        return self.brain.turn_generate_backchannel(avoid_words=avoid_words)

    def turn_prefetch_first_clause(
        self,
        recent_bc: Optional[List[str]] = None,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        return self.brain.turn_prefetch_first_clause(recent_bc=recent_bc, temperature=temperature)

    def turn_cancel(self) -> Dict[str, Any]:
        return self.brain.turn_cancel()

    def turn_sync_interrupt(
        self,
        action: str,
        spoken_text: str = "",
        steered_text: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        return self.brain.turn_sync_interrupt(
            action=action,
            spoken_text=spoken_text,
            steered_text=steered_text,
            user_note=user_note,
        )

    def turn_speak_stream(
        self,
        max_tokens: int = 180,
        temperature: float = 0.35,
        recent_bc: Optional[List[str]] = None,
        prefill_text: str = "",
        prefill_is_complete: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_speak_stream(
            max_tokens=max_tokens,
            temperature=temperature,
            recent_bc=recent_bc,
            prefill_text=prefill_text,
            prefill_is_complete=prefill_is_complete,
        )

    def turn_tool_result_stream(
        self,
        tool_name: str,
        result_json: str,
        max_tokens: int = 160,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_tool_result_stream(
            tool_name=tool_name,
            result_json=result_json,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def overlap_begin(self, ai_spoken: str, ai_remaining: str) -> Dict[str, Any]:
        return self.brain.overlap_begin(ai_spoken=ai_spoken, ai_remaining=ai_remaining)

    def overlap_push_probe(
        self,
        pcm_f32_b64: str = "",
        pcm_f32_bytes: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        raw = pcm_f32_bytes if pcm_f32_bytes is not None else (base64.b64decode(pcm_f32_b64) if pcm_f32_b64 else b"")
        return self.brain.overlap_push_probe(pcm_f32_bytes=raw)

    def overlap_steer_stream(self, max_tokens: int = 120, temperature: float = 0.35) -> Iterator[Dict[str, Any]]:
        return self.brain.overlap_steer_stream(max_tokens=max_tokens, temperature=temperature)

    def overlap_end(self) -> Dict[str, Any]:
        return self.brain.overlap_end()


@dataclass
class _StreamingKVState:
    """Per-session streaming KV tracking state (attached onto NativeAudioSessionContext)."""

    turn_active: bool = False
    turn_start_frame: int = 0
    turn_voiced_frames: int = 0
    turn_chunk_frames: List[torch.Tensor] = field(default_factory=list)
    turn_probe_in_flight: bool = False
    turn_consec_speak_hits: int = 0
    turn_silence_frames: int = 0
    turn_last_p_w: float = 0.0
    turn_last_p_b: float = 0.0
    turn_last_p_s: float = 0.0
    turn_last_p_i: float = 0.0
    turn_pause_bc_fired: bool = False
    last_asr_text: str = ""
    turn_bc_texts: List[str] = field(default_factory=list)
    session_recent_bcs: List[str] = field(default_factory=list)
    delta_bw_ema: Optional[float] = None
    last_bc_frame: int = -100
    spec_prefetch_epoch: int = 0
    spec_prefetch_in_flight: bool = False
    spec_first_clause: Optional[Dict[str, Any]] = None  # {raw_text, spoken_text, wav, is_complete}

    # Keep up to four seconds of contiguous mic audio, independent of the
    # chunks consumed (or discarded before onset) by the overlap classifier.
    overlap_audio: deque[Tuple[torch.Tensor, bool]] = field(default_factory=lambda: deque(maxlen=50))
    overlap_active: bool = False
    overlap_chunk_frames: List[torch.Tensor] = field(default_factory=list)
    overlap_probe_in_flight: bool = False
    overlap_silence_frames: int = 0
    overlap_consec_steer: int = 0
    overlap_consec_yield: int = 0

    def begin_turn(self, start: int, frames: List[torch.Tensor], voiced: int = 0, silence: int = 0) -> None:
        self.turn_active = True
        self.turn_start_frame = start
        self.turn_chunk_frames = frames
        self.turn_voiced_frames = voiced
        self.turn_silence_frames = silence
        self.turn_pause_bc_fired = False
        self.turn_consec_speak_hits = 0
        self.turn_last_p_w = self.turn_last_p_b = self.turn_last_p_s = self.turn_last_p_i = 0.0
        self.delta_bw_ema = None


class StreamingKVDuplexEngine(NativeAudioDuplexEngine):
    """
    Streaming KV Full-Duplex Engine (Route-B).
    - No silence-duration EoT timer: context & prosody logits P(W)/P(B)/P(S) drive turn-taking.
    - Backchannels driven by relative lB - lW logit spikes without degrading P(S).
    - AI-speaking overlap driven by persistent seq_id=1 continuous 400ms probes (C/H/Y/T).
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        tts_backend: Optional[BaseZeroShotTTSBackend] = None,
        tool_executor: Optional[AsyncToolExecutor] = None,
        streaming_kv_url: Optional[str] = None,
        kv_brain: Optional[Any] = None,
    ):
        super().__init__(config=config, tts_backend=tts_backend, tool_executor=tool_executor)
        if kv_brain is not None:
            self.kv_client: Any = InProcessKVBrainClient(kv_brain)
        else:
            base_url = streaming_kv_url or config.llm_api_base_url.replace("/v1", "")
            self.kv_client = StreamingKVBrainClient(base_url=base_url)

        # Default calibration (dynamically overridden by active model profile on reset_session)
        self.chunk_frames = 3
        self.speak_prob_threshold = 0.75
        self.speak_prob_paused_threshold = 0.52
        self.short_turn_frames = 15  # 1.2s
        self.bc_min_turn_frames = 35  # 2.8s before listening backchannel
        self.bc_cooldown_frames = 62  # ~5.0s between backchannels (natural, non-repetitive pace)
        self.bc_delta_abs_min = -3.8
        self.bc_delta_spike_min = 1.6
        self.overlap_start_voiced_frames = 3  # 240ms voiced speech opens seq_id=1 overlap
        self.overlap_int_threshold = 0.20
        self.mic_target_rms = 0.075
        self.mic_max_gain = 6.0
        self.active_profile_name = "default"
        self.active_input_mode = "audio_stream"

    def _apply_profile_calibration(self, info: Dict[str, Any]) -> None:
        if not isinstance(info, dict):
            return
        if info.get("profile"):
            self.active_profile_name = str(info["profile"])
        if info.get("input_mode"):
            self.active_input_mode = str(info["input_mode"])
        cal = info.get("calibration")
        if isinstance(cal, dict):
            if "speak_prob_threshold" in cal:
                self.speak_prob_threshold = float(cal["speak_prob_threshold"])
            if "speak_prob_paused_threshold" in cal:
                self.speak_prob_paused_threshold = float(cal["speak_prob_paused_threshold"])
            if "bc_delta_abs_min" in cal:
                self.bc_delta_abs_min = float(cal["bc_delta_abs_min"])
            if "bc_delta_spike_min" in cal:
                self.bc_delta_spike_min = float(cal["bc_delta_spike_min"])
            if "overlap_int_threshold" in cal:
                self.overlap_int_threshold = float(cal["overlap_int_threshold"])
            if "mic_target_rms" in cal:
                self.mic_target_rms = float(cal["mic_target_rms"])
            if "mic_max_gain" in cal:
                self.mic_max_gain = float(cal["mic_max_gain"])
        step_ms = info.get("step_ms")
        if step_ms and int(step_ms) >= 160:
            self.chunk_frames = max(2, int(round(int(step_ms) / 80.0)))

    def _compute_mic_gain(self, session: NativeAudioSessionContext, chunk_24k: torch.Tensor) -> float:
        """Compute safe adaptive gain matching the active model profile's target RMS."""
        rms = float(torch.sqrt(torch.mean(chunk_24k * chunk_24k)).item()) if chunk_24k.numel() > 0 else 0.0
        ref_rms = max(rms, float(getattr(session.vad, "primary_speaker_rms", 0.0) or 0.0))
        if ref_rms < 0.005:
            return 1.0
        # In TEXT_ONLY + ASR mode, keep gain conservative to avoid chunk-boundary volume jumps
        max_g = min(self.mic_max_gain, 1.8) if self.active_input_mode == "text_only" else self.mic_max_gain
        return min(max_g, max(1.0, self.mic_target_rms / ref_rms))

    def _get_kv_state(self, session: NativeAudioSessionContext) -> _StreamingKVState:
        st = getattr(session, "_streaming_kv_state", None)
        if st is None:
            st = _StreamingKVState()
            setattr(session, "_streaming_kv_state", st)
        return st

    def start_session(self, persona_prompt: str, speaker_id: Optional[str] = None, ref_wav_path: Optional[str] = None, **kwargs):
        session = super().start_session(
            persona_prompt=persona_prompt,
            speaker_id=speaker_id,
            ref_wav_path=ref_wav_path,
            **kwargs,
        )
        setattr(session, "_streaming_kv_state", _StreamingKVState())
        if not self.is_mock:
            try:
                tool_schemas = self.tool_executor.get_tool_schemas() if self.tool_executor is not None else []
                res = self.kv_client.reset(persona_prompt=persona_prompt, tools=tool_schemas)
                self._apply_profile_calibration(res)
            except Exception as exc:
                print(f"[StreamingKVDuplexEngine] warning: reset failed: {exc}")
        return session

    def _launch_kv_turn_probe(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        turn_age_frames: int,
        frame_idx: int,
    ) -> None:
        # Snapshot the boundary, not the audio: new input belongs to the
        # next probe even when requests take longer than one chunk.
        batch_size = len(st.turn_chunk_frames)

        def _worker() -> None:
            try:
                # Drain a YIELD backlog one request at a time. If a request
                # fails, only its own acceptance is unknown; later frames
                # remain queued. Fold a short tail into the final full step.
                remaining = batch_size
                while True:
                    count = remaining
                    if self.active_input_mode == "audio_stream" and remaining >= 2 * self.chunk_frames:
                        count = self.chunk_frames
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch or not st.turn_active:
                            return
                        frames = st.turn_chunk_frames[:count]
                        del st.turn_chunk_frames[:count]
                    chunk = torch.cat(frames, dim=0)
                    gain = self._compute_mic_gain(session, chunk)
                    pcm_bytes = _pcm_24k_to_16k_f32_bytes(chunk, gain=gain)
                    res = self.kv_client.turn_push_probe(pcm_f32_bytes=pcm_bytes, generate_bc=False)
                    remaining -= count
                    if not remaining:
                        break
                # An earlier probe may predate the correction. Only act on a
                # decision covering the latest submission.
                if not res.get("probed"):
                    return
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.turn_active:
                        return
                    p_w = float(res.get("p_w", 0.0))
                    p_b = float(res.get("p_b", 0.0))
                    p_s = float(res.get("p_s", 0.0))
                    p_i = float(res.get("p_i", 0.0))
                    st.turn_last_p_w = p_w
                    st.turn_last_p_b = p_b
                    st.turn_last_p_s = p_s
                    st.turn_last_p_i = p_i
                    delta_bw = float(res.get("delta_bw", -6.0))
                    step_ms = float(res.get("step_ms", 0.0))
                    asr_text = str(res.get("asr_text", "") or "").strip()
                    if asr_text and asr_text != st.last_asr_text:
                        st.last_asr_text = asr_text
                        session.pending_events.put({"type": "asr_partial", "text": asr_text})

                    # Update EMA baseline for lB - lW spike detection
                    prev_ema = st.delta_bw_ema
                    if prev_ema is None:
                        st.delta_bw_ema = delta_bw
                        spike = 0.0
                    else:
                        spike = delta_bw - prev_ema
                        st.delta_bw_ema = 0.75 * prev_ema + 0.25 * delta_bw

                    # 1. Context-driven Turn End ([S])
                    # Never talk over the user's final syllable or a brief breath right after a wake-word/name call:
                    # - Short utterance (< 1.2s): require sil >= 4 (320ms) so "ねえアイ、" doesn't trigger mid-sentence
                    # - Normal utterance (>= 1.2s): sil >= 2 (160ms) on high P(S), or sil >= 3 (240ms) on moderate P(S)
                    min_sil_high = 4 if turn_age_frames < self.short_turn_frames else 2
                    min_sil_mod = 5 if turn_age_frames < self.short_turn_frames else 3
                    should_speak = False
                    if st.turn_silence_frames >= min_sil_high and p_s >= self.speak_prob_threshold and (p_s - p_w) >= 0.25:
                        should_speak = True
                    elif st.turn_silence_frames >= min_sil_mod and p_s >= self.speak_prob_paused_threshold and (p_s - p_w) >= 0.12:
                        should_speak = True
                    elif st.turn_silence_frames >= 8 and (p_s + p_b) >= 0.45 and p_s >= 0.03:
                        should_speak = True

                    # Speech received during the batch may change the answer.
                    pending_speech = len(st.turn_chunk_frames) > st.turn_silence_frames
                    if pending_speech:
                        should_speak = False

                    chunk_rms = float(torch.sqrt(torch.mean(chunk * chunk)).item())
                    asr_log = f" asr={asr_text!r}" if asr_text else ""
                    print(
                        f"[StreamingKV] t={turn_age_frames*0.08:.2f}s rms={chunk_rms:.4f} (x{gain:.1f}) "
                        f"P(W)={p_w:.2f} P(B)={p_b:.2f} P(S)={p_s:.2f} P(I)={p_i:.2f} "
                        f"dBW={delta_bw:+.1f} sil={st.turn_silence_frames} -> "
                        f"{'SPEAK' if should_speak else 'WAIT'} ({step_ms:.0f}ms){asr_log}",
                        flush=True,
                    )

                    if should_speak:
                        final_asr = st.last_asr_text
                        st.last_asr_text = ""
                        if final_asr:
                            session.pending_events.put({"type": "asr_final", "text": final_asr})
                        recent_bc_copy = list(st.turn_bc_texts)
                        spec_ready = st.spec_first_clause
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                        st.turn_active = False
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        st.delta_bw_ema = None
                        self._launch_kv_speak_stream(
                            session,
                            epoch,
                            probe_ms=step_ms,
                            recent_bc=recent_bc_copy,
                            prefetched=spec_ready,
                        )
                        return

                    # 1b. Speculative First-Clause Prefetch (zero side effects via server KV rollback!)
                    # When user pauses >= 240ms (sil >= 3) and turn-end cues (P(S)+P(B) >= 0.30) appear,
                    # pre-generate + TTS-synthesize the 1st clause so SPEAK releases with ~0ms TTFA!
                    if (
                        not pending_speech
                        and st.turn_silence_frames >= 3
                        and st.turn_voiced_frames >= 8
                        and (p_s >= 0.15 or (p_s + p_b) >= 0.25)
                        and st.spec_first_clause is None
                        and not st.spec_prefetch_in_flight
                    ):
                        st.spec_prefetch_in_flight = True
                        st.spec_prefetch_epoch += 1
                        self._launch_kv_prefetch_first_clause(
                            session,
                            st,
                            epoch=epoch,
                            spec_epoch=st.spec_prefetch_epoch,
                            recent_bc=list(st.turn_bc_texts),
                        )

                    # 2. Pure noise/silence abort ([I]) — only when clearly non-speech
                    if p_i >= 0.85 and st.turn_voiced_frames <= 3 and turn_age_frames <= 10:
                        st.turn_active = False
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        st.delta_bw_ema = None
                        try:
                            self.kv_client.turn_cancel()
                        except Exception:
                            pass
                        return

                    # 3. Context-driven Natural Backchannel
                    # 3a. Direct model [B] signal (e.g. hesitation / clause boundary when P(B) >= 0.55)
                    # 3b. Clause-spike fallback on longer monologues where model stays in [W]
                    can_bc = (
                        self.enable_listening_backchannel
                        and p_s < 0.25
                        and (frame_idx - st.last_bc_frame) >= self.bc_cooldown_frames
                    )
                    direct_pb_bc = (
                        can_bc
                        and turn_age_frames >= 12  # >= ~1.0s into turn
                        and st.turn_voiced_frames >= 8
                        and st.turn_silence_frames <= 6  # speaking or brief hesitation pause
                        and p_b >= 0.55
                    )
                    clause_spike_bc = (
                        can_bc
                        and turn_age_frames >= 56  # >= 4.5s into a longer story
                        and 2 <= st.turn_silence_frames <= 5  # brief breath/clause gap only, never end-of-turn silence
                        and p_w >= 0.70
                        and delta_bw >= self.bc_delta_abs_min
                        and spike >= self.bc_delta_spike_min
                    )
                    if direct_pb_bc or clause_spike_bc:
                        st.last_bc_frame = frame_idx
                        avoid = list(st.session_recent_bcs[-3:])
                        reason = "direct_pb" if direct_pb_bc else "clause_spike"
                        self._launch_kv_backchannel(session, st, epoch, reason=reason, avoid_words=avoid)
            except Exception as exc:
                print(f"[StreamingKV] turn probe error: {exc}")
            finally:
                with session.state_lock:
                    st.turn_probe_in_flight = False

        Thread(target=_worker, daemon=True).start()

    def _launch_kv_backchannel(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        reason: str = "bc",
        avoid_words: Optional[List[str]] = None,
    ) -> None:
        def _bc_worker() -> None:
            try:
                res = self.kv_client.turn_generate_backchannel(avoid_words=avoid_words)
                bc_text = str(res.get("bc_text", "")).strip()
                if not bc_text or len(bc_text) > 10:
                    return
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or session.vocal_buffer.is_speaking_turn:
                        return
                    st.turn_bc_texts.append(bc_text)
                    st.session_recent_bcs.append(bc_text)
                    if len(st.session_recent_bcs) > 6:
                        st.session_recent_bcs = st.session_recent_bcs[-6:]
                print(
                    f"[StreamingKV] ★ BACKCHANNEL ({reason}, {res.get('gen_ms', 0):.0f}ms) -> 「{bc_text}」",
                    flush=True,
                )
                wav = self.tts_backend.synthesize_clause(
                    bc_text,
                    session.speaker_profile,
                )
                if wav is not None and wav.numel() > 0:
                    session.vocal_buffer.enqueue_clause_waveform(
                        wav * float(self.config.backchannel_gain),
                        text=bc_text,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.pending_events.put({"type": "backchannel", "text": bc_text})
            except Exception as exc:
                print(f"[StreamingKV] backchannel error: {exc}")

        Thread(target=_bc_worker, daemon=True).start()

    @staticmethod
    def _strip_redundant_opener(clause_text: str, recent_bc: Optional[List[str]]) -> str:
        if not recent_bc:
            return clause_text
        cleaned = re.sub(
            r"^(?:わあ|わぁ|へえ|へぇ|うん|うんうん|なるほど|いいね|おお|あぁ|ああ|あ)[！!、,\s]+",
            "",
            clause_text,
        ).strip()
        return cleaned or clause_text

    def _launch_kv_prefetch_first_clause(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        spec_epoch: int,
        recent_bc: Optional[List[str]] = None,
    ) -> None:
        def _pf_worker() -> None:
            try:
                t0 = time.perf_counter()
                res = self.kv_client.turn_prefetch_first_clause(
                    recent_bc=recent_bc,
                    temperature=self.config.llm_temperature,
                )
                raw_clause = str(res.get("first_clause", "")).strip()
                if not raw_clause:
                    return
                spoken_clause = self._strip_redundant_opener(raw_clause, recent_bc)
                wav = self.tts_backend.synthesize_clause(spoken_clause, session.speaker_profile)
                if wav is None or wav.numel() == 0:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.generation_epoch != epoch
                        or not st.turn_active
                        or st.spec_prefetch_epoch != spec_epoch
                    ):
                        return
                    st.spec_first_clause = {
                        "raw_text": raw_clause,
                        "spoken_text": spoken_clause,
                        "wav": wav,
                        "is_complete": bool(res.get("is_complete", False)),
                    }
                    print(
                        f"[StreamingKV] ⚡ PREFETCH READY ({(time.perf_counter()-t0)*1000:.0f}ms) -> 「{spoken_clause}」",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[StreamingKV] prefetch error: {exc}")
            finally:
                with session.state_lock:
                    st.spec_prefetch_in_flight = False

        Thread(target=_pf_worker, daemon=True).start()

    def _launch_kv_speak_stream(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        probe_ms: float = 0.0,
        recent_bc: Optional[List[str]] = None,
        prefetched: Optional[Dict[str, Any]] = None,
    ) -> None:
        t_start = time.perf_counter()
        session.current_planned_assistant_text = ""
        session.vocal_buffer.start_new_assistant_turn()

        prefill_text = ""
        prefill_is_complete = False
        first_clause_logged = False
        if prefetched is not None:
            prefill_text = str(prefetched.get("raw_text", ""))
            spoken_1st = str(prefetched.get("spoken_text", prefill_text))
            wav_1st = prefetched.get("wav")
            prefill_is_complete = bool(prefetched.get("is_complete", False))
            if wav_1st is not None and wav_1st.numel() > 0:
                session.current_planned_assistant_text = spoken_1st
                session.vocal_buffer.enqueue_clause_waveform(wav_1st, text=spoken_1st)
                first_clause_logged = True
                session.turn_latency_logs.append(
                    {
                        "mode": "streaming_kv_prefetched",
                        "probe_ms": round(probe_ms, 1),
                        "llm_ttft_ms": 0.0,
                        "tts_first_clause_ms": 0.0,
                        "total_ttfa_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    }
                )

        def _gen_worker() -> None:
            nonlocal first_clause_logged
            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
            )
            full_text_parts: List[str] = []
            ttft_ms = 0.0

            def _event_iter() -> Iterator[LLMStreamEvent]:
                nonlocal ttft_ms
                for ev in self.kv_client.turn_speak_stream(
                    max_tokens=180,
                    temperature=self.config.llm_temperature,
                    recent_bc=recent_bc,
                    prefill_text=prefill_text,
                    prefill_is_complete=prefill_is_complete,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        piece = str(ev.get("text", ""))
                        if not ttft_ms and ev.get("ttft_ms"):
                            ttft_ms = float(ev["ttft_ms"])
                        full_text_parts.append(piece)
                        for parsed_ev in parser.feed(piece):
                            if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                yield parsed_ev
                    elif ev.get("event") == "tool_call":
                        tname = str(ev.get("name", "")).strip()
                        targs = ev.get("arguments") or {}
                        if tname and self.tool_executor is not None and tname in self.tool_executor.tools:
                            print(f"[StreamingKV] 🔧 TOOL_CALL -> {tname}({targs})", flush=True)
                            self.tool_executor.dispatch(
                                tool_name=tname,
                                arguments=targs if isinstance(targs, dict) else {},
                                result_queue=session.tool_result_queue,
                                epoch=epoch,
                            )
                            session.pending_events.put({"type": "tool_call", "name": tname, "arguments": targs})
                    elif ev.get("event") == "done":
                        break
                for parsed_ev in parser.finalize():
                    if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                        yield parsed_ev

            try:
                clauses_iter = self._coalesce_post_first_clauses(_event_iter())
                first_clause_seen = bool(prefetched is not None)
                for ev_out in clauses_iter:
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = ev_out.text.strip()
                    if not first_clause_seen:
                        first_clause_seen = True
                        clause_text = self._strip_redundant_opener(clause_text, recent_bc)
                    style = ev_out.style
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                        session.current_planned_assistant_text += clause_text
                    t_tts0 = time.perf_counter()
                    wav = self.tts_backend.synthesize_clause(clause_text, session.speaker_profile, style=style)
                    tts_ms = (time.perf_counter() - t_tts0) * 1000.0
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if wav is not None and wav.numel() > 0:
                        session.vocal_buffer.enqueue_clause_waveform(wav, text=clause_text)
                        if not first_clause_logged:
                            first_clause_logged = True
                            total_ms = (time.perf_counter() - t_start) * 1000.0
                            session.turn_latency_logs.append(
                                {
                                    "mode": "streaming_kv",
                                    "probe_ms": round(probe_ms, 1),
                                    "llm_ttft_ms": round(ttft_ms, 1),
                                    "tts_first_clause_ms": round(tts_ms, 1),
                                    "total_ttfa_ms": round(total_ms, 1),
                                }
                            )
            except Exception as exc:
                print(f"[StreamingKV] speak_stream error: {exc}")

        th = Thread(target=_gen_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def _launch_kv_tool_followup(
        self,
        session: NativeAudioSessionContext,
        tool_name: str,
        tool_result: Any,
        epoch: int,
    ) -> None:
        """Stream spoken report after an async tool completes, seamlessly queued behind any filler."""
        result_json = json.dumps(tool_result, ensure_ascii=False)

        def _followup_worker() -> None:
            # Wait briefly if initial filler stream is still finishing so KV seq_id=0 stays clean
            prev_th = session.active_gen_thread
            if prev_th is not None and prev_th.is_alive() and prev_th is not threading.current_thread():
                prev_th.join(timeout=3.0)

            with session.state_lock:
                if session.closed or session.generation_epoch != epoch:
                    return
                if not session.vocal_buffer.is_speaking_turn:
                    session.vocal_buffer.start_new_assistant_turn()

            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
            )

            def _event_iter() -> Iterator[LLMStreamEvent]:
                for ev in self.kv_client.turn_tool_result_stream(
                    tool_name=tool_name,
                    result_json=result_json,
                    max_tokens=160,
                    temperature=self.config.llm_temperature,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        piece = str(ev.get("text", ""))
                        for parsed_ev in parser.feed(piece):
                            if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                yield parsed_ev
                    elif ev.get("event") == "done":
                        break
                for parsed_ev in parser.finalize():
                    if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                        yield parsed_ev

            try:
                for ev_out in self._coalesce_post_first_clauses(_event_iter()):
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = ev_out.text.strip()
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                        session.current_planned_assistant_text += clause_text
                    wav = self.tts_backend.synthesize_clause(clause_text, session.speaker_profile, style=ev_out.style)
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if wav is not None and wav.numel() > 0:
                        session.vocal_buffer.enqueue_clause_waveform(wav, text=clause_text)
            except Exception as exc:
                print(f"[StreamingKV] tool_followup error: {exc}")

        th = Thread(target=_followup_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def _launch_kv_overlap_probe(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        chunk_24k: torch.Tensor,
        epoch: int,
        is_first: bool,
    ) -> None:
        gain = self._compute_mic_gain(session, chunk_24k)
        pcm_bytes = _pcm_24k_to_16k_f32_bytes(chunk_24k, gain=gain)
        spoken_so_far, remaining = session.vocal_buffer.get_current_and_remaining_text()
        if not remaining:
            planned = session.current_planned_assistant_text
            remaining = planned[len(spoken_so_far):] if planned.startswith(spoken_so_far) else planned
        if not remaining.strip():
            remaining = "（現在の文節をそのまま話し続けている）"

        def _ov_worker() -> None:
            yielded_spoken: Optional[str] = None
            try:
                if is_first:
                    self.kv_client.overlap_begin(ai_spoken=spoken_so_far, ai_remaining=remaining)
                res = self.kv_client.overlap_push_probe(pcm_f32_bytes=pcm_bytes)
                if not res.get("probed"):
                    return
                action = str(res.get("action", "CONTINUE"))
                p_int = float(res.get("p_int", 0.0))

                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.overlap_active:
                        return
                    session.overlap_events.append(
                        {"action": action, "p_int": p_int, "step_ms": res.get("step_ms", 0.0)}
                    )

                    if action == "CONTINUE":
                        session.vocal_buffer.set_provisional_duck(False)
                        session.vocal_buffer.set_hold(False)
                        st.overlap_consec_steer = 0
                        st.overlap_consec_yield = 0
                    elif action == "HOLD":
                        session.vocal_buffer.set_hold(True)
                        session.hold_started_frame = session.frame_index
                    elif action == "YIELD":
                        st.overlap_active = False
                        st.overlap_chunk_frames.clear()
                        session.generation_epoch += 1
                        fade_frame, yielded_spoken = session.vocal_buffer.interrupt_barge_in()
                        if st.overlap_audio:
                            st.begin_turn(
                                session.frame_index - len(st.overlap_audio) + 1,
                                [frame for frame, _ in st.overlap_audio],
                                voiced=sum(voiced for _, voiced in st.overlap_audio),
                                silence=st.overlap_silence_frames,
                            )
                            st.overlap_audio.clear()
                        session.pending_events.put(
                            {
                                "type": "barge_in",
                                "action": "YIELD",
                                "fade_frame": fade_frame,
                            }
                        )
                    elif action == "STEER":
                        st.overlap_consec_steer += 1
                        # Require 2 consecutive STEER hits or very high confidence (>= 0.78) to avoid
                        # false steering on stray late backchannels like 「なるほどね」.
                        if p_int >= 0.78 or st.overlap_consec_steer >= 2:
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            session.generation_epoch += 1
                            st.overlap_audio.clear()
                            steer_epoch = session.generation_epoch
                            self._launch_kv_steer_stream(session, steer_epoch)
                # Keep overlap_probe_in_flight set until the rewrite finishes.
                # The frame loop keeps collecting input without holding up audio.
                if yielded_spoken is not None:
                    try:
                        self.kv_client.overlap_end()
                    finally:
                        self.kv_client.turn_sync_interrupt(action="YIELD", spoken_text=yielded_spoken)
            except Exception as exc:
                print(f"[StreamingKV] overlap probe error: {exc}")
            finally:
                with session.state_lock:
                    st.overlap_probe_in_flight = False

        th = Thread(target=_ov_worker, daemon=True)
        session.overlap_thread = th
        th.start()

    def _launch_kv_steer_stream(self, session: NativeAudioSessionContext, epoch: int) -> None:
        def _steer_worker() -> None:
            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
            )
            truncated = False
            committed_before_steer = ""
            steered_parts: List[str] = []
            try:
                for ev in self.kv_client.overlap_steer_stream(
                    max_tokens=120,
                    temperature=self.config.llm_temperature,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        for pe in parser.feed(str(ev.get("text", ""))):
                            if pe.kind == "clause" and pe.text.strip():
                                clause_txt = pe.text.strip()
                                wav = self.tts_backend.synthesize_clause(
                                    clause_txt, session.speaker_profile, style=pe.style
                                )
                                if wav is not None and wav.numel() > 0:
                                    with session.state_lock:
                                        if session.closed or session.generation_epoch != epoch:
                                            return
                                        if not truncated:
                                            session.vocal_buffer.set_provisional_duck(False)
                                            session.vocal_buffer.set_hold(False)
                                            committed_before_steer, _ = session.vocal_buffer.truncate_after_current_clause()
                                            session.current_planned_assistant_text = clause_txt
                                            truncated = True
                                        else:
                                            session.current_planned_assistant_text += clause_txt
                                        steered_parts.append(clause_txt)
                                        session.vocal_buffer.enqueue_clause_waveform(wav, text=clause_txt)
                    elif ev.get("event") == "done":
                        break
                for pe in parser.finalize():
                    if pe.kind == "clause" and pe.text.strip():
                        clause_txt = pe.text.strip()
                        wav = self.tts_backend.synthesize_clause(
                            clause_txt, session.speaker_profile, style=pe.style
                        )
                        if wav is not None and wav.numel() > 0:
                            with session.state_lock:
                                if session.closed or session.generation_epoch != epoch:
                                    return
                                if not truncated:
                                    session.vocal_buffer.set_provisional_duck(False)
                                    session.vocal_buffer.set_hold(False)
                                    committed_before_steer, _ = session.vocal_buffer.truncate_after_current_clause()
                                    session.current_planned_assistant_text = clause_txt
                                    truncated = True
                                else:
                                    session.current_planned_assistant_text += clause_txt
                                steered_parts.append(clause_txt)
                                session.vocal_buffer.enqueue_clause_waveform(wav, text=clause_txt)
                steered_full = "".join(steered_parts).strip()
                if steered_full:
                    try:
                        self.kv_client.turn_sync_interrupt(
                            action="STEER",
                            spoken_text=committed_before_steer,
                            steered_text=steered_full,
                        )
                    except Exception:
                        pass
            except Exception as exc:
                print(f"[StreamingKV] steer_stream error: {exc}")

        th = Thread(target=_steer_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def step_waveform(
        self,
        session: NativeAudioSessionContext,
        user_pcm_frame: torch.Tensor,
        block_on_generation: bool = False,
        on_tool_complete: Optional[Any] = None,
        **kwargs: Any,
    ) -> NativeFrameStepResult:
        """80ms non-blocking full-duplex step driven by Streaming KV logits (no silence EoT timer)."""
        if self.is_mock:
            return super().step_waveform(
                session,
                user_pcm_frame,
                block_on_generation=block_on_generation,
                on_tool_complete=on_tool_complete,
            )

        f1d = user_pcm_frame.detach().to(dtype=torch.float32, device="cpu").view(-1)
        st = self._get_kv_state(session)

        # Drain completed async tool results and stream spoken follow-up reports
        while True:
            try:
                completed = session.tool_result_queue.get_nowait()
            except Empty:
                break
            with session.state_lock:
                cur_epoch = session.generation_epoch
                is_closed = session.closed
            if not is_closed and completed.epoch == cur_epoch:
                print(
                    f"[StreamingKV] ✅ TOOL_RESULT ({completed.tool_name}) -> {str(completed.result)[:140]}",
                    flush=True,
                )
                if on_tool_complete is not None:
                    try:
                        on_tool_complete(completed.tool_name, completed.result)
                    except Exception:
                        pass
                self._launch_kv_tool_followup(
                    session=session,
                    tool_name=completed.tool_name,
                    tool_result=completed.result,
                    epoch=cur_epoch,
                )

        # Drain pending UI metadata events
        barge_in_triggered = False
        bc_triggered = False
        bc_text = None
        recognized_user_text: Optional[str] = None
        user_asr_partial: Optional[str] = None
        dispatched_tool_call: Optional[str] = None
        fade_frame_override: Optional[torch.Tensor] = None
        while True:
            try:
                ev = session.pending_events.get_nowait()
                etype = ev.get("type")
                if etype == "barge_in":
                    barge_in_triggered = True
                    if ev.get("fade_frame") is not None:
                        fade_frame_override = ev["fade_frame"]
                elif etype == "backchannel":
                    bc_triggered = True
                    bc_text = ev.get("text")
                elif etype == "asr_partial":
                    user_asr_partial = str(ev.get("text") or "") or None
                elif etype == "asr_final":
                    recognized_user_text = str(ev.get("text") or "") or None
                elif etype == "tool_call":
                    tname = str(ev.get("name") or "")
                    targs = ev.get("arguments")
                    dispatched_tool_call = f"{tname}({json.dumps(targs, ensure_ascii=False)})" if targs else tname
            except Empty:
                break

        with session.state_lock:
            session.frame_index += 1
            frame_idx = session.frame_index
            epoch = session.generation_epoch
            # A concurrent YIELD clears the vocal buffer and starts listening
            # atomically. Never cancel that turn based on a stale speaking flag.
            ai_speaking = session.vocal_buffer.is_speaking_turn
            is_voiced, _rms = session.vad.step(f1d, ai_speaking=ai_speaking)

            if ai_speaking:
                # --- AI IS SPEAKING: Overlap Control on seq_id=1 ---
                if st.turn_active:
                    # Cancel any stale listening turn
                    st.turn_active = False
                    st.turn_chunk_frames.clear()
                    Thread(target=self.kv_client.turn_cancel, daemon=True).start()

                if self.active_input_mode == "audio_stream" and (is_voiced or st.overlap_audio):
                    st.overlap_audio.append((f1d.clone(), is_voiced))
                if is_voiced:
                    st.overlap_silence_frames = 0
                    st.overlap_chunk_frames.append(f1d)
                    if (
                        not st.overlap_active
                        and not st.overlap_probe_in_flight
                        and len(st.overlap_chunk_frames) >= self.overlap_start_voiced_frames
                    ):
                        st.overlap_active = True
                        session.vocal_buffer.set_provisional_duck(True, duck_gain=self.provisional_duck_gain)
                        chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                        st.overlap_chunk_frames.clear()
                        st.overlap_probe_in_flight = True
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=True)
                    elif st.overlap_active and not st.overlap_probe_in_flight and len(st.overlap_chunk_frames) >= self.chunk_frames:
                        chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                        st.overlap_chunk_frames.clear()
                        st.overlap_probe_in_flight = True
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=False)
                else:
                    st.overlap_silence_frames += 1
                    if st.overlap_silence_frames >= self.hold_auto_resume_silence_frames:
                        st.overlap_audio.clear()
                    if st.overlap_active:
                        st.overlap_chunk_frames.append(f1d)
                        # Flush one trailing chunk if silence follows overlap speech
                        if not st.overlap_probe_in_flight and len(st.overlap_chunk_frames) >= self.chunk_frames:
                            chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                            st.overlap_chunk_frames.clear()
                            st.overlap_probe_in_flight = True
                            self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=False)
                        if st.overlap_silence_frames >= self.hold_auto_resume_silence_frames:
                            session.vocal_buffer.set_hold(False)
                            session.vocal_buffer.set_provisional_duck(False)
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            Thread(target=self.kv_client.overlap_end, daemon=True).start()
                    else:
                        st.overlap_chunk_frames.clear()
            else:
                # --- AI IS SILENT: Continuous Context Turn Monitoring on seq_id=0 ---
                st.overlap_audio.clear()
                st.overlap_chunk_frames.clear()
                if st.overlap_active:
                    st.overlap_active = False
                    Thread(target=self.kv_client.overlap_end, daemon=True).start()

                if is_voiced:
                    st.turn_silence_frames = 0
                    st.turn_pause_bc_fired = False
                    # Zero-side-effect abort of any speculative 1st-clause draft when user resumes speaking!
                    if st.spec_first_clause is not None or st.spec_prefetch_in_flight:
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                    if not st.turn_active:
                        st.begin_turn(frame_idx, list(session.vad.preroll))
                    st.turn_voiced_frames += 1
                    st.turn_chunk_frames.append(f1d)
                elif st.turn_active:
                    st.turn_silence_frames += 1
                    st.turn_chunk_frames.append(f1d)
                    # Immediate 80ms-precision pause-sync backchannel:
                    # As soon as user pauses for 320ms (sil == 4) while latest context probe says P(W) >= 0.85,
                    # fire backchannel immediately without waiting for the next 400ms chunk boundary!
                    if (
                        self.enable_listening_backchannel
                        and st.turn_silence_frames == 4
                        and not st.turn_pause_bc_fired
                        and st.turn_voiced_frames >= 18
                        and st.turn_last_p_w >= 0.92
                        and st.turn_last_p_b < 0.08
                        and st.turn_last_p_s < 0.05
                        and (frame_idx - st.last_bc_frame) >= self.bc_cooldown_frames
                    ):
                        st.turn_pause_bc_fired = True
                        st.last_bc_frame = frame_idx
                        avoid = list(st.session_recent_bcs[-3:])
                        self._launch_kv_backchannel(session, st, epoch, reason="pause_sync_80ms", avoid_words=avoid)

                ready = st.turn_active and not st.turn_probe_in_flight and not st.overlap_probe_in_flight
                # Slow probes can leave a full chunk of silence on every step.
                # Prioritize the 1.6 s fallback once speech and trailing audio
                # have been submitted, never while a correction is still queued.
                submitted_silence = st.turn_silence_frames - len(st.turn_chunk_frames)
                if ready and st.turn_silence_frames >= 20 and submitted_silence >= 2 * self.chunk_frames:
                    recent_bc_copy = list(st.turn_bc_texts)
                    spec_ready = st.spec_first_clause
                    st.spec_first_clause = None
                    st.spec_prefetch_epoch += 1
                    st.turn_active = False
                    st.turn_chunk_frames.clear()
                    st.turn_bc_texts.clear()
                    st.delta_bw_ema = None
                    if st.turn_voiced_frames >= 4 and st.turn_last_p_i < 0.75:
                        final_asr = st.last_asr_text
                        st.last_asr_text = ""
                        if final_asr:
                            session.pending_events.put({"type": "asr_final", "text": final_asr})
                        print(
                            f"[StreamingKV] safety-commit after 1.6s silence (voiced={st.turn_voiced_frames})",
                            flush=True,
                        )
                        self._launch_kv_speak_stream(
                            session,
                            epoch,
                            probe_ms=0.0,
                            recent_bc=recent_bc_copy,
                            prefetched=spec_ready,
                        )
                    else:
                        st.last_asr_text = ""
                        Thread(target=self.kv_client.turn_cancel, daemon=True).start()
                elif ready and len(st.turn_chunk_frames) >= self.chunk_frames:
                    st.turn_probe_in_flight = True
                    turn_age = frame_idx - st.turn_start_frame
                    self._launch_kv_turn_probe(session, st, epoch, turn_age, frame_idx)

        # Pop 80ms audio frame from vocal cord buffer (or return 5ms fade-out frame on YIELD)
        if barge_in_triggered and fade_frame_override is not None:
            return NativeFrameStepResult(
                frame_index=frame_idx,
                ai_pcm_frame=fade_frame_override,
                text_piece="",
                is_muted=False,
                is_backchannel_frame=False,
                barge_in_triggered=True,
                backchannel_triggered=bc_triggered,
                backchannel_text=bc_text,
                user_backchannel_text="🛑 [YIELD] ターン譲り",
            )
        ai_pcm, text_piece, is_muted, is_bc_frame = session.vocal_buffer.pop_next_frame()
        return NativeFrameStepResult(
            frame_index=frame_idx,
            ai_pcm_frame=ai_pcm,
            text_piece=text_piece,
            is_muted=is_muted,
            is_backchannel_frame=is_bc_frame,
            barge_in_triggered=barge_in_triggered,
            backchannel_triggered=bc_triggered,
            backchannel_text=bc_text,
            recognized_user_text=recognized_user_text,
            user_asr_partial=user_asr_partial,
            dispatched_tool_call=dispatched_tool_call,
        )
