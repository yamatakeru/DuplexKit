"""Drive the real frame loop and probe workers, without a model or audio devices."""

from threading import Event, current_thread
from unittest.mock import Mock

import pytest
import torch

from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime import streaming_kv_duplex as runtime


@pytest.fixture
def conversation(monkeypatch):
    brain = Mock()
    brain.reset_session.return_value = {"input_mode": "audio_stream", "step_ms": 240}
    brain.overlap_push_probe.return_value = {"probed": True, "action": "YIELD"}
    brain.turn_push_probe.return_value = {"probed": False}
    engine = runtime.StreamingKVDuplexEngine(
        DuplexKitConfig(tts_backend="formant_mock"), kv_brain=brain
    )
    session = engine.start_session("test")
    session.vocal_buffer.enqueue_clause_waveform(torch.ones(1, 1, 1920 * 90), text="test")
    # Label every frame (including pauses) so gaps and duplicates are observable.
    monkeypatch.setattr(runtime, "_pcm_24k_to_16k_f32_bytes",
                        lambda wav, gain: bytes(wav[::1920].int().tolist()))

    def feed(index, voiced=True):
        session.vad.step = lambda frame_1d, ai_speaking: (voiced, 0.1)
        return engine.step_waveform(session, torch.full((1920,), float(index)))

    yield engine, session, brain, feed
    session.close()


def test_yield_keeps_interrupted_audio_in_order_while_sync_blocks(conversation):
    engine, session, brain, feed = conversation
    syncing, release, delivered = Event(), Event(), Event()
    received = []

    def sync(**kwargs):
        syncing.set()
        release.wait(5)

    def push(pcm_f32_bytes, **kwargs):
        received.extend(pcm_f32_bytes)
        if len(received) >= 12:
            delivered.set()
        return {"probed": False}

    brain.turn_sync_interrupt.side_effect = sync
    brain.turn_push_probe.side_effect = push
    try:
        # A false start and a pause before the three consecutive voiced frames.
        for i in range(1, 8):
            feed(i, voiced=i not in (3, 4))
        assert syncing.wait(2)
        for i in range(8, 12):
            feed(i)
        assert not brain.turn_push_probe.called
    finally:
        release.set()
    session.overlap_thread.join(2)
    feed(12)
    assert delivered.wait(2)
    assert received == list(range(1, 13))


def test_failed_submission_leaves_unsent_audio_before_new_frames(conversation):
    engine, session, brain, feed = conversation
    st = engine._get_kv_state(session)
    # Queue ten frames, fail on the second submission, then resume.
    st.begin_turn(1, [torch.full((1920,), float(i)) for i in range(1, 10)], voiced=9)
    calls, workers = [], []
    failed, resumed = Event(), Event()

    def push(pcm_f32_bytes, **kwargs):
        calls.append(list(pcm_f32_bytes))
        workers.append(current_thread())
        if len(calls) == 2:
            failed.set()
            raise ConnectionError("acceptance unknown")
        if len(calls) == 3:
            resumed.set()
        return {"probed": False}

    brain.turn_push_probe.side_effect = push
    session.vocal_buffer.reset()
    feed(10)
    assert failed.wait(2)
    workers[-1].join(2)
    feed(11)
    assert resumed.wait(2)
    workers[-1].join(2)
    assert calls == [[1, 2, 3], [4, 5, 6], [7, 8, 9, 10, 11]]


def test_probe_finishes_its_batch_even_when_more_frames_arrive(conversation):
    engine, session, brain, feed = conversation
    session.vocal_buffer.reset()
    st = engine._get_kv_state(session)
    st.begin_turn(1, [torch.full((1920,), float(i)) for i in range(1, 7)], voiced=6)
    started, release = Event(), Event()
    workers = []

    def push(**kwargs):
        workers.append(current_thread())
        started.set()
        release.wait(5)
        return {"probed": True, "p_w": 1.0}

    brain.turn_push_probe.side_effect = push
    try:
        feed(7)
        assert started.wait(2)
        for i in range(8, 16):
            feed(i)
    finally:
        release.set()
    workers[0].join(2)
    assert not st.turn_probe_in_flight
    assert [list(c.kwargs["pcm_f32_bytes"]) for c in brain.turn_push_probe.call_args_list] == [
        [1, 2, 3], [4, 5, 6, 7]
    ]
    assert [int(frame[0]) for frame in st.turn_chunk_frames] == list(range(8, 16))


def test_silence_fallback_is_not_starved_by_queued_silence(conversation, monkeypatch):
    engine, session, brain, feed = conversation
    session.vocal_buffer.reset()
    st = engine._get_kv_state(session)
    st.begin_turn(1, [torch.zeros(1920) for _ in range(3)], voiced=8, silence=19)
    speak = Mock()
    monkeypatch.setattr(engine, "_launch_kv_speak_stream", speak)
    feed(28, voiced=False)
    speak.assert_called_once()
    assert not brain.turn_push_probe.called


def test_non_yield_does_not_leak_into_next_interruption(conversation):
    engine, session, brain, feed = conversation
    brain.overlap_push_probe.return_value = {"probed": True, "action": "CONTINUE"}
    for i in range(1, 4):
        feed(i)
    session.overlap_thread.join(2)
    for i in range(engine.hold_auto_resume_silence_frames):
        feed(4 + i, voiced=False)
        session.overlap_thread.join(2)
    assert not brain.turn_push_probe.called
    brain.overlap_push_probe.return_value = {"probed": True, "action": "YIELD"}
    for i in range(20, 23):
        feed(i)
    session.overlap_thread.join(2)
    pushed = Event()
    brain.turn_push_probe.side_effect = lambda **kwargs: pushed.set() or {"probed": False}
    feed(23, voiced=False)
    assert pushed.wait(2)
    assert list(brain.turn_push_probe.call_args_list[0].kwargs["pcm_f32_bytes"])[:3] == [20, 21, 22]
