"""Play a WAV file into the running server as if someone were speaking.

Usage:
    uv run python scripts/stream_wav.py recordings/<file>.wav [agent-out.wav]

With a second path, the agent's spoken replies are saved there to listen to.

Sends 20 ms frames at real-time speed (the server, and Deepgram, see the
same timing a live mic would produce), then prints every message the
server sends back, with the time since streaming started.

This is the seed of the scripted eval harness: same audio in, every time.
COSTS DEEPGRAM CREDIT: about $0.0077 per minute of audio, plus about
$0.03 per 1,000 characters the agent speaks (greeting included).
"""

import asyncio
import json
import sys
import time
import wave

import websockets

URL = "ws://127.0.0.1:8000/ws/audio"
ORIGIN = "http://localhost:8000"
FRAME_SAMPLES = 320  # 20 ms at 16 kHz


async def stream(path: str, save_agent: str | None = None, linger_s: float = 3.0) -> None:
    with wave.open(path) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            sys.exit("need 16 kHz 16-bit mono WAV")
        audio = w.readframes(w.getnframes())
    frames = [audio[i:i + FRAME_SAMPLES * 2] for i in range(0, len(audio), FRAME_SAMPLES * 2)]
    print(f"{path}: {len(frames)} frames, {len(audio) / 32000:.2f} s")

    async with websockets.connect(URL, origin=ORIGIN) as ws:
        await ws.send(json.dumps({"type": "start", "sample_rate": 16000, "encoding": "linear16"}))
        t0 = time.monotonic()

        async def send_frames() -> None:
            for i, frame in enumerate(frames):
                # Schedule against t0, not "sleep 20 ms after each send":
                # small delays would otherwise add up and drift.
                await asyncio.sleep(max(0.0, t0 + i * 0.02 - time.monotonic()))
                await ws.send(frame)
            # Linger so the last reply is spoken in full before we hang up.
            await asyncio.sleep(linger_s)
            await ws.send(json.dumps({"type": "stop"}))
            print(f"{time.monotonic() - t0:6.2f}s  -> stop sent")

        sender = asyncio.create_task(send_frames())
        agent_audio = bytearray()
        audio_bytes: dict[int, int] = {}
        audio_turn = 0
        try:
            async for raw in ws:
                if isinstance(raw, bytes):  # the agent's voice (step 6)
                    agent_audio += raw
                    audio_bytes[audio_turn] = audio_bytes.get(audio_turn, 0) + len(raw)
                    continue
                msg = json.loads(raw)
                if msg.get("type") == "audio_start":
                    audio_turn = msg["turn"]
                tag = "FINAL  " if msg.get("is_final") else "interim"
                if msg.get("type") != "transcript":
                    tag = msg.get("type", "?")
                print(f"{time.monotonic() - t0:6.2f}s  {tag}  {msg.get('text', msg)}")
        except websockets.exceptions.ConnectionClosed:
            pass
        await sender
        print(f"{time.monotonic() - t0:6.2f}s  closed: {ws.close_code} {ws.close_reason}")
        for turn, n in sorted(audio_bytes.items()):
            print(f"         agent audio turn {turn}: {n / 32000:.2f} s")
        if save_agent and agent_audio:
            with wave.open(save_agent, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(bytes(agent_audio))
            print(f"         saved agent audio to {save_agent}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    asyncio.run(stream(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None))
