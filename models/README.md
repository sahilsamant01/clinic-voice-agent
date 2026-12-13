# models

## silero_vad.onnx

Voice activity detection model (Silero VAD v5, 16 kHz).

- Source: https://github.com/snakers4/silero-vad, file `src/silero_vad/data/silero_vad.onnx` (master, downloaded 2026-12-13)
- Size: 2,204,103 bytes
- SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- License: MIT, Copyright (c) 2020-present Silero Team

Verify: `shasum -a 256 models/silero_vad.onnx`

The server checks this hash at startup and refuses to run with a
different file (D-007): a model is code, and a swapped file would change
behaviour silently.
