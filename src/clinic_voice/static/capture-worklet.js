// Runs on the browser's audio thread, not the page's main thread.
// Why: the main thread can freeze (layout, garbage collection, a busy
// tab). The audio thread keeps a steady clock, so we never drop samples.
//
// Chrome hands us 128 float samples at a time, each between -1.0 and 1.0.
// We convert each to a 16-bit integer and collect 320 of them
// (20 ms at 16 kHz) before sending one frame to the main thread.

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.frameSamples = options.processorOptions.frameSamples;
    this.frame = new Int16Array(this.frameSamples);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0][0]; // first input, first (mono) channel
    if (!channel) return true;    // mic not delivering yet

    for (let i = 0; i < channel.length; i++) {
      // Clamp: loud input can slightly exceed 1.0, which would wrap
      // around to a large negative integer and click.
      const s = Math.max(-1, Math.min(1, channel[i]));
      // Int16 range is -32768..32767, so negative and positive scale differ.
      this.frame[this.filled++] = s < 0 ? s * 0x8000 : s * 0x7fff;

      if (this.filled === this.frameSamples) {
        // Transfer (not copy) the buffer to the main thread, then start a
        // fresh one: after transfer this side can no longer touch it.
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(this.frameSamples);
        this.filled = 0;
      }
    }
    return true; // keep the processor alive
  }
}

registerProcessor("capture", CaptureProcessor);
