// Plays the agent's voice. Runs on the browser's audio thread (D-010).
//
// Audio arrives from the server in bursts (network, Deepgram making it
// faster than real time), but the speaker needs exactly 128 samples every
// 8 ms. So: a queue. We wait until START_MS of audio is buffered (a jitter
// buffer: a small cushion against the next burst arriving late), then
// play steadily. If the queue runs dry we play silence; if it stays dry
// for DRAIN_MS we call the agent "done speaking".
//
// Messages in:  {turn, samples: ArrayBuffer of int16}   queue audio
//               {cmd: "stop"}                           drop everything now
// Messages out: {event: "started", turn}                first sample played
//               {event: "drained"}                      nothing left to play

const START_MS = 60;
const START_WAIT_MS = 100; // a clip shorter than START_MS still starts after this
const DRAIN_MS = 200;

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];      // [{turn, samples: Int16Array, offset}]
    this.queued = 0;      // samples waiting
    this.state = "idle";  // idle -> buffering -> playing -> idle
    this.waited = 0;      // samples of time spent buffering
    this.dry = 0;         // samples of time with nothing to play
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  ms(samples) { return (samples / sampleRate) * 1000; }

  onMessage(msg) {
    if (msg.cmd === "stop") {
      const wasPlaying = this.state === "playing";
      this.queue = [];
      this.queued = 0;
      this.state = "idle";
      if (wasPlaying) this.port.postMessage({ event: "drained" });
      return;
    }
    const samples = new Int16Array(msg.samples);
    this.queue.push({ turn: msg.turn, samples, offset: 0 });
    this.queued += samples.length;
    if (this.state === "idle") {
      this.state = "buffering";
      this.waited = 0;
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    out.fill(0);

    if (this.state === "buffering") {
      this.waited += out.length;
      if (this.ms(this.queued) < START_MS && this.ms(this.waited) < START_WAIT_MS) return true;
      this.state = "playing";
      this.dry = 0;
      this.port.postMessage({ event: "started", turn: this.queue[0].turn });
    }
    if (this.state !== "playing") return true;

    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      const n = Math.min(out.length - i, head.samples.length - head.offset);
      for (let k = 0; k < n; k++) out[i + k] = head.samples[head.offset + k] / 0x8000;
      i += n;
      head.offset += n;
      this.queued -= n;
      if (head.offset === head.samples.length) this.queue.shift();
    }
    if (i < out.length) {          // ran dry during this block
      this.dry += out.length - i;
      if (this.ms(this.dry) >= DRAIN_MS) {
        this.state = "idle";
        this.port.postMessage({ event: "drained" });
      }
    } else {
      this.dry = 0;
    }
    return true;
  }
}

registerProcessor("playback", PlaybackProcessor);
