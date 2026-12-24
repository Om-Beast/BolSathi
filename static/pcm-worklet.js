// Captures mic audio on the audio thread, resamples to 16 kHz and posts 20 ms Int16 frames.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // input samples per output sample
    this.t = 0;                      // read position in the current block (may be -1..0 => prev sample)
    this.prev = 0;
    this.frame = new Int16Array(320);
    this.n = 0;
  }

  push(s) {
    const v = Math.max(-1, Math.min(1, s));
    this.frame[this.n++] = v < 0 ? v * 32768 : v * 32767;
    if (this.n === this.frame.length) {
      this.port.postMessage(this.frame.buffer.slice(0));
      this.n = 0;
    }
  }

  process(inputs) {
    const x = inputs[0] && inputs[0][0];
    if (!x) return true;
    const L = x.length;
    while (this.t < L - 1) {
      const i = Math.floor(this.t);
      const frac = this.t - i;
      const a = i < 0 ? this.prev : x[i];
      const b = x[i + 1];
      this.push(a + (b - a) * frac);
      this.t += this.ratio;
    }
    this.t -= L;
    this.prev = x[L - 1];
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
