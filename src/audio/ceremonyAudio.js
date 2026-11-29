/**
 * Speech synthesis + lip-sync viseme stream + procedural ceremonial Web Audio soundscape.
 */

const VISEME_CYCLE = [
  'viseme_aa',
  'viseme_O',
  'viseme_E',
  'viseme_PP',
  'viseme_I',
  'viseme_DD',
  'viseme_SS',
  'viseme_nn',
  'viseme_RR',
  'viseme_U',
];

function charToViseme(ch) {
  const c = ch.toLowerCase();
  if ('aàáâ'.includes(c)) return 'viseme_aa';
  if ('eéè'.includes(c)) return 'viseme_E';
  if ('iy'.includes(c)) return 'viseme_I';
  if ('oó'.includes(c)) return 'viseme_O';
  if ('uúw'.includes(c)) return 'viseme_U';
  if ('bmp'.includes(c)) return 'viseme_PP';
  if ('fv'.includes(c)) return 'viseme_FF';
  if ('szc'.includes(c)) return 'viseme_SS';
  if ('tdnl'.includes(c)) return 'viseme_DD';
  if ('kg'.includes(c)) return 'viseme_kk';
  if ('r'.includes(c)) return 'viseme_RR';
  return 'viseme_aa';
}

export class CeremonyAudio {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.muted = false;
    this.selectedVoice = null;
    this._activeTimer = null;
    this._visemeRaf = null;
    this._speaking = false;
    this._igniteNoiseBuf = null;
    this._initVoices();
  }

  _initVoices() {
    if (!('speechSynthesis' in window)) return;
    const pickVoice = () => {
      const voices = window.speechSynthesis.getVoices();
      if (!voices.length) return;
      const preferredNames = [
        'Heera',
        'Neerja',
        'Raveena',
        'Priya',
        'Google UK English Female',
        'Google US English',
        'Samantha',
        'Victoria',
        'Jenny',
        'Aria',
        'Zira',
        'Female',
      ];
      for (const name of preferredNames) {
        const match = voices.find((v) =>
          v.name.toLowerCase().includes(name.toLowerCase())
        );
        if (match) {
          this.selectedVoice = match;
          return;
        }
      }
      this.selectedVoice =
        voices.find((v) => v.lang.startsWith('en-IN')) ||
        voices.find((v) => v.lang.startsWith('en')) ||
        voices[0];
    };
    pickVoice();
    window.speechSynthesis.addEventListener('voiceschanged', pickVoice);
  }

  unlock() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        this.ctx = new AudioCtx();
        this.masterGain = this.ctx.createGain();
        this.masterGain.gain.value = this.muted ? 0 : 0.7;
        this.masterGain.connect(this.ctx.destination);
      }
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    if (this.ctx && !this._igniteNoiseBuf) {
      const bufSize = Math.floor(this.ctx.sampleRate * 0.32);
      const buf = this.ctx.createBuffer(1, bufSize, this.ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < bufSize; i++) {
        data[i] = (Math.random() * 2 - 1) * (1 - i / bufSize);
      }
      this._igniteNoiseBuf = buf;
    }
    // Warm up speechSynthesis inside user gesture
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(
        muted ? 0 : 0.7,
        this.ctx.currentTime,
        0.04
      );
    }
    if (muted && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  stopSpeech() {
    this._speaking = false;
    if (this._activeTimer) {
      clearTimeout(this._activeTimer);
      this._activeTimer = null;
    }
    if (this._visemeRaf) {
      cancelAnimationFrame(this._visemeRaf);
      this._visemeRaf = null;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  }

  /**
   * Speaks a line with Web Speech API and drives syllable-level lip-sync visemes.
   */
  speak(text, { onViseme, onEnd } = {}) {
    this.stopSpeech();
    this._speaking = true;

    const words = text.split(/\s+/).filter(Boolean);
    const approxDurationMs = Math.max(2200, words.length * 410);
    const startTime = performance.now();
    let currentWord = words[0] || '';
    let finished = false;

    const finish = () => {
      if (finished) return;
      finished = true;
      this._speaking = false;
      if (this._activeTimer) clearTimeout(this._activeTimer);
      if (this._visemeRaf) cancelAnimationFrame(this._visemeRaf);
      onViseme?.('viseme_sil', 0);
      onEnd?.();
    };

    const tickVisemes = () => {
      if (!this._speaking) return;
      const elapsed = performance.now() - startTime;
      const t = elapsed * 0.001;
      const letterIdx = Math.floor(elapsed / 95) % Math.max(1, currentWord.length);
      const ch = currentWord[letterIdx] || 'a';
      const viseme = charToViseme(ch);
      const openness = 0.42 + 0.38 * Math.abs(Math.sin(t * 11.5));
      onViseme?.(viseme, openness);
      this._visemeRaf = requestAnimationFrame(tickVisemes);
    };
    this._visemeRaf = requestAnimationFrame(tickVisemes);

    if (!this.muted && 'speechSynthesis' in window) {
      const utter = new SpeechSynthesisUtterance(text);
      if (this.selectedVoice) utter.voice = this.selectedVoice;
      utter.lang = this.selectedVoice?.lang || 'en-IN';
      utter.pitch = 1.12;
      utter.rate = 0.94;
      utter.volume = 1.0;

      utter.onboundary = (ev) => {
        if (typeof ev.charIndex === 'number') {
          const slice = text.slice(ev.charIndex).split(/\s+/)[0];
          if (slice) currentWord = slice;
        }
      };

      utter.onend = () => {
        setTimeout(finish, 180);
      };
      utter.onerror = () => {
        // Let fallback timer finish gracefully so lip-sync still plays
      };

      window.speechSynthesis.speak(utter);
    }

    // Guaranteed completion guard in case speechSynthesis is muted/blocked/missing
    this._activeTimer = setTimeout(finish, approxDurationMs + 950);
  }

  playTempleBell(baseFreq = 528, duration = 2.6, gainLevel = 0.16) {
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    const partials = [
      { ratio: 1.0, amp: 1.0, dec: duration },
      { ratio: 2.0, amp: 0.48, dec: duration * 0.72 },
      { ratio: 2.756, amp: 0.25, dec: duration * 0.5 },
      { ratio: 4.07, amp: 0.14, dec: duration * 0.35 },
    ];
    for (const p of partials) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(baseFreq * p.ratio, now);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(gainLevel * p.amp, now + 0.014);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + p.dec);
      osc.connect(gain);
      gain.connect(this.masterGain);
      osc.start(now);
      osc.stop(now + p.dec + 0.05);
    }
  }

  playCandlePickup() {
    this.playTempleBell(784, 1.4, 0.11);
    setTimeout(() => this.playTempleBell(1046.5, 1.2, 0.08), 110);
  }

  playWickIgnite(index) {
    if (!this.ctx || !this.masterGain || this.muted) return;
    const now = this.ctx.currentTime;
    // Soft warm flame whoosh via cached filtered noise buffer (zero runtime loop)
    if (this._igniteNoiseBuf) {
      const noise = this.ctx.createBufferSource();
      noise.buffer = this._igniteNoiseBuf;
      const filter = this.ctx.createBiquadFilter();
      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(620, now);
      filter.frequency.exponentialRampToValueAtTime(1400, now + 0.25);
      const nGain = this.ctx.createGain();
      nGain.gain.setValueAtTime(0.16, now);
      nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.3);
      noise.connect(filter);
      filter.connect(nGain);
      nGain.connect(this.masterGain);
      noise.start(now);
    }

    // Ascending pentatonic chime per wick
    const scale = [523.25, 587.33, 659.25, 783.99, 1046.5];
    this.playTempleBell(scale[index % scale.length], 1.7, 0.12);
  }

  playGrandFinale() {
    const notes = [523.25, 659.25, 783.99, 1046.5];
    notes.forEach((freq, i) => {
      setTimeout(() => this.playTempleBell(freq, 3.4, 0.14), i * 130);
    });
  }
}

export { VISEME_CYCLE };
