/* Text-Guided Speech Restoration — Interactive Listening Studio & Results Engine
 * Zero-dependency Vanilla JS: Web Audio waveform/spectrogram visualizer with gap overlays,
 * seamless A/B timestamp-preserving playback, word-level ASR diffing, and SVG/DOM charts.
 */

(() => {
  "use strict";

  /* ==========================================================================
     1. Verified Frozen Held-Out Test Master Data (kaggle_10, 400 clips x 3)
     ========================================================================== */
  const TEST_MASTER = [
    {
      id: "wave_unet_null",
      system: "Wave-U-Net 05b",
      short: "Wave-U-Net (no text)",
      group: "core",
      family: "baseline",
      mode: "null",
      kind: "baseline",
      mild:    { wer: 0.1707, cer: 0.0956, utmos: 3.477, lsd: 1.738, pesq: 2.330, stoi: 0.951, sisdr: 13.76 },
      medium:  { wer: 0.2976, cer: 0.1859, utmos: 3.217, lsd: 3.788, pesq: 1.768, stoi: 0.867, sisdr: 8.61 },
      extreme: { wer: 0.4970, cer: 0.3531, utmos: 2.863, lsd: 8.117, pesq: 1.311, stoi: 0.706, sisdr: 3.82 },
    },
    {
      id: "a_audio_null",
      system: "Method A · Audio-only (8.6M)",
      short: "Method A Audio-only",
      group: "core",
      family: "method_a",
      mode: "null",
      kind: "null",
      mild:    { wer: 0.1196, cer: 0.0624, utmos: 3.455, lsd: 1.269, pesq: 2.416, stoi: 0.962, sisdr: 9.72 },
      medium:  { wer: 0.2408, cer: 0.1479, utmos: 3.111, lsd: 2.792, pesq: 1.791, stoi: 0.901, sisdr: 5.16 },
      extreme: { wer: 0.5333, cer: 0.3508, utmos: 2.637, lsd: 5.974, pesq: 1.300, stoi: 0.763, sisdr: 0.04 },
    },
    {
      id: "a_naive_oracle",
      system: "Method A · Text Naive (14.0M)",
      short: "Method A Naive (oracle · collapse)",
      group: "method_a",
      family: "method_a",
      mode: "oracle",
      kind: "collapse",
      mild:    { wer: 0.1193, cer: 0.0637, utmos: 3.466, lsd: 1.279, pesq: 2.395, stoi: 0.962, sisdr: 9.67 },
      medium:  { wer: 0.2466, cer: 0.1470, utmos: 3.097, lsd: 2.815, pesq: 1.775, stoi: 0.901, sisdr: 5.12 },
      extreme: { wer: 0.5378, cer: 0.3662, utmos: 2.621, lsd: 6.054, pesq: 1.291, stoi: 0.759, sisdr: 0.00 },
    },
    {
      id: "a_naive_null",
      system: "Method A · Text Naive (14.0M)",
      short: "Method A Naive (null)",
      group: "method_a",
      family: "method_a",
      mode: "null",
      kind: "collapse",
      mild:    { wer: 0.1167, cer: 0.0609, utmos: 3.462, lsd: 1.278, pesq: 2.392, stoi: 0.962, sisdr: 9.65 },
      medium:  { wer: 0.2437, cer: 0.1451, utmos: 3.104, lsd: 2.816, pesq: 1.775, stoi: 0.900, sisdr: 5.15 },
      extreme: { wer: 0.5292, cer: 0.3590, utmos: 2.635, lsd: 6.075, pesq: 1.287, stoi: 0.758, sisdr: 0.01 },
    },
    {
      id: "a_naive_shuffled",
      system: "Method A · Text Naive (14.0M)",
      short: "Method A Naive (shuffled)",
      group: "method_a",
      family: "method_a",
      mode: "shuffled",
      kind: "collapse",
      mild:    { wer: 0.1196, cer: 0.0630, utmos: 3.462, lsd: 1.279, pesq: 2.393, stoi: 0.962, sisdr: 9.67 },
      medium:  { wer: 0.2466, cer: 0.1477, utmos: 3.098, lsd: 2.824, pesq: 1.772, stoi: 0.900, sisdr: 5.11 },
      extreme: { wer: 0.5368, cer: 0.3694, utmos: 2.631, lsd: 6.069, pesq: 1.291, stoi: 0.758, sisdr: 0.00 },
    },
    {
      id: "a_full_oracle",
      system: "Method A · Full CTC+CFG (14.0M)",
      short: "Method A Full (oracle)",
      group: "core",
      family: "method_a",
      mode: "oracle",
      kind: "oracle",
      mild:    { wer: 0.1107, cer: 0.0581, utmos: 3.356, lsd: 1.267, pesq: 2.337, stoi: 0.958, sisdr: 9.56 },
      medium:  { wer: 0.1640, cer: 0.0904, utmos: 3.027, lsd: 2.670, pesq: 1.790, stoi: 0.902, sisdr: 4.97 },
      extreme: { wer: 0.3113, cer: 0.1888, utmos: 2.629, lsd: 5.560, pesq: 1.315, stoi: 0.780, sisdr: -0.06 },
    },
    {
      id: "a_full_noisy",
      system: "Method A · Full CTC+CFG (14.0M)",
      short: "Method A Full (noisy ASR)",
      group: "method_a",
      family: "method_a",
      mode: "noisy_asr",
      kind: "noisy",
      mild:    { wer: 0.1231, cer: 0.0660, utmos: 3.356, lsd: 1.274, pesq: 2.330, stoi: 0.958, sisdr: 9.58 },
      medium:  { wer: 0.2105, cer: 0.1229, utmos: 3.015, lsd: 2.782, pesq: 1.764, stoi: 0.897, sisdr: 4.98 },
      extreme: { wer: 0.4555, cer: 0.3034, utmos: 2.562, lsd: 6.071, pesq: 1.283, stoi: 0.757, sisdr: -0.10 },
    },
    {
      id: "a_full_null",
      system: "Method A · Full CTC+CFG (14.0M)",
      short: "Method A Full (null)",
      group: "method_a",
      family: "method_a",
      mode: "null",
      kind: "null",
      mild:    { wer: 0.1254, cer: 0.0676, utmos: 3.370, lsd: 1.298, pesq: 2.345, stoi: 0.959, sisdr: 9.62 },
      medium:  { wer: 0.2472, cer: 0.1517, utmos: 3.000, lsd: 2.871, pesq: 1.734, stoi: 0.895, sisdr: 5.07 },
      extreme: { wer: 0.5356, cer: 0.3557, utmos: 2.522, lsd: 6.108, pesq: 1.279, stoi: 0.756, sisdr: -0.04 },
    },
    {
      id: "a_full_shuffled",
      system: "Method A · Full CTC+CFG (14.0M)",
      short: "Method A Full (shuffled)",
      group: "method_a",
      family: "method_a",
      mode: "shuffled",
      kind: "shuffled",
      mild:    { wer: 0.1295, cer: 0.0669, utmos: 3.315, lsd: 1.326, pesq: 2.269, stoi: 0.956, sisdr: 9.50 },
      medium:  { wer: 0.2782, cer: 0.1720, utmos: 2.943, lsd: 3.046, pesq: 1.666, stoi: 0.886, sisdr: 5.04 },
      extreme: { wer: 0.5652, cer: 0.3879, utmos: 2.489, lsd: 6.447, pesq: 1.253, stoi: 0.739, sisdr: -0.05 },
    },
    {
      id: "b_hybrid_oracle",
      system: "Method B · F5-TTS Hybrid (337M)",
      short: "Method B Hybrid (oracle)",
      group: "core",
      family: "method_b",
      mode: "oracle",
      kind: "oracle",
      mild:    { wer: 0.1053, cer: 0.0530, utmos: 3.544, lsd: 1.392, pesq: 2.801, stoi: 0.968, sisdr: 13.19 },
      medium:  { wer: 0.1081, cer: 0.0566, utmos: 3.331, lsd: 2.676, pesq: 2.155, stoi: 0.932, sisdr: 7.16 },
      extreme: { wer: 0.1053, cer: 0.0520, utmos: 3.127, lsd: 4.976, pesq: 1.564, stoi: 0.854, sisdr: 1.84 },
    },
    {
      id: "b_hybrid_noisy",
      system: "Method B · F5-TTS Hybrid (337M)",
      short: "Method B Hybrid (noisy ASR)",
      group: "method_b",
      family: "method_b",
      mode: "noisy_asr",
      kind: "noisy",
      mild:    { wer: 0.1136, cer: 0.0575, utmos: 3.542, lsd: 1.397, pesq: 2.775, stoi: 0.968, sisdr: 13.18 },
      medium:  { wer: 0.1955, cer: 0.1128, utmos: 3.311, lsd: 2.847, pesq: 2.068, stoi: 0.921, sisdr: 7.21 },
      extreme: { wer: 0.4112, cer: 0.2708, utmos: 3.064, lsd: 5.948, pesq: 1.404, stoi: 0.795, sisdr: 1.99 },
    },
    {
      id: "b_hybrid_null",
      system: "Method B · F5-TTS Hybrid (337M)",
      short: "Method B Hybrid (null)",
      group: "method_b",
      family: "method_b",
      mode: "null",
      kind: "null",
      mild:    { wer: 0.1308, cer: 0.0714, utmos: 3.454, lsd: 1.529, pesq: 2.574, stoi: 0.962, sisdr: 13.01 },
      medium:  { wer: 0.2928, cer: 0.1762, utmos: 3.138, lsd: 3.262, pesq: 1.825, stoi: 0.898, sisdr: 7.16 },
      extreme: { wer: 0.5662, cer: 0.3816, utmos: 2.823, lsd: 6.354, pesq: 1.322, stoi: 0.769, sisdr: 1.84 },
    },
    {
      id: "b_hybrid_shuffled",
      system: "Method B · F5-TTS Hybrid (337M)",
      short: "Method B Hybrid (shuffled)",
      group: "method_b",
      family: "method_b",
      mode: "shuffled",
      kind: "shuffled",
      mild:    { wer: 0.1362, cer: 0.0727, utmos: 3.531, lsd: 1.509, pesq: 2.614, stoi: 0.962, sisdr: 13.17 },
      medium:  { wer: 0.2944, cer: 0.1854, utmos: 3.270, lsd: 3.232, pesq: 1.839, stoi: 0.897, sisdr: 7.24 },
      extreme: { wer: 0.5850, cer: 0.3915, utmos: 2.963, lsd: 6.396, pesq: 1.323, stoi: 0.765, sisdr: 1.98 },
    },
  ];

  const METRIC_META = {
    wer:   { label: "Word Error Rate (WER ↓)", lowerBetter: true,  digits: 4, caption: "Lower is better. Computed with unified GuardedWhisperTranscriber (max_new_tokens=96, no_repeat_ngram_size=4)." },
    cer:   { label: "Character Error Rate (CER ↓)", lowerBetter: true,  digits: 4, caption: "Lower is better. Character-level edit distance against normalized ground-truth transcripts." },
    utmos: { label: "UTMOS Naturalness (↑)", lowerBetter: false, digits: 3, caption: "Higher is better (1–5 scale). Reference-free perceptual quality; can reward fluent wrong words." },
    pesq:  { label: "Wideband PESQ (↑)", lowerBetter: false, digits: 3, caption: "Higher is better. ITU-T P.862.2 perceptual quality relative to clean 16 kHz reference." },
    stoi:  { label: "STOI Acoustic Intelligibility (↑)", lowerBetter: false, digits: 3, caption: "Higher is better (0–1 scale). Short-time spectral envelope correlation with clean speech." },
    lsd:   { label: "Log-Spectral Distance (LSD dB ↓)", lowerBetter: true,  digits: 3, caption: "Lower is better. Phase-invariant STFT spectral distance in dB (n_fft=512, hop=128)." },
    sisdr: { label: "SI-SDR Waveform Fidelity (dB ↑)", lowerBetter: false, digits: 2, caption: "Higher is better. Sample-level phase-sensitive metric; naturally penalizes neural Mel vocoders." },
  };

  const CI_WITHIN = [
    { label: "Method A · null − oracle", sub: "Extreme", delta: 22.42, lo: 20.03, hi: 24.87, sig: true },
    { label: "Method A · shuffled − oracle", sub: "Extreme", delta: 25.39, lo: 22.87, hi: 27.95, sig: true },
    { label: "Method A · noisy ASR − oracle", sub: "Extreme", delta: 14.42, lo: 12.18, hi: 16.81, sig: true },
    { label: "Method A · null − oracle", sub: "Medium", delta: 8.33, lo: 6.85, hi: 9.78, sig: true },
    { label: "Method A · null − oracle", sub: "Mild", delta: 1.47, lo: 0.64, hi: 2.33, sig: true },
    { label: "Method B · null − oracle", sub: "Extreme", delta: 46.09, lo: 43.83, hi: 48.39, sig: true },
    { label: "Method B · shuffled − oracle", sub: "Extreme", delta: 47.97, lo: 45.68, hi: 50.34, sig: true },
    { label: "Method B · noisy ASR − oracle", sub: "Extreme", delta: 30.59, lo: 28.64, hi: 32.64, sig: true },
    { label: "Method B · null − oracle", sub: "Medium", delta: 18.47, lo: 16.52, hi: 20.54, sig: true },
  ];

  const CI_CROSS = [
    { label: "A Full vs. Wave-U-Net", sub: "Extreme", delta: 18.56, lo: 16.14, hi: 21.07, sig: true },
    { label: "A Full vs. A Audio-only", sub: "Extreme", delta: 22.20, lo: 19.69, hi: 24.72, sig: true },
    { label: "A Full vs. Wave-U-Net", sub: "Medium", delta: 13.37, lo: 11.49, hi: 15.34, sig: true },
    { label: "A Full vs. A Audio-only", sub: "Medium", delta: 7.69, lo: 6.25, hi: 9.16, sig: true },
    { label: "A Full vs. A Audio-only", sub: "Mild", delta: 0.89, lo: 0.06, hi: 1.78, sig: true },
    { label: "B Hybrid vs. A Full (oracle)", sub: "Mild (floor)", delta: 0.54, lo: -0.26, hi: 1.36, sig: false },
    { label: "B Hybrid vs. A Full (oracle)", sub: "Medium", delta: 5.58, lo: 4.20, hi: 7.07, sig: true },
    { label: "B Hybrid vs. A Full (oracle)", sub: "Extreme", delta: 20.61, lo: 18.60, hi: 22.67, sig: true },
    { label: "B Hybrid vs. Wave-U-Net", sub: "Extreme", delta: 39.17, lo: 37.16, hi: 41.26, sig: true },
  ];

  /* ==========================================================================
     2. Track Catalog & Listening Studio Configuration
     ========================================================================== */
  const TRACK_INFO = {
    "01_clean":                          { label: "Clean Ground Truth",              short: "Clean",          condType: "none" },
    "02_degraded":                       { label: "Degraded Input (Packet Loss)",    short: "Degraded",       condType: "none" },
    "03_wave_unet_null":                 { label: "Wave-U-Net 05b (Baseline)",       short: "Wave-U-Net",     condType: "null" },
    "04_method_a_audio_only":            { label: "Method A · Audio-Only (8.6M)",    short: "A Audio-only",   condType: "null" },
    "05_method_a_text_naive_oracle":     { label: "Method A · Text Naive (Collapse)",short: "A Naive",        condType: "oracle" },
    "06_method_a_full_oracle":           { label: "Method A · Full (Oracle Text)",   short: "A Full · Oracle",condType: "oracle" },
    "07_method_a_full_noisy_asr":        { label: "Method A · Full (Noisy ASR)",     short: "A Full · ASR",   condType: "noisy_asr" },
    "08_method_a_full_null":             { label: "Method A · Full (Null Text)",     short: "A Full · Null",  condType: "null" },
    "09_method_a_full_shuffled":         { label: "Method A · Full (Shuffled Text)", short: "A Full · Shuf",  condType: "shuffled" },
    "10_method_b_f5tts_hybrid_oracle":   { label: "Method B · F5-TTS Hybrid (Oracle)",   short: "B Hyb · Oracle", condType: "oracle" },
    "11_method_b_f5tts_hybrid_noisy_asr":{ label: "Method B · F5-TTS Hybrid (Noisy ASR)",short: "B Hyb · ASR",    condType: "noisy_asr" },
    "12_method_b_f5tts_hybrid_null":     { label: "Method B · F5-TTS Hybrid (Null)",     short: "B Hyb · Null",   condType: "null" },
    "13_method_b_f5tts_hybrid_shuffled": { label: "Method B · F5-TTS Hybrid (Shuffled)", short: "B Hyb · Shuf",   condType: "shuffled" },
  };

  const AB_ORDER = [
    "01_clean",
    "02_degraded",
    "03_wave_unet_null",
    "04_method_a_audio_only",
    "05_method_a_text_naive_oracle",
    "06_method_a_full_oracle",
    "07_method_a_full_noisy_asr",
    "08_method_a_full_null",
    "10_method_b_f5tts_hybrid_oracle",
    "11_method_b_f5tts_hybrid_noisy_asr",
    "12_method_b_f5tts_hybrid_null",
  ];

  const MATRIX_ROWS = [
    {
      title: "Oracle Transcript",
      sub: "Exact ground-truth text",
      cols: [null, null, "05_method_a_text_naive_oracle", "06_method_a_full_oracle", "10_method_b_f5tts_hybrid_oracle"],
    },
    {
      title: "Noisy ASR",
      sub: "Script-free Whisper on damaged input",
      cols: [null, null, null, "07_method_a_full_noisy_asr", "11_method_b_f5tts_hybrid_noisy_asr"],
    },
    {
      title: "Null (No Text)",
      sub: "Empty transcript / audio-only",
      cols: ["03_wave_unet_null", "04_method_a_audio_only", null, "08_method_a_full_null", "12_method_b_f5tts_hybrid_null"],
    },
    {
      title: "Shuffled (Wrong Text)",
      sub: "Causal control from another utterance",
      cols: [null, null, null, "09_method_a_full_shuffled", "13_method_b_f5tts_hybrid_shuffled"],
    },
  ];

  const CLIP_BADGES = {
    0: "Report Fig. 4 · 5 gaps",
    1: "Oz excerpt",
    2: "41.3% overshoot",
    3: "Mr. Popham",
    4: "Collapse vs. 0% WER",
    5: "0% WER Recovery",
    6: 'Null "2" vs "10"',
    7: "Displeasure gap",
    8: "5 erased spans",
    9: "Short question",
  };

  const PRESETS = {
    "perfect-recovery":     { clip: 5, regime: "extreme", track: "06_method_a_full_oracle" },
    "modality-collapse":    { clip: 4, regime: "extreme", track: "05_method_a_text_naive_oracle" },
    "five-gaps":            { clip: 8, regime: "extreme", track: "06_method_a_full_oracle" },
    "hallucination-number": { clip: 6, regime: "extreme", track: "08_method_a_full_null" },
    "report-fig":           { clip: 0, regime: "extreme", track: "06_method_a_full_oracle" },
  };

  /* ==========================================================================
     3. Studio State & Audio/Canvas Buffers
     ========================================================================== */
  const state = {
    meta: null,
    casesByKey: new Map(),
    clipIndex: 5, // Start on Clip 05 ("After a while my men said:") — crystal-clear 0% WER showcase!
    regime: "extreme",
    activeTrack: "06_method_a_full_oracle",
    visMode: "wave", // "wave" | "spec"
    chartView: "curves", // "curves" | "bars"
    tableFilter: "all",
  };

  const audioEl = new Audio();
  audioEl.preload = "auto";
  let audioCtx = null;
  const pcmCache = new Map();       // url -> { samples: Float32Array, sr: number, duration: number }
  const specCache = new Map();      // url -> { cols: number, bins: number, data: Float32Array }
  let rafId = null;
  let loadSeq = 0;

  function getAudioContext() {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (Ctx) audioCtx = new Ctx();
    }
    return audioCtx;
  }

  function currentCase() {
    return state.casesByKey.get(`${state.regime}:${state.clipIndex}`) || null;
  }

  function audioUrlFor(trackObj) {
    return `audio/${trackObj.file}`;
  }

  /* ==========================================================================
     4. Word-Level ASR Diff (Levenshtein Alignment)
     ========================================================================== */
  const NUM_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
  ];
  const NUM_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
  ];

  function intToEnglishWords(n) {
    if (n < 20) return NUM_ONES[n];
    if (n < 100) {
      const t = Math.floor(n / 10);
      const r = n % 10;
      return r === 0 ? NUM_TENS[t] : `${NUM_TENS[t]} ${NUM_ONES[r]}`;
    }
    if (n < 1000) {
      const h = Math.floor(n / 100);
      const r = n % 100;
      return r === 0 ? `${NUM_ONES[h]} hundred` : `${NUM_ONES[h]} hundred ${intToEnglishWords(r)}`;
    }
    if (n < 1000000) {
      const th = Math.floor(n / 1000);
      const r = n % 1000;
      return r === 0
        ? `${intToEnglishWords(th)} thousand`
        : `${intToEnglishWords(th)} thousand ${intToEnglishWords(r)}`;
    }
    return String(n);
  }

  function normalizeWordEntries(text) {
    const cleaned = String(text || "")
      .toLowerCase()
      .replace(/[\u2018\u2019]/g, "'")
      .replace(/(?<=\d),(?=\d)/g, "")
      .replace(/[^a-z0-9'\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (!cleaned) return [];
    const entries = [];
    for (const raw of cleaned.split(" ")) {
      const stripped = raw.replace(/^'+|'+$/g, "");
      if (!stripped) continue;
      if (/^\d+$/.test(stripped)) {
        const num = Number(stripped);
        if (Number.isSafeInteger(num) && num >= 0 && num < 1000000) {
          const words = intToEnglishWords(num).split(" ");
          if (words.length === 1) {
            entries.push({ key: words[0], display: stripped });
          } else {
            for (const w of words) entries.push({ key: w, display: w });
          }
          continue;
        }
      }
      entries.push({ key: stripped, display: stripped });
    }
    return entries;
  }

  function renderWordDiffHtml(reference, hypothesis) {
    const ref = normalizeWordEntries(reference);
    const hyp = normalizeWordEntries(hypothesis);
    if (!hyp.length) {
      return '<span class="diff-err">(empty ASR output)</span>';
    }
    const n = ref.length;
    const m = hyp.length;
    const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
    for (let i = 0; i <= n; i++) dp[i][0] = i;
    for (let j = 0; j <= m; j++) dp[0][j] = j;
    for (let i = 1; i <= n; i++) {
      for (let j = 1; j <= m; j++) {
        const cost = ref[i - 1].key === hyp[j - 1].key ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
      }
    }
    const tokens = [];
    let i = n;
    let j = m;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && ref[i - 1].key === hyp[j - 1].key && dp[i][j] === dp[i - 1][j - 1]) {
        tokens.push({
          kind: "ok",
          text: hyp[j - 1].display,
          equiv: hyp[j - 1].display !== ref[i - 1].display ? ref[i - 1].display : null,
        });
        i--;
        j--;
      } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
        tokens.push({ kind: "sub", text: hyp[j - 1].display, expected: ref[i - 1].display });
        i--;
        j--;
      } else if (j > 0 && dp[i][j] === dp[i][j - 1] + 1) {
        tokens.push({ kind: "ins", text: hyp[j - 1].display });
        j--;
      } else {
        tokens.push({ kind: "del", text: ref[i - 1].display });
        i--;
      }
    }
    tokens.reverse();
    return tokens
      .map((tok) => {
        const safe = escapeHtml(tok.text);
        if (tok.kind === "ok") {
          const tip = tok.equiv ? ` title="Matches '${escapeHtml(tok.equiv)}'"` : "";
          return `<span class="diff-ok"${tip}>${safe}</span>`;
        }
        if (tok.kind === "del") return `<span class="diff-miss" title="Deleted word">${safe}</span>`;
        if (tok.kind === "sub") {
          return `<span class="diff-err" title="Substituted for '${escapeHtml(tok.expected)}'">${safe}</span>`;
        }
        return `<span class="diff-err" title="Inserted word">${safe}</span>`;
      })
      .join(" ");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* ==========================================================================
     5. Client-Side FFT & Magma Spectrogram / Waveform Canvas Renderer
     ========================================================================== */
  const FFT_N = 256;
  const FFT_HOP = 128;
  const HANN = new Float32Array(FFT_N);
  for (let i = 0; i < FFT_N; i++) {
    HANN[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FFT_N - 1)));
  }

  function fftRadix2(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenR = Math.cos(ang);
      const wlenI = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wR = 1;
        let wI = 0;
        const half = len >> 1;
        for (let j = 0; j < half; j++) {
          const uR = re[i + j];
          const uI = im[i + j];
          const vR = re[i + j + half] * wR - im[i + j + half] * wI;
          const vI = re[i + j + half] * wI + im[i + j + half] * wR;
          re[i + j] = uR + vR;
          im[i + j] = uI + vI;
          re[i + j + half] = uR - vR;
          im[i + j + half] = uI - vI;
          const nextR = wR * wlenR - wI * wlenI;
          wI = wR * wlenI + wI * wlenR;
          wR = nextR;
        }
      }
    }
  }

  function computeSpectrogram(url, samples) {
    if (specCache.has(url)) return specCache.get(url);
    const cols = Math.max(1, Math.floor((samples.length - FFT_N) / FFT_HOP) + 1);
    const bins = (FFT_N >> 1) + 1;
    const data = new Float32Array(cols * bins);
    const re = new Float32Array(FFT_N);
    const im = new Float32Array(FFT_N);
    for (let c = 0; c < cols; c++) {
      const offset = c * FFT_HOP;
      for (let k = 0; k < FFT_N; k++) {
        re[k] = (samples[offset + k] || 0) * HANN[k];
        im[k] = 0;
      }
      fftRadix2(re, im);
      const base = c * bins;
      for (let b = 0; b < bins; b++) {
        const mag2 = re[b] * re[b] + im[b] * im[b];
        const db = 10 * Math.log10(mag2 + 1e-9);
        // Normalize [-75 dB, +10 dB] -> [0, 1]
        data[base + b] = Math.max(0, Math.min(1, (db + 75) / 85));
      }
    }
    const spec = { cols, bins, data };
    specCache.set(url, spec);
    return spec;
  }

  // Smooth magma-inspired colormap LUT (256 entries)
  const MAGMA_STOPS = [
    [0.00, 11, 16, 28],
    [0.22, 42, 24, 82],
    [0.45, 116, 36, 112],
    [0.68, 198, 66, 92],
    [0.86, 244, 146, 72],
    [1.00, 253, 242, 182],
  ];
  const MAGMA_LUT = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s = 0;
    while (s < MAGMA_STOPS.length - 2 && t > MAGMA_STOPS[s + 1][0]) s++;
    const [t0, r0, g0, b0] = MAGMA_STOPS[s];
    const [t1, r1, g1, b1] = MAGMA_STOPS[s + 1];
    const f = (t - t0) / Math.max(1e-6, t1 - t0);
    MAGMA_LUT[i * 3]     = Math.round(r0 + (r1 - r0) * f);
    MAGMA_LUT[i * 3 + 1] = Math.round(g0 + (g1 - g0) * f);
    MAGMA_LUT[i * 3 + 2] = Math.round(b0 + (b1 - b0) * f);
  }

  async function ensureDecoded(url) {
    if (pcmCache.has(url)) return pcmCache.get(url);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const arr = await resp.arrayBuffer();
    const ctx = getAudioContext();
    if (!ctx) return null;
    const decoded = await ctx.decodeAudioData(arr);
    const ch = decoded.getChannelData(0);
    const copy = new Float32Array(ch.length);
    copy.set(ch);
    const entry = { samples: copy, sr: decoded.sampleRate, duration: decoded.duration };
    pcmCache.set(url, entry);
    return entry;
  }

  function drawCanvas() {
    const canvas = document.getElementById("audio-canvas");
    const c = currentCase();
    if (!canvas || !c) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 960;
    const cssH = canvas.clientHeight || 176;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    // Clear dark acoustic background
    ctx.fillStyle = "#0e1522";
    ctx.fillRect(0, 0, cssW, cssH);

    const track = c.tracks[state.activeTrack];
    const url = track ? audioUrlFor(track) : null;
    const pcm = url ? pcmCache.get(url) : null;
    const dur = (pcm && pcm.duration) || c.duration_s || 1;
    const playFrac = Math.max(0, Math.min(1, (audioEl.currentTime || 0) / dur));

    if (pcm && state.visMode === "spec") {
      const spec = computeSpectrogram(url, pcm.samples);
      const img = ctx.createImageData(Math.round(cssW), Math.round(cssH));
      const wPx = img.width;
      const hPx = img.height;
      for (let x = 0; x < wPx; x++) {
        const col = Math.min(spec.cols - 1, Math.floor((x / wPx) * spec.cols));
        const base = col * spec.bins;
        for (let y = 0; y < hPx; y++) {
          const bin = Math.min(spec.bins - 1, Math.floor(((hPx - 1 - y) / hPx) * (spec.bins - 1)));
          const v = Math.round(spec.data[base + bin] * 255);
          const idx = (y * wPx + x) * 4;
          img.data[idx]     = MAGMA_LUT[v * 3];
          img.data[idx + 1] = MAGMA_LUT[v * 3 + 1];
          img.data[idx + 2] = MAGMA_LUT[v * 3 + 2];
          img.data[idx + 3] = 255;
        }
      }
      const off = document.createElement("canvas");
      off.width = wPx;
      off.height = hPx;
      off.getContext("2d").putImageData(img, 0, 0);
      ctx.drawImage(off, 0, 0, cssW, cssH);
    }

    // Highlight erased gap spans (amber bands)
    const gaps = c.gap_spans_ms || [];
    gaps.forEach((span, idx) => {
      const x0 = ((span[0] / 1000) / dur) * cssW;
      const x1 = ((span[1] / 1000) / dur) * cssW;
      const w = Math.max(3, x1 - x0);
      ctx.fillStyle = state.visMode === "spec" ? "rgba(245, 178, 56, 0.20)" : "rgba(245, 166, 35, 0.20)";
      ctx.fillRect(x0, 0, w, cssH);
      ctx.strokeStyle = "rgba(250, 194, 86, 0.72)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, cssH);
      ctx.moveTo(x0 + w, 0);
      ctx.lineTo(x0 + w, cssH);
      ctx.stroke();
      ctx.setLineDash([]);
      if (w >= 28) {
        ctx.fillStyle = "rgba(254, 224, 152, 0.92)";
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText(`G${idx + 1}`, x0 + 4, 14);
      }
    });

    if (pcm && state.visMode === "wave") {
      const samples = pcm.samples;
      const midY = cssH / 2;
      const ampScale = cssH * 0.44;
      // Subtle center zero axis
      ctx.strokeStyle = "rgba(203, 219, 238, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(cssW, midY);
      ctx.stroke();

      const step = Math.max(1, Math.floor(samples.length / cssW));
      for (let x = 0; x < cssW; x++) {
        const start = Math.floor((x / cssW) * samples.length);
        let mn = 1;
        let mx = -1;
        for (let k = 0; k < step && start + k < samples.length; k++) {
          const s = samples[start + k];
          if (s < mn) mn = s;
          if (s > mx) mx = s;
        }
        const played = x / cssW <= playFrac;
        ctx.strokeStyle = played ? "#5be9d6" : "rgba(104, 212, 200, 0.56)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, midY - mx * ampScale);
        ctx.lineTo(x + 0.5, midY - mn * ampScale);
        ctx.stroke();
      }
    } else if (!pcm) {
      ctx.fillStyle = "rgba(210, 225, 240, 0.65)";
      ctx.font = '500 13px "Inter", sans-serif';
      ctx.fillText("Decoding 16 kHz waveform…", 20, cssH / 2 + 4);
    }

    // Live playhead
    const px = playFrac * cssW;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.stroke();

    ctx.restore();
  }

  function updateTransportReadout() {
    const c = currentCase();
    const dur = (audioEl.duration && isFinite(audioEl.duration)) ? audioEl.duration : (c ? c.duration_s : 0);
    const cur = audioEl.currentTime || 0;
    const readout = document.getElementById("time-readout");
    if (readout) {
      readout.textContent = `${cur.toFixed(2)}s / ${dur.toFixed(2)}s`;
    }
    const playBtn = document.getElementById("master-play-btn");
    if (playBtn) {
      playBtn.textContent = audioEl.paused ? "▶ Play Active Track" : "❚❚ Pause";
    }
  }

  function startRafLoop() {
    if (rafId) cancelAnimationFrame(rafId);
    const tick = () => {
      drawCanvas();
      updateTransportReadout();
      if (!audioEl.paused) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = null;
      }
    };
    rafId = requestAnimationFrame(tick);
  }

  async function selectTrack(trackKey, { autoplay = false, preserveTime = false } = {}) {
    const c = currentCase();
    if (!c || !c.tracks[trackKey]) return;

    const curDur = (audioEl.duration && isFinite(audioEl.duration)) ? audioEl.duration : (c.duration_s || 0);
    const curTime = audioEl.currentTime || 0;
    const isMidPlayback = !audioEl.paused && !audioEl.ended && curDur > 0 && curTime < curDur - 0.25;
    const prevTime = (preserveTime && isMidPlayback) ? curTime : 0;
    const shouldPlay = autoplay || (preserveTime && isMidPlayback);

    state.activeTrack = trackKey;
    const track = c.tracks[trackKey];
    const url = audioUrlFor(track);
    const seq = ++loadSeq;

    updateInspectorUI();
    updateActiveCellHighlights();

    const sameUrl = audioEl.dataset.currentUrl === url;
    if (!sameUrl) {
      audioEl.pause();
      audioEl.src = url;
      audioEl.dataset.currentUrl = url;
      audioEl.load();
    }

    const applySeek = () => {
      if (seq !== loadSeq) return;
      if (prevTime > 0 && audioEl.duration && isFinite(audioEl.duration)) {
        audioEl.currentTime = Math.min(prevTime, Math.max(0, audioEl.duration - 0.25));
      } else {
        audioEl.currentTime = 0;
      }
      drawCanvas();
      updateTransportReadout();
    };

    if (sameUrl && audioEl.readyState >= 1) {
      applySeek();
    } else {
      // Snap visual playhead immediately while new audio metadata loads
      try { audioEl.currentTime = prevTime; } catch {}
      drawCanvas();
      updateTransportReadout();
      audioEl.addEventListener("loadedmetadata", () => {
        applySeek();
        if (shouldPlay && audioEl.paused) {
          audioEl.play().catch(() => {});
        }
      }, { once: true });
    }

    // Call play() synchronously inside the user click gesture so desktop/Safari autoplay policies never block it
    if (shouldPlay) {
      const playPromise = audioEl.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {});
      }
    }

    try {
      await ensureDecoded(url);
      if (seq === loadSeq) drawCanvas();
    } catch {
      const status = document.getElementById("canvas-status");
      if (status) status.textContent = "Audio ready (waveform decode unavailable in browser)";
    }
  }

  /* ==========================================================================
     6. Listening Studio Rendering
     ========================================================================== */
  function fmtMetric(val, digits = 3) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return Number(val).toFixed(digits);
  }

  function updateInspectorUI() {
    const c = currentCase();
    if (!c) return;
    const track = c.tracks[state.activeTrack];
    const info = TRACK_INFO[state.activeTrack] || { label: state.activeTrack, condType: "none" };

    document.getElementById("active-track-label").textContent = info.label;
    document.getElementById("active-gap-pill").textContent =
      `${c.regime.toUpperCase()} · ${c.realized_missing_pct.toFixed(1)}% missing (${c.num_gaps} gaps)`;
    document.getElementById("active-obs-pill").textContent =
      `obs_max_err = ${track.obs_max_err !== null ? Number(track.obs_max_err).toExponential(0) : "0"}`;

    document.getElementById("meta-speaker-dur").textContent =
      `Speaker ${c.speaker_id} · ${c.duration_s.toFixed(2)}s · ${c.clip_id}`;
    document.getElementById("oracle-text-box").textContent = c.oracle_text;

    const werPct = track.wer !== null ? `${(track.wer * 100).toFixed(1)}% WER` : "";
    document.getElementById("hyp-wer-tag").textContent = werPct;
    document.getElementById("hyp-diff-box").innerHTML = renderWordDiffHtml(c.oracle_text, track.asr_hypothesis);

    const condWrap = document.getElementById("cond-text-wrap");
    const condLabel = document.getElementById("cond-label");
    const condText = document.getElementById("cond-text-box");
    if (info.condType === "oracle") {
      condWrap.style.display = "block";
      condLabel.textContent = "Conditioning Input Passed to Model (Oracle Transcript)";
      condText.textContent = c.oracle_text;
    } else if (info.condType === "noisy_asr") {
      condWrap.style.display = "block";
      condLabel.textContent = "Conditioning Input Passed to Model (Noisy Whisper ASR on Damaged Audio)";
      condText.textContent = c.noisy_asr_text || "(empty ASR)";
    } else if (info.condType === "shuffled") {
      condWrap.style.display = "block";
      condLabel.textContent = "Conditioning Input Passed to Model (Shuffled Transcript — Causal Control)";
      condText.textContent = c.shuffled_text;
    } else if (info.condType === "null") {
      condWrap.style.display = "block";
      condLabel.textContent = "Conditioning Input Passed to Model (Null / Audio-Only)";
      condText.textContent = '"" (empty string — no textual guidance)';
    } else {
      condWrap.style.display = "none";
    }

    // Per-clip 7 metrics grid + obs_max_err
    const werClass = track.wer !== null ? (track.wer <= 0.15 ? "good" : track.wer >= 0.45 ? "bad" : "warn") : "";
    const utmosClass = track.utmos !== null ? (track.utmos >= 3.1 ? "good" : track.utmos < 2.5 ? "bad" : "") : "";
    const tiles = [
      { label: "WER ↓",     val: fmtMetric(track.wer, 3), cls: werClass },
      { label: "CER ↓",     val: fmtMetric(track.cer, 3), cls: "" },
      { label: "UTMOS ↑",   val: fmtMetric(track.utmos, 2), cls: utmosClass },
      { label: "PESQ ↑",    val: fmtMetric(track.pesq, 2), cls: "" },
      { label: "STOI ↑",    val: fmtMetric(track.stoi, 3), cls: "" },
      { label: "LSD dB ↓",  val: fmtMetric(track.lsd_db, 2), cls: "" },
      { label: "SI-SDR ↑",  val: fmtMetric(track.si_sdr_db, 1), cls: "" },
      { label: "OBS ERR",   val: track.obs_max_err === 0 ? "0.00" : fmtMetric(track.obs_max_err, 4), cls: "good" },
    ];
    document.getElementById("clip-metrics-grid").innerHTML = tiles
      .map(
        (t) => `<div class="m-tile ${t.cls}"><span class="m-tile-label">${t.label}</span><span class="m-tile-val">${t.val}</span></div>`
      )
      .join("");

    const dl = document.getElementById("download-wav-link");
    if (dl) {
      dl.href = audioUrlFor(track);
      dl.download = `${c.regime}_${c.folder_name}_${state.activeTrack}.wav`;
    }

    // Gap jump chips
    const gapChips = document.getElementById("gap-chips");
    gapChips.innerHTML = (c.gap_spans_ms || [])
      .map(
        (span, idx) =>
          `<button type="button" class="gap-chip" data-gap-start="${span[0]}">Jump Gap ${idx + 1} (${Math.round(span[0])}–${Math.round(span[1])} ms)</button>`
      )
      .join("");
    gapChips.querySelectorAll(".gap-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const startSec = Math.max(0, Number(btn.dataset.gapStart) / 1000 - 0.15);
        if (audioEl.duration && isFinite(audioEl.duration)) {
          audioEl.currentTime = Math.min(startSec, Math.max(0, audioEl.duration - 0.1));
        }
        audioEl.play().catch(() => {});
        startRafLoop();
      });
    });

    // Update regime percentages on segmented switcher for this clip
    ["mild", "medium", "extreme"].forEach((r) => {
      const rc = state.casesByKey.get(`${r}:${state.clipIndex}`);
      const el = document.getElementById(`regime-pct-${r}`);
      if (rc && el) el.textContent = `${rc.realized_missing_pct.toFixed(1)}%`;
    });
  }

  function renderStudioMatrix() {
    const c = currentCase();
    if (!c) return;

    // 1. Instant A/B strip
    const abStrip = document.getElementById("ab-strip");
    abStrip.innerHTML = '<span class="ab-label">Instant A/B:</span>';
    AB_ORDER.forEach((key) => {
      if (!c.tracks[key]) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ab-btn" + (state.activeTrack === key ? " active" : "");
      btn.dataset.track = key;
      btn.textContent = TRACK_INFO[key].short;
      btn.addEventListener("click", () => selectTrack(key, { preserveTime: true, autoplay: true }));
      abStrip.appendChild(btn);
    });

    // 2. Clean & Degraded Reference Cards
    const refPair = document.getElementById("ref-pair");
    refPair.innerHTML = "";
    ["01_clean", "02_degraded"].forEach((key) => {
      const tr = c.tracks[key];
      if (!tr) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ref-card" + (state.activeTrack === key ? " active" : "");
      btn.dataset.track = key;
      const werStr = tr.wer !== null ? `WER ${(tr.wer * 100).toFixed(0)}%` : "";
      const utmosStr = tr.utmos !== null ? `UTMOS ${tr.utmos.toFixed(2)}` : "";
      btn.innerHTML = `
        <div class="ref-card-meta">
          <div class="ref-card-title">
            <span>▶ ${TRACK_INFO[key].label}</span>
            <span class="wer-badge ${key === "01_clean" ? "best" : "high"}">${werStr}</span>
            <span class="wer-badge">${utmosStr}</span>
          </div>
          <div class="ref-card-hyp">Whisper ASR: “${escapeHtml(tr.asr_hypothesis || "—")}”</div>
        </div>
      `;
      btn.addEventListener("click", () => selectTrack(key, { autoplay: true }));
      refPair.appendChild(btn);
    });

    // 3. Paired 4x5 Conditioning Matrix
    const tbody = document.getElementById("matrix-tbody");
    tbody.innerHTML = "";

    // Find best restored WER for this case to highlight
    const restoredKeys = Object.keys(c.tracks).filter((k) => k !== "01_clean" && k !== "02_degraded");
    const bestWer = Math.min(...restoredKeys.map((k) => c.tracks[k].wer ?? 99));

    const MATRIX_COL_LABELS = [
      "Wave-U-Net 05b · Baseline",
      "Method A · Audio-Only (8.6M)",
      "Method A · Text Naive (Collapse)",
      "Method A · Full (14.0M · CTC+CFG)",
      "Method B · F5-TTS Hybrid (337M)",
    ];

    MATRIX_ROWS.forEach((row) => {
      const trEl = document.createElement("tr");
      const th = document.createElement("th");
      th.className = "matrix-row-head";
      th.scope = "row";
      th.innerHTML = `<strong>${row.title}</strong><small>${row.sub}</small>`;
      trEl.appendChild(th);

      row.cols.forEach((trackKey, colIdx) => {
        const td = document.createElement("td");
        td.dataset.model = MATRIX_COL_LABELS[colIdx] || "";
        if (!trackKey || !c.tracks[trackKey]) {
          td.className = "cell-empty";
          td.textContent = "—";
          trEl.appendChild(td);
          return;
        }
        const t = c.tracks[trackKey];
        const isBest = t.wer !== null && t.wer <= bestWer + 1e-6;
        const isHigh = t.wer !== null && t.wer >= 0.45;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "track-cell-btn" + (state.activeTrack === trackKey ? " active" : "");
        btn.dataset.track = trackKey;
        btn.innerHTML = `
          <div class="track-cell-top">
            <span class="play-badge">${state.activeTrack === trackKey ? "● Active" : "▶ Play"}</span>
            <span class="wer-badge ${isBest ? "best" : isHigh ? "high" : ""}">WER ${t.wer !== null ? (t.wer * 100).toFixed(0) + "%" : "—"}</span>
          </div>
          <div class="track-cell-hyp">“${escapeHtml(t.asr_hypothesis || "—")}”</div>
          <div class="track-cell-sub">UTMOS ${fmtMetric(t.utmos, 2)} · STOI ${fmtMetric(t.stoi, 2)}</div>
        `;
        btn.addEventListener("click", () => {
          const sameTrack = state.activeTrack === trackKey;
          if (sameTrack && !audioEl.paused) {
            audioEl.pause();
            updateTransportReadout();
          } else {
            selectTrack(trackKey, { autoplay: true, preserveTime: !audioEl.paused });
          }
        });
        td.appendChild(btn);
        trEl.appendChild(td);
      });

      tbody.appendChild(trEl);
    });
  }

  function updateActiveCellHighlights() {
    document.querySelectorAll("[data-track]").forEach((el) => {
      const isAct = el.dataset.track === state.activeTrack;
      el.classList.toggle("active", isAct);
      const badge = el.querySelector(".play-badge");
      if (badge) {
        badge.textContent = isAct ? (audioEl.paused ? "● Active" : "❚❚ Playing") : "▶ Play";
      }
    });
  }

  function refreshStudioCase({ autoplay = false } = {}) {
    renderStudioMatrix();
    const c = currentCase();
    if (c && !c.tracks[state.activeTrack]) {
      state.activeTrack = "06_method_a_full_oracle";
    }
    selectTrack(state.activeTrack, { autoplay, preserveTime: false });
  }

  /* ==========================================================================
     7. Section 3 Quantitative Charts, Bootstrap Forest Plots & Master Table
     ========================================================================== */
  function renderResultsChart() {
    const regime = document.getElementById("results-regime-select").value;
    const metricKey = document.getElementById("results-metric-select").value;
    const mInfo = METRIC_META[metricKey];
    const body = document.getElementById("results-chart-body");
    const regimeWrap = document.getElementById("regime-select-wrap");
    const barLegend = document.getElementById("results-bar-legend");

    if (state.chartView === "bars") {
      regimeWrap.style.display = "flex";
      if (barLegend) barLegend.style.display = "flex";
      document.getElementById("results-chart-title").textContent =
        `${mInfo.label} · ${regime.charAt(0).toUpperCase() + regime.slice(1)} Regime`;
      document.getElementById("results-chart-caption").textContent = mInfo.caption;

      const vals = TEST_MASTER.map((r) => r[regime][metricKey]);
      const minVal = Math.min(0, ...vals);
      const maxVal = Math.max(...vals);
      const span = Math.max(maxVal - minVal, 1e-4);

      const bestVal = mInfo.lowerBetter ? Math.min(...vals) : Math.max(...vals);

      body.innerHTML = `<div class="bars-list">${TEST_MASTER.map((row) => {
        const v = row[regime][metricKey];
        const pct = Math.max(2, ((v - minVal) / span) * 100);
        const isBest = Math.abs(v - bestVal) < 1e-6;
        return `
          <div class="bar-row">
            <span class="bar-name" title="${escapeHtml(row.short)}">${escapeHtml(row.short)}</span>
            <div class="bar-track">
              <div class="bar-fill ${row.kind}" style="width:${pct.toFixed(1)}%"></div>
            </div>
            <span class="bar-val ${isBest ? "cell-best" : ""}">${v.toFixed(mInfo.digits)}</span>
          </div>
        `;
      }).join("")}</div>`;
      return;
    }

    // Cross-Regime Degradation Curve SVG with interactive color-matched hover/tap tooltips
    regimeWrap.style.display = "none";
    if (barLegend) barLegend.style.display = "none";
    document.getElementById("results-chart-title").textContent =
      `Cross-Regime Trajectory: ${mInfo.label}`;
    document.getElementById("results-chart-caption").textContent =
      `${mInfo.caption} Hover (or tap) any curve or legend entry to inspect its full metrics.`;

    const CURVE_SERIES = [
      { id: "wave_unet_null",  label: "Wave-U-Net (null)",      color: "#64748b", dash: "6,4" },
      { id: "a_audio_null",    label: "Method A Audio-only",    color: "#2563eb", dash: "5,4" },
      { id: "a_full_null",     label: "Method A Full (null)",   color: "#0284c7", dash: "3,3" },
      { id: "a_full_noisy",    label: "Method A Full (noisy)",  color: "#d97706", dash: "" },
      { id: "a_full_oracle",   label: "Method A Full (oracle)", color: "#0d9488", dash: "" },
      { id: "b_hybrid_null",   label: "Method B (null)",        color: "#dc2626", dash: "4,4" },
      { id: "b_hybrid_oracle", label: "Method B (oracle)",      color: "#047857", dash: "" },
    ];

    const byId = new Map(TEST_MASTER.map((r) => [r.id, r]));
    const seriesById = new Map(CURVE_SERIES.map((s) => [s.id, s]));
    const allPts = [];
    CURVE_SERIES.forEach((s) => {
      const row = byId.get(s.id);
      ["mild", "medium", "extreme"].forEach((rg) => allPts.push(row[rg][metricKey]));
    });
    const yMinRaw = Math.min(...allPts);
    const yMaxRaw = Math.max(...allPts);
    const yPad = (yMaxRaw - yMinRaw) * 0.14 || 0.05;
    const yMin = yMinRaw - yPad;
    const yMax = yMaxRaw + yPad;

    const isCompact = window.innerWidth <= 680;
    const W = isCompact ? 380 : 820;
    const padL = isCompact ? 44 : 62;
    const padR = isCompact ? 28 : 206;
    const padT = 18;
    const plotH = isCompact ? 210 : 246;
    const H = isCompact ? padT + plotH + 40 + 96 : padT + plotH + 42;
    const plotW = W - padL - padR;
    const xs = [padL, padL + plotW / 2, padL + plotW];
    const yPos = (v) => padT + plotH * (1 - (v - yMin) / Math.max(1e-6, yMax - yMin));

    let gridSvg = "";
    for (let k = 0; k <= 4; k++) {
      const val = yMin + (k / 4) * (yMax - yMin);
      const y = yPos(val);
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${padL + plotW}" y2="${y.toFixed(1)}" stroke="#dce4ef" stroke-width="1"/>`;
      gridSvg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#5b6e84" font-size="${isCompact ? 10 : 11}" font-family="JetBrains Mono, monospace">${val.toFixed(2)}</text>`;
    }

    const xLabels = isCompact ? ["Mild", "Medium", "Extreme"] : ["Mild (5–8%)", "Medium (12–16%)", "Extreme (22–32%+)"];
    xLabels.forEach((lbl, idx) => {
      gridSvg += `<line x1="${xs[idx].toFixed(1)}" y1="${padT}" x2="${xs[idx].toFixed(1)}" y2="${(padT + plotH).toFixed(1)}" stroke="#edf2f7" stroke-width="1" stroke-dasharray="3,3"/>`;
      gridSvg += `<text x="${xs[idx]}" y="${padT + plotH + 24}" text-anchor="middle" fill="#35465c" font-size="${isCompact ? 11 : 12}" font-weight="600" font-family="Inter, sans-serif">${lbl}</text>`;
    });

    let pathsSvg = "";
    let legendSvg = "";
    CURVE_SERIES.forEach((s, idx) => {
      const row = byId.get(s.id);
      const vals = ["mild", "medium", "extreme"].map((rg) => row[rg][metricKey]);
      const d = vals.map((v, i) => `${i === 0 ? "M" : "L"} ${xs[i].toFixed(1)} ${yPos(v).toFixed(1)}`).join(" ");
      const strokeW = s.id.includes("oracle") ? 3 : 2.2;
      const dotR = s.id.includes("oracle") ? 4.8 : 3.8;
      const dotsSvg = vals
        .map((v, i) => `
          <circle class="curve-dot" cx="${xs[i].toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="${dotR}" fill="${s.color}" stroke="#fff" stroke-width="1.6"/>
          <circle cx="${xs[i].toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="12" fill="transparent" data-regime-idx="${i}"/>
        `)
        .join("");

      pathsSvg += `
        <g class="curve-series" data-series-id="${s.id}">
          <path class="curve-line" d="${d}" fill="none" stroke="${s.color}" stroke-width="${strokeW}" stroke-linecap="round" stroke-linejoin="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>
          <path d="${d}" fill="none" stroke="transparent" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
          ${dotsSvg}
        </g>
      `;

      if (isCompact) {
        const col = idx % 2;
        const rIdx = Math.floor(idx / 2);
        const lx = 10 + col * 188;
        const ly = padT + plotH + 48 + rIdx * 22;
        legendSvg += `
          <g class="curve-legend-item" data-series-id="${s.id}">
            <rect x="${lx - 4}" y="${ly - 10}" width="182" height="20" fill="transparent"/>
            <line x1="${lx}" y1="${ly}" x2="${lx + 16}" y2="${ly}" stroke="${s.color}" stroke-width="${strokeW}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>
            <text x="${lx + 21}" y="${ly + 3.5}" fill="#1d2d44" font-size="10.5" font-weight="600" font-family="Inter, sans-serif">${s.label}</text>
          </g>
        `;
      } else {
        const ly = padT + 14 + idx * 28;
        const lx = padL + plotW + 18;
        legendSvg += `
          <g class="curve-legend-item" data-series-id="${s.id}">
            <rect x="${lx - 6}" y="${ly - 12}" width="188" height="24" rx="4" fill="transparent"/>
            <line x1="${lx}" y1="${ly}" x2="${lx + 20}" y2="${ly}" stroke="${s.color}" stroke-width="${strokeW}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>
            <text x="${lx + 27}" y="${ly + 4}" fill="#1d2d44" font-size="11.5" font-weight="600" font-family="Inter, sans-serif">${s.label}</text>
          </g>
        `;
      }
    });

    body.innerHTML = `
      <div class="svg-chart-stage" id="svg-chart-stage">
        <div class="svg-chart-wrap">
          <svg id="cross-regime-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Cross-regime metric comparison chart">
            ${gridSvg}
            <g id="curve-series-layer">${pathsSvg}</g>
            ${legendSvg}
          </svg>
        </div>
        <div class="curve-tooltip" id="curve-tooltip" role="status" aria-live="polite"></div>
      </div>
    `;

    const stage = document.getElementById("svg-chart-stage");
    const svgEl = document.getElementById("cross-regime-svg");
    const seriesLayer = document.getElementById("curve-series-layer");
    const tooltip = document.getElementById("curve-tooltip");
    const REGIME_KEYS = ["mild", "medium", "extreme"];
    const REGIME_TITLES = { mild: "Mild", medium: "Medium", extreme: "Extreme" };

    function nearestRegimeFromEvent(ev) {
      const targetRegIdx = ev.target && ev.target.dataset && ev.target.dataset.regimeIdx;
      if (targetRegIdx !== undefined) return REGIME_KEYS[Number(targetRegIdx)] || "extreme";
      const rect = svgEl.getBoundingClientRect();
      if (!rect.width) return "extreme";
      const svgX = ((ev.clientX - rect.left) / rect.width) * W;
      let bestIdx = 2;
      let bestDist = Infinity;
      xs.forEach((cx, i) => {
        const dist = Math.abs(svgX - cx);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      });
      return REGIME_KEYS[bestIdx];
    }

    function showSeriesTooltip(seriesId, focusRegime, ev) {
      const s = seriesById.get(seriesId);
      const row = byId.get(seriesId);
      if (!s || !row) return;

      stage.classList.add("has-hover");
      stage.querySelectorAll(".curve-series, .curve-legend-item").forEach((el) => {
        el.classList.toggle("is-active", el.dataset.seriesId === seriesId);
      });
      // Bring active curve to front once so it renders cleanly above crossing lines without jitter
      const activeGroup = seriesLayer.querySelector(`.curve-series[data-series-id="${seriesId}"]`);
      if (activeGroup && activeGroup !== seriesLayer.lastElementChild) {
        seriesLayer.appendChild(activeGroup);
      }

      const dMildExt = row.extreme[metricKey] - row.mild[metricKey];
      const deltaSign = dMildExt > 0 ? "+" : "";
      const snap = row[focusRegime];

      tooltip.style.setProperty("--tt-color", s.color);
      tooltip.innerHTML = `
        <div class="curve-tt-head">
          <span class="curve-tt-title">${escapeHtml(row.system)}</span>
          <span class="curve-tt-mode">${escapeHtml(row.mode)}</span>
        </div>
        <div class="curve-tt-body">
          <div class="curve-tt-regimes">
            ${REGIME_KEYS.map((rg) => `
              <div class="curve-tt-reg ${rg === focusRegime ? "is-focus" : ""}">
                <span>${REGIME_TITLES[rg]}</span>
                <strong>${row[rg][metricKey].toFixed(mInfo.digits)}</strong>
              </div>
            `).join("")}
          </div>
          <div class="curve-tt-delta">
            <span>Shift Mild → Extreme (${metricKey.toUpperCase()})</span>
            <strong>${deltaSign}${dMildExt.toFixed(mInfo.digits)}</strong>
          </div>
          <div class="curve-tt-grid">
            <div class="curve-tt-kv"><span>${REGIME_TITLES[focusRegime]} WER</span><strong>${snap.wer.toFixed(4)}</strong></div>
            <div class="curve-tt-kv"><span>CER</span><strong>${snap.cer.toFixed(4)}</strong></div>
            <div class="curve-tt-kv"><span>UTMOS</span><strong>${snap.utmos.toFixed(3)}</strong></div>
            <div class="curve-tt-kv"><span>PESQ</span><strong>${snap.pesq.toFixed(3)}</strong></div>
            <div class="curve-tt-kv"><span>STOI</span><strong>${snap.stoi.toFixed(3)}</strong></div>
            <div class="curve-tt-kv"><span>LSD / SDR</span><strong>${snap.lsd.toFixed(2)} / ${snap.sisdr.toFixed(1)}</strong></div>
          </div>
        </div>
      `;
      tooltip.classList.add("visible");

      // Smart clamped positioning inside stage
      const stageRect = stage.getBoundingClientRect();
      const ttW = tooltip.offsetWidth || 278;
      const ttH = tooltip.offsetHeight || 190;
      let left = 12;
      let top = 10;
      if (ev && typeof ev.clientX === "number") {
        const relX = ev.clientX - stageRect.left;
        const relY = ev.clientY - stageRect.top;
        left = relX + 16;
        if (left + ttW > stageRect.width - 8) {
          left = relX - ttW - 16;
        }
        left = Math.max(8, Math.min(left, stageRect.width - ttW - 8));
        top = relY - ttH * 0.45;
        top = Math.max(6, Math.min(top, Math.max(6, stageRect.height - ttH - 6)));
      }
      tooltip.style.left = `${Math.round(left)}px`;
      tooltip.style.top = `${Math.round(top)}px`;
    }

    function hideSeriesTooltip() {
      stage.classList.remove("has-hover");
      stage.querySelectorAll(".is-active").forEach((el) => el.classList.remove("is-active"));
      tooltip.classList.remove("visible");
    }

    stage.querySelectorAll(".curve-series, .curve-legend-item").forEach((el) => {
      const sid = el.dataset.seriesId;
      const isLegend = el.classList.contains("curve-legend-item");
      el.addEventListener("pointerenter", (ev) => {
        showSeriesTooltip(sid, isLegend ? "extreme" : nearestRegimeFromEvent(ev), ev);
      });
      el.addEventListener("pointermove", (ev) => {
        if (ev.pointerType === "mouse") {
          showSeriesTooltip(sid, isLegend ? "extreme" : nearestRegimeFromEvent(ev), ev);
        }
      });
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        showSeriesTooltip(sid, isLegend ? "extreme" : nearestRegimeFromEvent(ev), ev);
      });
      el.addEventListener("pointerleave", (ev) => {
        if (ev.pointerType === "mouse") hideSeriesTooltip();
      });
    });

    svgEl.addEventListener("click", hideSeriesTooltip);
  }

  function renderBootstrapForest(containerId, items, minScale, maxScale) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const span = maxScale - minScale;
    const toPct = (v) => Math.max(0, Math.min(100, ((v - minScale) / span) * 100));
    const zeroPct = toPct(0);

    el.innerHTML = items
      .map((item) => {
        const loPct = toPct(item.lo);
        const hiPct = toPct(item.hi);
        const ptPct = toPct(item.delta);
        const cls = item.sig ? "" : "ns";
        return `
          <div class="ci-row">
            <div class="ci-label">${escapeHtml(item.label)}<small>${escapeHtml(item.sub)}</small></div>
            <div class="ci-track" title="ΔWER ${item.delta.toFixed(2)} pp · 95% CI [${item.lo.toFixed(2)}, ${item.hi.toFixed(2)}]">
              <div class="ci-zero" style="left:${zeroPct.toFixed(1)}%"></div>
              <div class="ci-whisker ${cls}" style="left:${loPct.toFixed(1)}%;width:${Math.max(1.5, hiPct - loPct).toFixed(1)}%"></div>
              <div class="ci-dot ${cls}" style="left:${ptPct.toFixed(1)}%"></div>
            </div>
            <div class="ci-num"><strong>+${item.delta.toFixed(2)}</strong> [${item.lo.toFixed(1)}, ${item.hi.toFixed(1)}]</div>
          </div>
        `;
      })
      .join("");
  }

  function renderMasterTable() {
    const tbody = document.getElementById("master-table-body");
    const rows = TEST_MASTER.filter((r) => {
      if (state.tableFilter === "all") return true;
      if (state.tableFilter === "core") return r.group === "core";
      return r.family === state.tableFilter;
    });

    const best = {
      mildWer: Math.min(...rows.map((r) => r.mild.wer)),
      medWer:  Math.min(...rows.map((r) => r.medium.wer)),
      extWer:  Math.min(...rows.map((r) => r.extreme.wer)),
      extCer:  Math.min(...rows.map((r) => r.extreme.cer)),
      extUtm:  Math.max(...rows.map((r) => r.extreme.utmos)),
      extLsd:  Math.min(...rows.map((r) => r.extreme.lsd)),
      extPesq: Math.max(...rows.map((r) => r.extreme.pesq)),
      extStoi: Math.max(...rows.map((r) => r.extreme.stoi)),
      extSdr:  Math.max(...rows.map((r) => r.extreme.sisdr)),
    };

    const cls = (val, target) => (Math.abs(val - target) < 1e-6 ? ' class="cell-best"' : "");

    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr>
          <th scope="row">${escapeHtml(r.system)}</th>
          <td><span class="mode-chip ${r.mode}">${r.mode}</span></td>
          <td${cls(r.mild.wer, best.mildWer)}>${r.mild.wer.toFixed(4)}</td>
          <td${cls(r.medium.wer, best.medWer)}>${r.medium.wer.toFixed(4)}</td>
          <td${cls(r.extreme.wer, best.extWer)}>${r.extreme.wer.toFixed(4)}</td>
          <td${cls(r.extreme.cer, best.extCer)}>${r.extreme.cer.toFixed(4)}</td>
          <td${cls(r.extreme.utmos, best.extUtm)}>${r.extreme.utmos.toFixed(3)}</td>
          <td${cls(r.extreme.lsd, best.extLsd)}>${r.extreme.lsd.toFixed(3)}</td>
          <td${cls(r.extreme.pesq, best.extPesq)}>${r.extreme.pesq.toFixed(3)}</td>
          <td${cls(r.extreme.stoi, best.extStoi)}>${r.extreme.stoi.toFixed(3)}</td>
          <td${cls(r.extreme.sisdr, best.extSdr)}>${r.extreme.sisdr.toFixed(2)}</td>
        </tr>
      `
      )
      .join("");
  }

  /* ==========================================================================
     8. Event Wiring & Initialization
     ========================================================================== */
  function wireControls() {
    // Audio playback lifecycle
    audioEl.addEventListener("play", () => {
      updateTransportReadout();
      updateActiveCellHighlights();
      startRafLoop();
    });
    audioEl.addEventListener("pause", () => {
      updateTransportReadout();
      updateActiveCellHighlights();
      drawCanvas();
    });
    audioEl.addEventListener("ended", () => {
      updateTransportReadout();
      updateActiveCellHighlights();
      drawCanvas();
    });

    document.getElementById("master-play-btn").addEventListener("click", () => {
      if (audioEl.paused) {
        if (audioEl.ended || (audioEl.duration && isFinite(audioEl.duration) && audioEl.currentTime >= audioEl.duration - 0.05)) {
          audioEl.currentTime = 0;
        }
        audioEl.play().catch(() => {});
      } else {
        audioEl.pause();
      }
    });

    document.getElementById("master-restart-btn").addEventListener("click", () => {
      audioEl.currentTime = 0;
      audioEl.play().catch(() => {});
    });

    // Click waveform to seek
    document.getElementById("canvas-frame").addEventListener("click", (ev) => {
      const rect = ev.currentTarget.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      const c = currentCase();
      const dur = (audioEl.duration && isFinite(audioEl.duration)) ? audioEl.duration : (c ? c.duration_s : 0);
      if (dur > 0) {
        audioEl.currentTime = frac * dur;
        drawCanvas();
        updateTransportReadout();
      }
    });

    // Visualizer Waveform vs Spectrogram switch
    const btnWave = document.getElementById("vis-mode-wave");
    const btnSpec = document.getElementById("vis-mode-spec");
    btnWave.addEventListener("click", () => {
      state.visMode = "wave";
      btnWave.classList.add("active");
      btnSpec.classList.remove("active");
      drawCanvas();
    });
    btnSpec.addEventListener("click", () => {
      state.visMode = "spec";
      btnSpec.classList.add("active");
      btnWave.classList.remove("active");
      drawCanvas();
    });

    // Utterance select & Prev/Next
    const clipSelect = document.getElementById("clip-select");
    clipSelect.addEventListener("change", () => {
      state.clipIndex = Number(clipSelect.value);
      clearPresetHighlights();
      refreshStudioCase({ autoplay: false });
    });

    document.getElementById("clip-prev").addEventListener("click", () => {
      state.clipIndex = (state.clipIndex + 9) % 10;
      clipSelect.value = String(state.clipIndex);
      clearPresetHighlights();
      refreshStudioCase({ autoplay: false });
    });

    document.getElementById("clip-next").addEventListener("click", () => {
      state.clipIndex = (state.clipIndex + 1) % 10;
      clipSelect.value = String(state.clipIndex);
      clearPresetHighlights();
      refreshStudioCase({ autoplay: false });
    });

    // Studio regime switch
    document.querySelectorAll("#studio-regime-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setStudioRegime(btn.dataset.regime);
        clearPresetHighlights();
        refreshStudioCase({ autoplay: false });
      });
    });

    // Curated showcase presets
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = PRESETS[btn.dataset.preset];
        if (!preset) return;
        document.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b === btn));
        state.clipIndex = preset.clip;
        clipSelect.value = String(preset.clip);
        setStudioRegime(preset.regime);
        state.activeTrack = preset.track;
        refreshStudioCase({ autoplay: true });
      });
    });

    // Optional Diagnostics "Hear Collapse" jump button
    const jumpCollapseBtn = document.getElementById("jump-collapse-demo");
    if (jumpCollapseBtn) {
      jumpCollapseBtn.addEventListener("click", () => {
        const preset = PRESETS["modality-collapse"];
        state.clipIndex = preset.clip;
        clipSelect.value = String(preset.clip);
        setStudioRegime(preset.regime);
        state.activeTrack = preset.track;
        refreshStudioCase({ autoplay: true });
        document.getElementById("studio").scrollIntoView({ behavior: "smooth" });
      });
    }

    // Section 3 Chart controls
    document.querySelectorAll("#chart-view-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chartView = btn.dataset.view;
        document.querySelectorAll("#chart-view-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderResultsChart();
      });
    });
    document.getElementById("results-regime-select").addEventListener("change", renderResultsChart);
    document.getElementById("results-metric-select").addEventListener("change", renderResultsChart);

    // Master Table filter
    document.querySelectorAll("#table-filter-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tableFilter = btn.dataset.filter;
        document.querySelectorAll("#table-filter-switch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMasterTable();
      });
    });

    // Responsive redraw
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      drawCanvas();
      if (state.chartView === "curves") {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(renderResultsChart, 120);
      }
    });
  }

  function setStudioRegime(regime) {
    state.regime = regime;
    document.querySelectorAll("#studio-regime-switch .seg-btn").forEach((b) => {
      const active = b.dataset.regime === regime;
      b.classList.toggle("active", active);
      b.setAttribute("aria-checked", active ? "true" : "false");
    });
  }

  function clearPresetHighlights() {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  }

  async function init() {
    wireControls();
    renderResultsChart();
    renderBootstrapForest("ci-within-list", CI_WITHIN, -2, 52);
    renderBootstrapForest("ci-cross-list", CI_CROSS, -3, 44);
    renderMasterTable();

    try {
      const resp = await fetch("demo_metadata.json", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const meta = await resp.json();
      state.meta = meta;
      meta.cases.forEach((c) => {
        state.casesByKey.set(`${c.regime}:${c.clip_index}`, c);
      });

      const clipSelect = document.getElementById("clip-select");
      clipSelect.innerHTML = "";
      for (let i = 0; i < meta.num_clips_per_regime; i++) {
        const ext = state.casesByKey.get(`extreme:${i}`);
        if (!ext) continue;
        const opt = document.createElement("option");
        opt.value = String(i);
        const badge = CLIP_BADGES[i] ? ` · ${CLIP_BADGES[i]}` : "";
        opt.textContent = `Clip ${String(i).padStart(2, "0")} · Spk ${ext.speaker_id} (${ext.duration_s.toFixed(1)}s)${badge}`;
        clipSelect.appendChild(opt);
      }
      clipSelect.value = String(state.clipIndex);

      // Highlight initial default preset
      const initPresetBtn = document.querySelector('.preset-btn[data-preset="perfect-recovery"]');
      if (initPresetBtn) initPresetBtn.classList.add("active");

      refreshStudioCase({ autoplay: false });
    } catch (err) {
      document.getElementById("active-track-label").textContent =
        "Could not load demo_metadata.json — serve docs/ over HTTP or GitHub Pages.";
      console.error(err);
    }
  }

  init();
})();
