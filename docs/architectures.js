/* Interactive Computation Graph & Mechanism Lab Studio
 * Source-verified against src/speech_restore/models/{waveform_restoration,mini_flowse,pretrained_restoration}.py
 * Zero dependencies · Cohesive light-editorial SVG + live mathematical simulators.
 */
(() => {
  "use strict";

  const REPO_ROOT = "https://github.com/giuxeppe/text-guided-speech-restoration/blob/main/";
  const SRC = {
    wave: "src/speech_restore/models/waveform_restoration.py",
    wloss: "src/speech_restore/losses/waveform_restoration.py",
    flow: "src/speech_restore/models/mini_flowse.py",
    f5: "src/speech_restore/models/pretrained_restoration.py",
    f5run: "notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb",
    flowcfg: "configs/inpainting/ablation_3_flowse16k_text_ctc_cfg.json",
    wavecfg: "configs/inpainting/ablation_0_wave_unet.json",
    pipeline: "RESEARCH_PIPELINE.md",
  };

  const STATUS_META = {
    trainable: { label: "Trainable", cls: "status-trainable" },
    frozen:    { label: "Frozen",    cls: "status-frozen" },
    trainonly: { label: "Train-Only", cls: "status-trainonly" },
    ops:       { label: "Deterministic Op", cls: "status-ops" },
  };

  const KIND_LABELS = {
    audio: "Acoustic Stream",
    frozen: "Frozen Pretrained",
    text: "Phonetic Stream",
    model: "Core Network",
    control: "Mask / ODE Control",
    output: "Restored Output",
    target: "Target (No Inference)",
    loss: "Training Objective",
  };

  /* ==========================================================================
     1. Six Source-Verified Computation Graphs (Explicit Zero-Overlap Routing)
     ========================================================================== */
  const DIAGRAMS = {
    "flow-train": {
      viewBox: "0 0 920 770",
      defaultNode: "dit",
      context: "<strong>Method A Full (ablation_3) — Training:</strong> x₁-residual OT-CFM in native 16 kHz log-Mel space (14.01M trainable params). Frozen WavLM supplies contextual SSL features; phonemes enter strictly via Cross-Attention (never concatenated into the 289 acoustic channels).",
      note: "<strong>Anti-collapse &amp; anti-leakage contract:</strong> Clean target <code>y</code> and the Auxiliary CTC Head (<code>λ = 0.25</code>, loss <code>2.381 → 0.062</code>) exist <em>only</em> during training. Extra contiguous time masks (<code>p = 0.70</code>, <code>100–250 ms</code>) zero the conditioning waveform before feature extraction, while missing frames receive <code>4×</code> loss weight.",
      zones: [
        { x: 16,  y: 14,  w: 272, h: 332, label: "Training-Only Supervision", cls: "zone-train" },
        { x: 306, y: 14,  w: 292, h: 332, label: "Acoustic Context (16 kHz)", cls: "" },
        { x: 616, y: 14,  w: 282, h: 220, label: "Phonetic Stream (20% Drop)", cls: "" },
        { x: 658, y: 386, w: 240, h: 140, label: "Training-Only Alignment", cls: "zone-train" },
      ],
      nodes: [
        {
          id: "clean", stage: "1 · Inputs & Targets", x: 28, y: 42, w: 248, h: 68, kind: "target", status: "trainonly",
          title: "Clean Target y", sub: "16 kHz reference waveform", shape: "[B, S] · 16 kHz",
          formula: "Training supervision only — never passed at inference",
          desc: "Ground-truth clean waveform used exclusively to extract the normalized target Log-Mel x₁ for constructing the OT-CFM path x_t and evaluating the frame reconstruction loss.",
          src: "flow", lines: "#L1037-L1050",
        },
        {
          id: "degraded", stage: "1 · Inputs & Targets", x: 318, y: 42, w: 268, h: 68, kind: "audio", status: "ops",
          title: "Degraded x + Mask m", sub: "Extra time mask p=0.70 (100–250 ms)", shape: "[B, S] + bool masks",
          formula: "m_cond = m_obs ∧ valid ∧ ¬extra_mask",
          desc: "Damaged 16 kHz waveform and observed/valid masks. During training, extra contiguous 100–250 ms spans (15–25% of utterance) are zeroed out with 70% probability to prevent acoustic shortcutting.",
          src: "flow", lines: "#L1052-L1073",
        },
        {
          id: "text", stage: "1 · Inputs & Targets", x: 628, y: 42, w: 258, h: 68, kind: "text", status: "ops",
          title: "Transcript → G2P Phonemes", sub: "ARPAbet |V|=45 · 20% null drop", shape: "[B, L] token IDs",
          formula: "With p=0.20: replace with [BOS, NULL, EOS]",
          desc: "EnglishPhonemizer maps transcript text to 45-symbol ARPAbet IDs. Dropping transcripts on 20% of training samples trains the unconditional branch needed for Classifier-Free Guidance.",
          src: "flow", lines: "#L893-L917",
        },
        {
          id: "targetmel", stage: "2 · Feature Extraction", x: 28, y: 144, w: 248, h: 72, kind: "target", status: "trainonly",
          title: "Target Log-Mel x₁", sub: "80 Slaney bins · hop 256 · norm", shape: "[B, 80, T]",
          formula: "x₁ = (logMel(y) − (−4.86)) / 2.27",
          desc: "HiFi-GAN-compatible 16 kHz Slaney 80-bin Log-Mel spectrogram (n_fft=1024, win=1024, hop=256) standardized with empirical training statistics.",
          src: "flow", lines: "#L985-L1035",
        },
        {
          id: "acoustic", stage: "2 · Feature Extraction", x: 318, y: 144, w: 268, h: 74, kind: "frozen", status: "frozen",
          title: "Masked Mel + WavLM", sub: "80 Mel + 13L→128 SSL + mask tokens", shape: "M̃ [B,80,T] · H̃ [B,128,T]",
          formula: "M̃ = where(m, M_deg, tok_mel) · H̃ = where(m, H_SSL, tok_ssl)",
          desc: "Frozen WavLM-base-plus extracts 13 hidden states (CNN + 12 Transformer layers), aggregated via softmax layer weights, LayerNorm(768), Linear(768→128), and interpolated to T Mel frames. Masked frames receive learned mask tokens.",
          src: "flow", lines: "#L642-L687",
        },
        {
          id: "phonemes", stage: "2 · Feature Extraction", x: 628, y: 144, w: 258, h: 74, kind: "text", status: "trainable",
          title: "Phoneme Encoder (2L Trans.)", sub: "Emb 320 · 8 heads · Pre-LN GELU", shape: "[B, L, 320] K/V",
          formula: "H_txt = TransEnc₂(Emb(p) + PosEmb)",
          desc: "2-layer Pre-LN Transformer encoder (d=320, 8 heads, ff=896) builds contextual phoneme representations that feed exclusively into Cross-Attention Keys & Values inside every FlowDiT block.",
          src: "flow", lines: "#L689-L703",
        },
        {
          id: "noise", stage: "3 · OT-CFM & Stem", x: 28, y: 252, w: 242, h: 78, kind: "control", status: "trainonly",
          title: "OT-CFM Path x_t & t", sub: "Gaussian x₀ ~ N(0,I) · t ~ U(0,1)", shape: "x_t [B,80,T] · t [B]",
          formula: "x_t = (1 − (1 − σ_min)t) x₀ + t x₁  (σ_min = 1e-4)",
          desc: "Constructs the optimal-transport straight-line interpolation between Gaussian noise x₀ and clean target Mel x₁ at a random uniform timestep t ∈ (0, 1).",
          src: "flow", lines: "#L1092-L1101",
        },
        {
          id: "concat", stage: "3 · OT-CFM & Stem", x: 320, y: 252, w: 266, h: 78, kind: "model", status: "trainable",
          title: "289-Ch Concat + Conv1d Stem", sub: "[x_t, M̃, m, H̃_SSL] → 2× Conv1d(k=3)", shape: "[B, 289, T] → [B, T, 320]",
          formula: "Z = [x_t(80), M̃(80), m(1), H̃_SSL(128)] → 289 ch",
          desc: "Concatenates generative state x_t, masked degraded Mel, frame mask, and masked WavLM along channels (zero text channels here). Two k=3 Conv1d layers with GELU + sinusoidal positional embeddings project 289→320.",
          src: "flow", lines: "#L717-L741",
        },
        {
          id: "dit", stage: "4 · Generative Backbone", x: 274, y: 388, w: 356, h: 136, kind: "model", status: "trainable",
          title: "6 × FlowDiTBlock1d (14.01M)", sub: "Time MLP (160 → 9×320) · Warm AdaLN gates", shape: "[B, T, 320] → Final LN",
          formula: "x ← x + g_msa·MSA + g_ca·CrossAttn(Q:audio, K/V:text) + g_mlp·ConvFFN",
          subchips: ["AdaLN 9×320", "Self-Attn 8h", "Cross-Attn", "ConvFFN k=5"],
          desc: "Core 6-layer 1D Flow-DiT backbone. AdaLN-Zero gates are warm-started (g_msa=0.1, g_ca=0.2, g_mlp=0.1) so phonetic Cross-Attention receives immediate gradient from step 1. ConvFFN uses depthwise k=5 conv (320→896→320).",
          src: "flow", lines: "#L374-L468",
        },
        {
          id: "ctc", stage: "4 · Generative Backbone", x: 670, y: 414, w: 216, h: 98, kind: "loss", status: "trainonly",
          title: "Aux CTC Head (λ=0.25)", sub: "Linear 320→45 · 2.381 → 0.062", shape: "[B, T, 45] logits",
          formula: "L_CTC = CTC(log_softmax(W·h_norm), phonemes)",
          desc: "Training-only monotonic phoneme alignment head on normalized DiT hidden states (computed on non-dropped transcripts). Forces audio frames inside gaps to align temporally with the conditioning phonemes, breaking modality collapse.",
          src: "flow", lines: "#L929-L983",
        },
        {
          id: "pred", stage: "5 · Prediction & Loss", x: 318, y: 564, w: 268, h: 72, kind: "output", status: "trainable",
          title: "x₁-Residual Mel Estimate x̂₁", sub: "Linear 320→80 + observed Mel skip", shape: "[B, 80, T]",
          formula: "x̂₁ = m ⊙ M̃ + Δ_θ",
          desc: "Instead of predicting noisy velocity directly, the head predicts residual Δ_θ anchored by a soft Mel skip on observed frames. Masked frames are synthesized cleanly from noise + phonetic cross-attention.",
          src: "flow", lines: "#L780-L807",
        },
        {
          id: "loss", stage: "5 · Prediction & Loss", x: 274, y: 674, w: 356, h: 74, kind: "loss", status: "trainonly",
          title: "Weighted x₁ Loss (4× Gap) + 0.25·L_CTC", sub: "L1 + 0.5·MSE (w_gap=4.0, w_obs=1.0) → Backprop", shape: "scalar total_loss",
          formula: "L = Σ w_t·(|x̂₁−x₁| + 0.5(x̂₁−x₁)²) / Σ w_t  +  0.25·L_CTC",
          desc: "Upweights missing and extra-masked frames by 4× so optimization focuses capacity on synthesizing erased words rather than trivially copying observed frames, summed with 0.25 × Auxiliary CTC.",
          src: "flow", lines: "#L1113-L1145",
        },
      ],
      edges: [
        { from: "clean", to: "targetmel", type: "supervision", d: "M 152 110 V 144" },
        { from: "targetmel", to: "noise", type: "supervision", label: "x₁", lx: 170, ly: 233, d: "M 152 216 V 252" },
        { from: "degraded", to: "acoustic", type: "data", d: "M 452 110 V 144" },
        { from: "acoustic", to: "concat", type: "data", label: "M̃, H̃, m", lx: 492, ly: 235, d: "M 452 218 V 252" },
        { from: "noise", to: "concat", type: "control", label: "x_t", lx: 295, ly: 277, d: "M 270 291 H 320" },
        { from: "text", to: "phonemes", type: "text", d: "M 757 110 V 144" },
        { from: "concat", to: "dit", type: "data", label: "320-d", lx: 484, ly: 358, d: "M 452 330 V 388" },
        { from: "phonemes", to: "dit", type: "text", label: "K/V Cross-Attn", lx: 656, ly: 356, d: "M 757 218 V 356 H 554 V 388" },
        { from: "text", to: "ctc", type: "supervision", label: "CTC targets", lx: 856, ly: 296, d: "M 886 76 H 906 V 454 H 886" },
        { from: "dit", to: "ctc", type: "data", label: "h", lx: 650, ly: 446, d: "M 630 462 H 670" },
        { from: "dit", to: "pred", type: "data", label: "Δ_θ", lx: 474, ly: 543, d: "M 452 524 V 564" },
        { from: "acoustic", to: "pred", type: "skip", label: "m ⊙ M̃", lx: 248, ly: 476, d: "M 318 181 H 296 V 356 H 248 V 600 H 318" },
        { from: "pred", to: "loss", type: "data", d: "M 452 636 V 674" },
        { from: "targetmel", to: "loss", type: "supervision", label: "target x₁", lx: 132, ly: 711, d: "M 28 180 H 10 V 711 H 274" },
        { from: "ctc", to: "loss", type: "supervision", label: "0.25·L_CTC", lx: 714, ly: 711, d: "M 778 512 V 711 H 630" },
      ],
    },

    "flow-infer": {
      viewBox: "0 0 920 756",
      defaultNode: "ode",
      context: "<strong>Method A Full (ablation_3) — Inference:</strong> Clean target <code>y</code> and CTC head are completely absent. Integrates 10 Midpoint ODE intervals (20 velocity evaluations) with batched <code>2B</code> CFG (<code>w = 1.5</code>), decodes via frozen 16 kHz HiFi-GAN (80 ms crop fix), and recomposes observed audio bit-exactly.",
      note: "<strong>Exact ODE &amp; Recomposition contract:</strong> At each midpoint evaluation, conditional and null phoneme branches run in a single <code>2B</code> pass (<code>v = v_u + 1.5(v_c − v_u)</code>). When conditioning text is empty (<code>null</code> mode), <code>cfg_scale = 0.0</code> runs a single pass. Final <code>torch.where</code> guarantees <code>observed_max_error == 0.0</code>.",
      zones: [
        { x: 114, y: 234, w: 766, h: 272, label: "Midpoint ODE Loop (10 Steps · 20 NFE) + 2B CFG", cls: "zone-ode" },
      ],
      nodes: [
        {
          id: "degraded", stage: "1 · Leak-Free Inputs", x: 34, y: 22, w: 252, h: 70, kind: "audio", status: "ops",
          title: "Degraded x + Mask m", sub: "16 kHz observed audio only", shape: "[B, S] + bool m",
          formula: "Zero access to clean target y",
          desc: "Only the damaged 16 kHz waveform and observed/valid masks enter feature extraction and final observed-sample recomposition.",
          src: "flow", lines: "#L1215-L1221",
        },
        {
          id: "text", stage: "1 · Leak-Free Inputs", x: 634, y: 22, w: 252, h: 70, kind: "text", status: "ops",
          title: "Conditioning Text", sub: "oracle / noisy_asr / null / shuffled", shape: "[B, L] ARPAbet IDs",
          formula: "Same frozen checkpoint serves all 4 modes",
          desc: "Explicit conditioning transcript passed at test time (exact script, Whisper noisy ASR on damaged audio, empty string, or mismatched shuffled sentence).",
          src: "flow", lines: "#L1225-L1226",
        },
        {
          id: "features", stage: "2 · Frozen Acoustic & Text Enc.", x: 34, y: 124, w: 252, h: 76, kind: "frozen", status: "frozen",
          title: "Masked Mel + WavLM", sub: "80 Mel + 13L→128 SSL + mask tokens", shape: "[B,80,T] + [B,128,T]",
          formula: "Computed once outside the ODE loop",
          desc: "Standardized 80-bin Slaney Log-Mel and frozen WavLM SSL representations are computed once from degraded audio; missing frames receive learned mask tokens.",
          src: "flow", lines: "#L1215-L1221",
        },
        {
          id: "noise", stage: "2 · Frozen Acoustic & Text Enc.", x: 334, y: 124, w: 252, h: 76, kind: "control", status: "ops",
          title: "Initial Noise x₀ ~ N(0, I)", sub: "Deterministic seed · Uniform t ∈ [0,1]", shape: "[B, 80, T]",
          formula: "t_k = k / 10,  k = 0..10  (sway = 0.0)",
          desc: "Normalized 80-bin Mel state initialized from seeded Gaussian noise before integrating forward from t = 0 to t = 1.",
          src: "flow", lines: "#L1248-L1256",
        },
        {
          id: "phonemes", stage: "2 · Frozen Acoustic & Text Enc.", x: 634, y: 124, w: 252, h: 76, kind: "text", status: "trainable",
          title: "Phoneme Enc. + Null Branch", sub: "2L Trans. · [BOS, NULL, EOS] pair", shape: "[2B, L, 320] K/V",
          formula: "Batched pair: [H_cond ; H_null] for CFG",
          desc: "Encodes both the conditioning phonemes and the null sequence [BOS, NULL, EOS], padded to equal length so both CFG branches run in parallel.",
          src: "flow", lines: "#L1226-L1246",
        },
        {
          id: "concat", stage: "3 · Midpoint ODE + CFG Loop", x: 136, y: 282, w: 282, h: 78, kind: "model", status: "trainable",
          title: "289-Ch Concat + Conv1d Stem", sub: "Batched 2B [x_t, M̃, m, H̃_SSL]", shape: "[2B, 289, T] → [2B, T, 320]",
          formula: "Acoustic conditioning duplicated across 2B CFG batch",
          desc: "At each ODE evaluation, stacks current state x_t with acoustic context (M̃, m, H̃_SSL) and projects 289→320 channels via 2× Conv1d(k=3) + sinusoidal positions.",
          src: "flow", lines: "#L1273-L1290",
        },
        {
          id: "dit", stage: "3 · Midpoint ODE + CFG Loop", x: 468, y: 282, w: 368, h: 78, kind: "model", status: "trainable",
          title: "6 × FlowDiTBlock1d → x̂₁", sub: "Self-Attn + Text K/V Cross-Attn + ConvFFN", shape: "[2B, 80, T] (m⊙M̃ + Δ_θ)",
          formula: "x̂₁ = m ⊙ M̃ + Δ_θ(x_t, t, H_txt)",
          desc: "Executes the identical 6-layer Flow-DiT backbone in a single batched 2B forward pass (conditional + unconditional) to estimate clean normalized Mel x̂₁.",
          src: "flow", lines: "#L780-L807",
        },
        {
          id: "cfg", stage: "3 · Midpoint ODE + CFG Loop", x: 136, y: 400, w: 318, h: 80, kind: "control", status: "ops",
          title: "Velocity Conversion + CFG (1.5)", sub: "x₁ → OT-CFM velocity · split 2B → B", shape: "[B, 80, T] guided v",
          formula: "v_θ = (x̂₁ − (1−σ)x_t)/(1−(1−σ)t) · v = v_u + 1.5(v_c − v_u)",
          desc: "Converts conditional and unconditional x̂₁ estimates into OT-CFM velocities, then extrapolates along the text-guidance direction with validation-selected scale w = 1.5.",
          src: "flow", lines: "#L822-L839",
        },
        {
          id: "ode", stage: "3 · Midpoint ODE + CFG Loop", x: 504, y: 400, w: 332, h: 80, kind: "control", status: "ops",
          title: "Midpoint ODE Step (k₁, k₂)", sub: "2 velocity evals/step · 10 steps total", shape: "[B, 80, T] → Mel at t=1",
          formula: "k₁ = v(x_t, t),  k₂ = v(x_t + ½h k₁, t + ½h),  x_{t+h} = x_t + h k₂",
          desc: "Second-order midpoint integrator advances the Mel state across 10 intervals (h = 0.1) until t = 1, yielding sharper spectral structure than 1-step Euler.",
          src: "flow", lines: "#L1294-L1308",
        },
        {
          id: "vocoder", stage: "4 · 16 kHz Vocoder & Recomposition", x: 262, y: 544, w: 396, h: 72, kind: "frozen", status: "frozen",
          title: "❄ Frozen HiFi-GAN 16 kHz (80 ms Crop Fix)", sub: "Denorm (×2.27 − 4.86) → Decode → Strip 5×256 pad", shape: "[B, S] candidate",
          formula: "Copy-synthesis ceiling: UTMOS 4.023 · PESQ 3.030 · STOI 0.895",
          desc: "Denormalizes generated Log-Mel and decodes natively at 16 kHz with speechbrain/tts-hifigan-libritts-16kHz, symmetrically stripping SpeechBrain's 1,280-sample (80 ms) inference padding.",
          src: "flow", lines: "#L1311-L1329",
        },
        {
          id: "copy", stage: "4 · 16 kHz Vocoder & Recomposition", x: 262, y: 654, w: 396, h: 76, kind: "output", status: "ops",
          title: "In-Gap Align + Bit-Exact Copy", sub: "Collar lag/polarity/RMS + 64-smp ramp + torch.where", shape: "[B, S] · obs_max_err = 0.0",
          formula: "ŷ = m ⊙ x + (1 − m) ⊙ ŷ_aligned",
          desc: "Aligns vocoder lag/polarity/RMS strictly inside missing gaps with a 64-sample (4 ms) cosine edge ramp, then copies observed samples bit-exactly from degraded input x.",
          src: "flow", lines: "#L1371-L1385",
        },
      ],
      edges: [
        { from: "degraded", to: "features", type: "data", d: "M 160 92 V 124" },
        { from: "features", to: "concat", type: "data", label: "M̃, H̃, m", lx: 222, ly: 217, d: "M 184 200 V 282" },
        { from: "noise", to: "concat", type: "control", label: "x₀", lx: 382, ly: 218, d: "M 460 200 V 218 H 314 V 282" },
        { from: "text", to: "phonemes", type: "text", d: "M 760 92 V 124" },
        { from: "phonemes", to: "dit", type: "text", label: "2B K/V", lx: 794, ly: 217, d: "M 760 200 V 282" },
        { from: "concat", to: "dit", type: "data", d: "M 418 321 H 468" },
        { from: "dit", to: "cfg", type: "data", label: "x̂₁ (cond & null)", lx: 472, ly: 380, d: "M 652 360 V 380 H 295 V 400" },
        { from: "cfg", to: "ode", type: "control", label: "v", lx: 479, ly: 428, d: "M 454 440 H 504" },
        { from: "ode", to: "concat", type: "loop", label: "t < 1 (repeat)", lx: 604, ly: 264, d: "M 836 440 H 862 V 264 H 366 V 282" },
        { from: "ode", to: "vocoder", type: "data", label: "t = 1 (Mel)", lx: 564, ly: 522, d: "M 670 480 V 522 H 460 V 544" },
        { from: "vocoder", to: "copy", type: "data", d: "M 460 616 V 654" },
        { from: "degraded", to: "copy", type: "skip", label: "observed x (m=1)", lx: 132, ly: 692, d: "M 34 57 H 14 V 692 H 262" },
      ],
    },

    "wave-train": {
      viewBox: "0 0 920 644",
      defaultNode: "ctx",
      context: "<strong>Wave-U-Net 05b — Training:</strong> Low-compression 1-D waveform U-Net (<code>1.85M</code> trainable params, <code>16×</code> temporal reduction to 1 kHz bottleneck). Trained audio-only in Phase 05b on speaker-disjoint LibriTTS-R without text or neural vocoder.",
      note: "<strong>Why Wave-U-Net excels at phase &amp; edges:</strong> Preserving a 1 kHz bottleneck rate and wiring 4 full-resolution encoder→decoder skip bridges maintains exact waveform phase (<code>SI-SDR 13.76 dB</code> on mild), making it both a strong baseline and the ideal short-gap anchor inside Method B Hybrid.",
      zones: [
        { x: 22, y: 16,  w: 876, h: 468, label: "Symmetric 4-Level Wave-U-Net (16× Compression · 1 kHz Bottleneck)", cls: "" },
        { x: 22, y: 504, w: 876, h: 122, label: "Training-Only Supervision", cls: "zone-train" },
      ],
      nodes: [
        {
          id: "degraded", stage: "1 · Waveform Input", x: 42, y: 48, w: 292, h: 74, kind: "audio", status: "ops",
          title: "Degraded x + Masks", sub: "3 channels: [x, observed, valid]", shape: "[B, 3, S] · 16 kHz",
          formula: "X_in = stack([x, m_obs, m_valid], dim=1)",
          desc: "Direct 1-D waveform input paired with binary observed and valid masks. No phonetic input or spectrogram transform is used.",
          src: "wave", lines: "#L183-L195",
        },
        {
          id: "stem", stage: "2 · Encoder Path (↓ 16×)", x: 42, y: 158, w: 292, h: 74, kind: "model", status: "trainable",
          title: "Conv1d Stem (3 → 16, k=7)", sub: "Non-causal · pad to multiple of 16", shape: "[B, 16, S]",
          formula: "Conv1d(3 → 16, kernel=7, padding=3)",
          desc: "Embeds the 3 waveform/mask channels into 16 feature maps after right-padding S to a multiple of hop_length = 16.",
          src: "wave", lines: "#L126-L196",
        },
        {
          id: "enc", stage: "2 · Encoder Path (↓ 16×)", x: 42, y: 268, w: 292, h: 82, kind: "model", status: "trainable",
          title: "4× Encoder Stages (↓ 2× each)", sub: "3× DilatedRes (1,3,9) + Stride-2 Conv", shape: "16→32→64→128→256",
          formula: "Save pre-downsample skip_l before Conv1d(k=4, s=2)",
          desc: "Four 2× downsampling blocks progressively double channels (16→256) while reducing temporal resolution to 1 kHz (S/16), caching 4 high-resolution skip tensors.",
          src: "wave", lines: "#L127-L203",
        },
        {
          id: "ctx", stage: "3 · Non-Causal Bottleneck", x: 294, y: 386, w: 332, h: 80, kind: "model", status: "trainable",
          title: "6× Depthwise Dilated Bottleneck", sub: "Dilations (1, 3, 9, 27, 81, 243) · k=7", shape: "[B, 256, S/16] · 1 kHz",
          formula: "ELU → DWConv1d(k=7, dil=d) → ELU → 1×1 Conv + res",
          desc: "Six inexpensive depthwise dilated residual units expand the non-causal receptive field across the full utterance (~2.18 s at 1 kHz) to bridge long bursts.",
          src: "wave", lines: "#L84-L142",
        },
        {
          id: "dec", stage: "4 · Decoder Path (↑ 16×)", x: 586, y: 268, w: 292, h: 82, kind: "model", status: "trainable",
          title: "4× Decoder Stages (↑ 2× each)", sub: "ConvTranspose + Skip Cat + 1×1 Fuse", shape: "256→128→64→32→16",
          formula: "Refine(Conv1×1(cat[Upsample(h), skip_l]))",
          desc: "Mirrors the encoder: doubles temporal length via ConvTranspose1d(k=4, s=2), concatenates the matching encoder skip, fuses channels with 1×1 Conv, and refines with dilations (1,3,9).",
          src: "wave", lines: "#L143-L218",
        },
        {
          id: "head", stage: "4 · Decoder Path (↑ 16×)", x: 586, y: 158, w: 292, h: 74, kind: "model", status: "trainable",
          title: "Tanh Prediction Head (16 → 1)", sub: "ELU → Conv1d(k=7) → Tanh · crop S", shape: "[B, S] predicted",
          formula: "ŷ_raw = tanh(Conv1d(ELU(h)))[:, :S]",
          desc: "Produces a bounded [-1, 1] 16 kHz waveform prediction cropped cleanly back to the exact unpadded sample length S.",
          src: "wave", lines: "#L163-L219",
        },
        {
          id: "copy", stage: "5 · Bit-Exact Output & Loss", x: 586, y: 48, w: 292, h: 74, kind: "output", status: "ops",
          title: "Bit-Exact torch.where Copy", sub: "Original x on observed · ŷ_raw in gaps", shape: "[B, S] · obs_max_err = 0.0",
          formula: "ŷ = torch.where(m_obs ∧ valid, x, ŷ_raw)",
          desc: "Enforces zero modification on observed samples inside the forward pass itself; invalid padding positions are zeroed.",
          src: "wave", lines: "#L226-L229",
        },
        {
          id: "clean", stage: "5 · Bit-Exact Output & Loss", x: 42, y: 534, w: 292, h: 74, kind: "target", status: "trainonly",
          title: "Clean Target y", sub: "Supervision only — never an input", shape: "[B, S] · 16 kHz",
          formula: "Clean reference used only inside loss function",
          desc: "Reference 16 kHz waveform compared against the restored waveform to compute multi-resolution spectral and time-domain losses.",
          src: "wloss", lines: "#L49-L65",
        },
        {
          id: "loss", stage: "5 · Bit-Exact Output & Loss", x: 418, y: 534, w: 460, h: 74, kind: "loss", status: "trainonly",
          title: "Supervised Waveform Objective", sub: "Multi-Res CodecLoss (FFT 256/512/1024) + 5× Missing L1", shape: "scalar total_loss",
          formula: "L = L_codec(wav + mag + spec + complex) + 5.0 · L1_missing",
          desc: "Combines multi-resolution STFT magnitude/spectral/complex losses with 5× weighted sample-level L1 strictly inside erased gaps.",
          src: "wloss", lines: "#L21-L65",
        },
      ],
      edges: [
        { from: "degraded", to: "stem", type: "data", d: "M 188 122 V 158" },
        { from: "stem", to: "enc", type: "data", d: "M 188 232 V 268" },
        { from: "enc", to: "ctx", type: "data", label: "S/16", lx: 226, ly: 414, d: "M 188 350 V 426 H 294" },
        { from: "ctx", to: "dec", type: "data", label: "1 kHz", lx: 694, ly: 414, d: "M 626 426 H 732 V 350" },
        { from: "enc", to: "dec", type: "skip", label: "4 skip bridges (16..128 ch)", lx: 460, ly: 308, d: "M 334 309 H 586" },
        { from: "dec", to: "head", type: "data", d: "M 732 268 V 232" },
        { from: "head", to: "copy", type: "data", d: "M 732 158 V 122" },
        { from: "degraded", to: "copy", type: "skip", label: "observed copy (m=1)", lx: 460, ly: 85, d: "M 334 85 H 586" },
        { from: "clean", to: "loss", type: "supervision", label: "target y", lx: 376, ly: 558, d: "M 334 571 H 418" },
        { from: "copy", to: "loss", type: "data", label: "restored ŷ", lx: 858, ly: 492, d: "M 878 85 H 904 V 571 H 878" },
      ],
    },

    "wave-infer": {
      viewBox: "0 0 920 500",
      defaultNode: "copy",
      context: "<strong>Wave-U-Net 05b — Inference:</strong> Single deterministic 16 kHz forward pass (<code>1.85M</code> params, zero sampling loop, zero vocoder). Also serves as the phase-aligned acoustic anchor blended into Method B Hybrid.",
      note: "<strong>Fast &amp; phase-locked:</strong> Because Wave-U-Net operates directly in the 16 kHz sample domain without Mel phase reconstruction, it delivers smooth gap edges and high SI-SDR, but cannot infer erased words without text.",
      zones: [
        { x: 22, y: 16, w: 876, h: 466, label: "Single-Pass Deterministic 16 kHz Forward Pass (No Target · No Vocoder)", cls: "" },
      ],
      nodes: [
        {
          id: "degraded", stage: "1 · Waveform Input", x: 42, y: 48, w: 292, h: 74, kind: "audio", status: "ops",
          title: "Degraded x + Masks", sub: "16 kHz · audio-only (null mode)", shape: "[B, 3, S]",
          formula: "X_in = stack([x, m_obs, m_valid], dim=1)",
          desc: "Receives only the degraded waveform and binary observed/valid masks. No transcript is consumed.",
          src: "wave", lines: "#L183-L195",
        },
        {
          id: "stem", stage: "2 · Encoder Path (↓ 16×)", x: 42, y: 158, w: 292, h: 74, kind: "model", status: "frozen",
          title: "Conv1d Stem (3 → 16, k=7)", sub: "Pad to multiple of 16", shape: "[B, 16, S]",
          formula: "Checkpoint: wave_unet_pilot_best.pt",
          desc: "Non-causal kernel-7 convolution embedding the 3 input channels into 16 features.",
          src: "wave", lines: "#L126-L196",
        },
        {
          id: "enc", stage: "2 · Encoder Path (↓ 16×)", x: 42, y: 268, w: 292, h: 82, kind: "model", status: "frozen",
          title: "4× Encoder Stages (↓ 2×)", sub: "Dilations (1,3,9) · Save 4 skips", shape: "[B, 256, S/16] exit",
          formula: "16 → 32 → 64 → 128 → 256 channels",
          desc: "Extracts multi-scale pitch and harmonic detail while caching pre-downsample skip feature maps for the decoder.",
          src: "wave", lines: "#L127-L203",
        },
        {
          id: "ctx", stage: "3 · Non-Causal Bottleneck", x: 294, y: 386, w: 332, h: 80, kind: "model", status: "frozen",
          title: "6× Depthwise Dilated Bottleneck", sub: "Dilations (1, 3, 9, 27, 81, 243)", shape: "[B, 256, S/16] · 1 kHz",
          formula: "Utterance-scale receptive field at 1 kHz",
          desc: "Propagates left and right acoustic context across long gaps using 6 depthwise dilated residual blocks.",
          src: "wave", lines: "#L84-L142",
        },
        {
          id: "dec", stage: "4 · Decoder Path (↑ 16×)", x: 586, y: 268, w: 292, h: 82, kind: "model", status: "frozen",
          title: "4× Decoder Stages (↑ 2×)", sub: "Upsample + Skip Cat + 1×1 Fuse", shape: "[B, 16, S] exit",
          formula: "256 → 128 → 64 → 32 → 16 channels",
          desc: "Rebuilds full 16 kHz resolution using transposed convolutions fused with the 4 encoder skip tensors.",
          src: "wave", lines: "#L143-L218",
        },
        {
          id: "head", stage: "4 · Decoder Path (↑ 16×)", x: 586, y: 158, w: 292, h: 74, kind: "model", status: "frozen",
          title: "Tanh Prediction Head", sub: "Crop back to exact sample length S", shape: "[B, S] predicted",
          formula: "ŷ_raw = tanh(Conv1d(ELU(h)))[:, :S]",
          desc: "Maps 16 channels to a 1-channel waveform estimate bounded in [-1, 1].",
          src: "wave", lines: "#L163-L219",
        },
        {
          id: "copy", stage: "5 · Bit-Exact Output", x: 586, y: 48, w: 292, h: 74, kind: "output", status: "ops",
          title: "Bit-Exact torch.where Copy", sub: "Final baseline + Method B anchor", shape: "[B, S] · obs_max_err = 0.0",
          formula: "ŷ = torch.where(m_obs ∧ valid, x, ŷ_raw)",
          desc: "Copies observed samples bit-for-bit from x and inserts predictions strictly inside missing bursts.",
          src: "wave", lines: "#L226-L229",
        },
      ],
      edges: [
        { from: "degraded", to: "stem", type: "data", d: "M 188 122 V 158" },
        { from: "stem", to: "enc", type: "data", d: "M 188 232 V 268" },
        { from: "enc", to: "ctx", type: "data", label: "S/16", lx: 226, ly: 414, d: "M 188 350 V 426 H 294" },
        { from: "ctx", to: "dec", type: "data", label: "1 kHz", lx: 694, ly: 414, d: "M 626 426 H 732 V 350" },
        { from: "enc", to: "dec", type: "skip", label: "4 skip bridges (16..128 ch)", lx: 460, ly: 308, d: "M 334 309 H 586" },
        { from: "dec", to: "head", type: "data", d: "M 732 268 V 232" },
        { from: "head", to: "copy", type: "data", d: "M 732 158 V 122" },
        { from: "degraded", to: "copy", type: "skip", label: "observed copy (m=1)", lx: 460, ly: 85, d: "M 334 85 H 586" },
      ],
    },

    "f5-train": {
      viewBox: "0 0 920 598",
      defaultNode: "comparison",
      context: "<strong>Method B Provenance &amp; Selection (No F5-TTS Training):</strong> The <code>337.10M</code> F5-TTS backbone and Vocos arrive as frozen external checkpoints. Only our <code>1.85M</code> Wave-U-Net 05b anchor was trained in this project; validation selected <code>Hybrid</code> over <code>Pure</code> with zero weight updates.",
      note: "<strong>Scientific transparency:</strong> Because external F5-TTS pretraining (~100k h Emilia) may overlap LibriVox/LibriTTS, Method B is reported strictly as a <em>pretrained upper-bound reference</em>, not a data-matched comparison against our from-scratch Method A (14M, 5.5 h).",
      zones: [
        { x: 24,  y: 16,  w: 388, h: 332, label: "Project-Trained Branch (Phase 05b)", cls: "" },
        { x: 508, y: 16,  w: 388, h: 332, label: "External Frozen Reference (Zero Fine-Tuning)", cls: "zone-frozen" },
        { x: 168, y: 372, w: 584, h: 208, label: "Validation Selection (No Updates)", cls: "zone-ode" },
      ],
      nodes: [
        {
          id: "pilot", stage: "1 · Independent Origins", x: 46, y: 48, w: 344, h: 72, kind: "audio", status: "ops",
          title: "Speaker-Disjoint Pilot (05b)", sub: "2,048 train / 600 val · LibriTTS-R 16 kHz", shape: "0 shared speakers",
          formula: "Deterministic Gilbert-Elliott packet loss",
          desc: "Project-internal speaker-disjoint training split used to train the Wave-U-Net 05b baseline.",
          src: "pipeline", lines: "",
        },
        {
          id: "external", stage: "1 · Independent Origins", x: 530, y: 48, w: 344, h: 72, kind: "frozen", status: "frozen",
          title: "External Pretraining (Emilia)", sub: "SWivid/F5-TTS (F5TTS_v1_Base · ~100k h)", shape: "337,096,804 params",
          formula: "Developed externally — never retrained here",
          desc: "Official pretrained Flow Matching TTS backbone (DiT + ConvNeXt text refinement) trained on ~100k hours of multilingual Emilia audio.",
          src: "f5run", lines: "",
        },
        {
          id: "wtrain", stage: "2 · Checkpoints", x: 46, y: 152, w: 344, h: 74, kind: "model", status: "trainable",
          title: "Wave-U-Net 05b Supervised Run", sub: "CodecLoss + 5× missing L1 · Early stopping", shape: "1.85M trained params",
          formula: "+12.25% paired missing-L1 gain on val",
          desc: "Passed all Phase 05b pilot gates (CI [+10.93%, +13.62%], non-regressed SI-SDR, bit-exact observed samples).",
          src: "wave", lines: "#L107-L230",
        },
        {
          id: "frozen", stage: "2 · Checkpoints", x: 530, y: 152, w: 344, h: 74, kind: "frozen", status: "frozen",
          title: "❄ Frozen F5-TTS + Vocos 24 kHz", sub: "model_1250000.safetensors · requires_grad=False", shape: "24 kHz · 100-bin Mel",
          formula: "verify_anti_leakage_signature(f5_generate_24k_fn)",
          desc: "Loaded strictly read-only in eval mode. Runtime signature inspection asserts the generator can never accept clean target tensors.",
          src: "f5", lines: "#L31-L38",
        },
        {
          id: "wckpt", stage: "2 · Checkpoints", x: 46, y: 258, w: 344, h: 70, kind: "output", status: "frozen",
          title: "wave_unet_pilot_best.pt", sub: "Frozen acoustic anchor for micro-gaps & edges", shape: "16 kHz phase-locked",
          formula: "Dominates bursts ≤ 20 ms & 4 ms gap edges",
          desc: "Reused without modifying any weights to stabilize transitions and short gaps inside Method B Hybrid.",
          src: "f5", lines: "#L353-L375",
        },
        {
          id: "f5ready", stage: "2 · Checkpoints", x: 530, y: 258, w: 344, h: 70, kind: "control", status: "frozen",
          title: "Zero-Shot Multi-Burst Wrapper", sub: "NFE=16 · Sway -1.0 · CFG 2.0 (0.0 blank)", shape: "Non-leaky 24 kHz infilling",
          formula: "Observed-only RMS = 0.1 normalization",
          desc: "Adapts F5-TTS to multi-burst speech inpainting using strictly observed samples for RMS gain and conservative frame masking.",
          src: "f5run", lines: "",
        },
        {
          id: "comparison", stage: "3 · Validation Model Selection", x: 214, y: 400, w: 492, h: 72, kind: "control", status: "ops",
          title: "Validation Benchmark: Pure vs. Hybrid (kaggle_09)", sub: "400 val clips × 3 regimes · 7 unified metrics", shape: "Hybrid wins 5/5 (Med & Ext)",
          formula: "Mild PESQ +0.345 · UTMOS +0.148 vs Pure",
          desc: "Evaluates F5-TTS Pure against our duration-aware F5-TTS + Wave-U-Net Hybrid on validation before touching test.clean.",
          src: "pipeline", lines: "",
        },
        {
          id: "selected", stage: "3 · Validation Model Selection", x: 214, y: 496, w: 492, h: 68, kind: "output", status: "frozen",
          title: "Frozen F5-TTS Hybrid Selected for Test Freeze", sub: "Locked configuration · Evaluated once on test.clean", shape: "obs_max_err == 0.0",
          formula: "Extreme test WER: 0.1053 (oracle) vs 0.5662 (null)",
          desc: "Promoted to kaggle_10 final held-out evaluation with fixed heuristic duration/cosine blending (max_pretrained_weight = 0.85).",
          src: "f5", lines: "#L168-L350",
        },
      ],
      edges: [
        { from: "pilot", to: "wtrain", type: "data", d: "M 218 120 V 152" },
        { from: "wtrain", to: "wckpt", type: "data", d: "M 218 226 V 258" },
        { from: "external", to: "frozen", type: "data", d: "M 702 120 V 152" },
        { from: "frozen", to: "f5ready", type: "data", d: "M 702 226 V 258" },
        { from: "wckpt", to: "comparison", type: "skip", label: "anchor", lx: 266, ly: 357, d: "M 218 328 V 360 H 426 V 400" },
        { from: "f5ready", to: "comparison", type: "control", label: "generator", lx: 646, ly: 357, d: "M 702 328 V 360 H 516 V 400" },
        { from: "comparison", to: "selected", type: "data", d: "M 460 472 V 496" },
      ],
    },

    "f5-infer": {
      viewBox: "0 0 920 742",
      defaultNode: "fusion",
      context: "<strong>Method B (F5-TTS Hybrid) — Dual-Branch Inference:</strong> Runs frozen 24 kHz <code>F5-TTS + Vocos</code> in parallel with our trained 16 kHz <code>Wave-U-Net 05b</code> anchor on the exact same damaged input, fusing only inside missing bursts via a duration- and boundary-aware cosine window.",
      note: "<strong>Exact mask &amp; fusion semantics:</strong> F5's <code>edit_mask</code> is <code>True</code> on observed Mel frames and <code>False</code> on frames to synthesize (conservative projection: any frame touching a missing sample is regenerated). Blank text automatically sets <code>CFG = 0.0</code>. Final <code>torch.where</code> preserves 16 kHz observed samples bit-exactly.",
      zones: [
        { x: 20,  y: 126, w: 580, h: 366, label: "24 kHz Frozen F5-TTS + Vocos Branch (Long-Gap Interior)", cls: "zone-frozen" },
        { x: 616, y: 126, w: 284, h: 366, label: "16 kHz Trained Anchor", cls: "" },
      ],
      nodes: [
        {
          id: "degraded", stage: "1 · Shared 16 kHz Inputs", x: 34, y: 20, w: 262, h: 72, kind: "audio", status: "ops",
          title: "Degraded Waveform x", sub: "16 kHz · anti-leakage verified", shape: "[B, S] · 16 kHz",
          formula: "verify_anti_leakage_signature passed",
          desc: "Damaged 16 kHz waveform feeds both parallel branches and supplies exact observed samples at final recomposition.",
          src: "f5", lines: "#L31-L38",
        },
        {
          id: "mask", stage: "1 · Shared 16 kHz Inputs", x: 328, y: 20, w: 262, h: 72, kind: "control", status: "ops",
          title: "Sample Observation Mask m", sub: "True = observed · False = gap", shape: "[B, S] bool",
          formula: "Missing bursts = contiguous (~m & valid) spans",
          desc: "Sample-level mask projected conservatively to 24 kHz Mel frames for F5-TTS and passed directly to Wave-U-Net and final blending.",
          src: "f5", lines: "#L102-L165",
        },
        {
          id: "text", stage: "1 · Shared 16 kHz Inputs", x: 622, y: 20, w: 262, h: 72, kind: "text", status: "ops",
          title: "Conditioning String", sub: "oracle / noisy_asr / null / shuffled", shape: "list[str]",
          formula: "Non-empty → CFG 2.0 · Empty → CFG 0.0",
          desc: "Same 4 conditioning controls evaluated on the identical frozen F5-TTS checkpoint.",
          src: "f5", lines: "#L40-L56",
        },
        {
          id: "resample", stage: "2 · 24 kHz Prep & Parallel Anchor", x: 30, y: 156, w: 180, h: 78, kind: "audio", status: "ops",
          title: "16→24 kHz + RMS", sub: "FFT resample · obs RMS 0.1", shape: "[B, T₂₄, 100] Mel",
          formula: "Gain estimated on nonzero observed samples only",
          desc: "Bandlimited Fourier resampler converts 16→24 kHz; scales observed RMS toward 0.1 without touching clean targets, then extracts 100-bin Vocos Mel.",
          src: "f5", lines: "#L59-L99",
        },
        {
          id: "frame", stage: "2 · 24 kHz Prep & Parallel Anchor", x: 222, y: 156, w: 180, h: 78, kind: "control", status: "ops",
          title: "F5 edit_mask", sub: "Conservative: True = keep", shape: "[B, T₂₄] bool",
          formula: "edit_mask = ~any(missing in frame span)",
          desc: "Projects 16 kHz sample mask onto 24 kHz Mel frames (ratio 1.5×). Any frame overlapping a missing sample is marked False to be infilled.",
          src: "f5", lines: "#L102-L142",
        },
        {
          id: "tokens", stage: "2 · 24 kHz Prep & Parallel Anchor", x: 414, y: 156, w: 176, h: 78, kind: "text", status: "ops",
          title: "F5 Text Tokens", sub: "Char/Pinyin or [\" \"] blank", shape: "token list",
          formula: "convert_char_to_pinyin(text)",
          desc: "Tokenizes conditioning strings with F5-TTS's custom vocabulary; empty strings map to a single blank token with CFG disabled.",
          src: "f5run", lines: "",
        },
        {
          id: "f5", stage: "3 · Parallel Generation", x: 50, y: 268, w: 520, h: 82, kind: "frozen", status: "frozen",
          title: "❄ Frozen F5-TTS CFM (DiT + ConvNeXt)", sub: "337.10M params · 16 Euler steps · Sway −1.0 · CFG 2.0", shape: "[B, T₂₄, 100] Mel",
          formula: "cfm_model.sample(cond=mel_cond, edit_mask=m₂₄, steps=16)",
          desc: "Synthesizes missing Mel spans conditioned on observed 24 kHz Mel context and text tokens, then restores observed conditioning Mel frames.",
          src: "f5run", lines: "",
        },
        {
          id: "unet", stage: "3 · Parallel Generation", x: 630, y: 254, w: 256, h: 108, kind: "model", status: "frozen",
          title: "Wave-U-Net 05b", sub: "Trained 1.85M · phase-locked edges", shape: "[B, S] 16 kHz anchor",
          formula: "16× U-Net + 6× dilated bottleneck",
          desc: "Project-trained 1.85M acoustic model running independently on the 16 kHz degraded waveform to provide a phase-aligned anchor that stabilizes micro-gaps (≤20 ms) and 4 ms cosine boundaries.",
          src: "wave", lines: "#L167-L229",
        },
        {
          id: "vocoder", stage: "3 · Parallel Generation", x: 50, y: 386, w: 520, h: 82, kind: "frozen", status: "frozen",
          title: "❄ Frozen Vocos 24 kHz → 16 kHz FFT Resample", sub: "Decode Mel → Undo RMS scale → Bandlimited 24→16 kHz", shape: "[B, S] F5 candidate",
          formula: "FFT round-trip error = 3.3e-7 (LSD 0.0116 dB)",
          desc: "Decodes the 24 kHz Mel spectrogram via Vocos, divides back by the observed RMS gain, and resamples cleanly back to 16 kHz.",
          src: "f5run", lines: "",
        },
        {
          id: "fusion", stage: "4 · In-Gap Fusion & Bit-Exact Copy", x: 204, y: 526, w: 528, h: 80, kind: "model", status: "ops",
          title: "In-Gap Alignment + Duration-Aware Cosine Blend", sub: "Collar lag/polarity/RMS + 64-smp ramp + α(pos) ≤ 0.85", shape: "[B, S] gap blend",
          formula: "ŷ_gap(p) = (1 − α(p))·y_UNet + α(p)·y_F5  (α_max ≤ 0.85)",
          desc: "Aligns Vocos lag (±16 smp), polarity, and local RMS from observed collars, then blends Wave-U-Net (dominant at edges & short bursts ≤20 ms) with F5-TTS (dominant in long interiors ≥100 ms).",
          src: "f5", lines: "#L222-L340",
        },
        {
          id: "copy", stage: "4 · In-Gap Fusion & Bit-Exact Copy", x: 204, y: 642, w: 528, h: 76, kind: "output", status: "ops",
          title: "Bit-Exact Observed Selection (torch.where)", sub: "Original 16 kHz x on observed · blended candidate strictly inside gaps", shape: "[B, S] · obs_max_err = 0.0",
          formula: "ŷ = torch.where(m_obs ∧ valid, x, ŷ_gap)",
          desc: "Guarantees zero alteration of observed samples (obs_max_err == 0.0) across all 400 test utterances and 330 demo reconstructions.",
          src: "f5", lines: "#L342-L345",
        },
      ],
      edges: [
        { from: "degraded", to: "resample", type: "data", d: "M 120 92 V 156" },
        { from: "degraded", to: "unet", type: "data", label: "16 kHz x", lx: 734, ly: 196, d: "M 224 92 V 106 H 734 V 254" },
        { from: "mask", to: "frame", type: "control", d: "M 390 92 V 112 H 312 V 156" },
        { from: "mask", to: "unet", type: "control", d: "M 488 92 V 114 H 788 V 254" },
        { from: "text", to: "tokens", type: "text", d: "M 696 92 V 116 H 502 V 156" },
        { from: "resample", to: "f5", type: "data", d: "M 120 234 V 268" },
        { from: "frame", to: "f5", type: "control", label: "edit_mask", lx: 344, ly: 251, d: "M 312 234 V 268" },
        { from: "tokens", to: "f5", type: "text", label: "text", lx: 528, ly: 251, d: "M 502 234 V 268" },
        { from: "f5", to: "vocoder", type: "data", d: "M 310 350 V 386" },
        { from: "vocoder", to: "fusion", type: "data", label: "F5 cand (α)", lx: 356, ly: 506, d: "M 310 468 V 526" },
        { from: "unet", to: "fusion", type: "skip", label: "anchor (1−α)", lx: 794, ly: 516, d: "M 758 362 V 566 H 732" },
        { from: "fusion", to: "copy", type: "data", d: "M 468 606 V 642" },
        { from: "degraded", to: "copy", type: "skip", label: "observed x (m=1)", lx: 102, ly: 680, d: "M 34 56 H 10 V 680 H 204" },
      ],
    },
  };

  /* ==========================================================================
     2. Model-Specific Deep-Dive Specs, Parameter Budgets & Train/Infer Diffs
     ========================================================================== */
  const MODEL_SPECS = {
    flow: {
      title: "Method A · Mini-FlowSE 16 kHz (ablation_3)",
      shapeCaption: "Example shapes for a 4.0 s clip at 16 kHz (S = 64,000 samples, T ≈ 250 Mel frames)",
      shapes: [
        ["Waveform x / y", "[B, 64,000]", "16 kHz mono float32"],
        ["Log-Mel M / M̃", "[B, 80, T]", "Slaney 80-bin, hop=256, n_fft=1024"],
        ["WavLM H_SSL (frozen)", "[B, 128, T]", "13L weighted → LN(768) → Linear → interp T"],
        ["Frame mask m", "[B, 1, T]", "Conservative sample→frame projection"],
        ["Generative state x_t", "[B, 80, T]", "Normalized Log-Mel OT-CFM state"],
        ["Concatenated Z", "[B, 289, T]", "80 (x_t) + 80 (M̃) + 1 (m) + 128 (H̃_SSL)"],
        ["Audio DiT hidden", "[B, T, 320]", "2× Conv1d(k=3) stem + 6× FlowDiTBlock1d"],
        ["Text K/V embeddings", "[B, L, 320]", "ARPAbet (|V|=45) → 2-layer Transformer (8h)"],
        ["Mel residual Δ_θ / x̂₁", "[B, 80, T]", "x̂₁ = m ⊙ M̃ + Δ_θ (Linear 320→80)"],
        ["Aux CTC logits", "[B, T, 45]", "Training-only monotonic phoneme head"],
      ],
      configs: [
        ["Trainable Params", "14,009,978 (14.01M)"],
        ["Training Data", "8,192 clips (~5.5 h)"],
        ["GPU Budget (T4)", "34.9 min · 1.48 GiB VRAM"],
        ["Mel Normalization", "mean = −4.86 · std = 2.27"],
        ["Backbone", "6L DiT · d=320 · 8h · ff=896"],
        ["ConvFFN / AdaLN", "DWConv k=5 · 9×320 warm gates"],
        ["Anti-Collapse", "Mask 70% · 4× gap · CTC 0.25"],
        ["ODE & CFG (Frozen)", "Midpoint 10 steps · CFG = 1.5"],
      ],
      params: [
        { name: "Mini-FlowSE (Ours)", val: "14.01M", pct: 28, kind: "trainable" },
        { name: "WavLM (Frozen)", val: "94.4M", pct: 80, kind: "frozen" },
        { name: "HiFi-GAN (Frozen)", val: "13.9M", pct: 27, kind: "frozen" },
      ],
      diff: [
        ["Clean waveform y & Target Mel x₁", "on", "Active (OT-CFM path + loss)", "off", "Absent (zero target leakage)"],
        ["Extra acoustic masking (p=0.70)", "on", "Active (100–250 ms spans)", "off", "Disabled (real test gaps only)"],
        ["Text dropout (p=0.20 → NULL)", "on", "Active (trains uncond branch)", "off", "Controlled by eval mode"],
        ["Auxiliary CTC Head (λ=0.25)", "on", "Active (2.381 → 0.062)", "off", "Not invoked at inference"],
        ["Midpoint ODE + 2B CFG (w=1.5)", "off", "Single random t ∈ (0,1)", "on", "10 steps · 20 velocity evals"],
        ["Frozen HiFi-GAN + 80 ms crop", "off", "Loss in normalized Mel space", "on", "Decodes 16 kHz + bit-exact copy"],
      ],
    },
    wave: {
      title: "Baseline · Wave-U-Net 05b",
      shapeCaption: "Example shapes for a 4.0 s clip at 16 kHz (S = 64,000 samples, bottleneck S/16 = 4,000)",
      shapes: [
        ["Input stack [x, m_obs, m_val]", "[B, 3, 64,000]", "Direct 16 kHz waveform + binary masks"],
        ["Conv1d stem (k=7)", "[B, 16, 64,000]", "Non-causal initial embedding"],
        ["Encoder Stage 1 → Skip 1", "[B, 16→32, S/2]", "3× DilatedRes (1,3,9) + stride-2"],
        ["Encoder Stage 2 → Skip 2", "[B, 32→64, S/4]", "4 kHz rate · cached skip"],
        ["Encoder Stage 3 → Skip 3", "[B, 64→128, S/8]", "2 kHz rate · cached skip"],
        ["Encoder Stage 4 → Skip 4", "[B, 128→256, S/16]", "1 kHz rate · cached skip"],
        ["Dilated Bottleneck × 6", "[B, 256, 4,000]", "Depthwise k=7, dilations 1..243"],
        ["Decoder Stages 4 → 1", "[B, 256→16, S]", "ConvTranspose2× + Skip Cat + 1×1 Fuse"],
        ["Tanh + torch.where Output", "[B, 64,000]", "Bit-exact observed copy (obs_err=0.0)"],
      ],
      configs: [
        ["Trainable Params", "1,850,385 (1.85M)"],
        ["Training Split", "2,048 train / 600 val (05b)"],
        ["Compression Ratio", "16× (16 kHz → 1 kHz)"],
        ["Encoder/Decoder", "4 stages · dil (1, 3, 9)"],
        ["Bottleneck Context", "6× DWConv (1,3,9,27,81,243)"],
        ["Vocoder / Text", "None (direct waveform)"],
        ["Loss Objective", "CodecLoss + 5× Missing L1"],
        ["Inference Cost", "1 deterministic forward pass"],
      ],
      params: [
        { name: "Wave-U-Net (Ours)", val: "1.85M", pct: 12, kind: "trainable" },
        { name: "External Frozen", val: "0.0M", pct: 0, kind: "frozen" },
      ],
      diff: [
        ["Clean target y & Codec + 5× L1", "on", "Active (FFT 256/512/1024)", "off", "Absent at inference"],
        ["Encoder–Decoder 4× Skips", "on", "Active", "on", "Active (identical forward pass)"],
        ["Bit-exact torch.where copy", "on", "Active in forward()", "on", "Guaranteed obs_max_err = 0.0"],
        ["Dual Role in Method B", "off", "Trained standalone in 05b", "warn", "Reused frozen as Hybrid anchor"],
      ],
    },
    f5: {
      title: "Method B · F5-TTS Hybrid (337M Frozen + Wave-U-Net 05b)",
      shapeCaption: "Example shapes for a 4.0 s clip (16 kHz S = 64,000 ↔ 24 kHz S₂₄ = 96,000, T₂₄ ≈ 375 frames)",
      shapes: [
        ["Degraded 16 kHz x", "[B, 64,000]", "Observed audio only (anti-leakage checked)"],
        ["Resampled 24 kHz x₂₄", "[B, 96,000]", "Bandlimited FFT 16→24 kHz (err 3.3e-7)"],
        ["24 kHz Vocos Log-Mel", "[B, 375, 100]", "100 Mel bins · observed-only RMS = 0.1"],
        ["Conservative edit_mask", "[B, 375]", "bool · True = keep Mel, False = generate"],
        ["F5-TTS DiT + ConvNeXt", "[B, 375, 100]", "337.10M frozen · 16 Euler steps · CFG 2.0"],
        ["Vocos → 16 kHz cand", "[B, 64,000]", "Decode 24 kHz → undo RMS → 24→16 kHz"],
        ["Wave-U-Net 05b anchor", "[B, 64,000]", "1.85M trained 16 kHz phase-locked anchor"],
        ["In-Gap Cosine Blend", "[B, 64,000]", "α_max ∈ [0.21, 0.85] · 64-smp edge ramp"],
        ["Bit-Exact Output ŷ", "[B, 64,000]", "torch.where on observed (obs_max_err=0.0)"],
      ],
      configs: [
        ["F5-TTS Backbone", "337,096,804 (Frozen)"],
        ["Wave-U-Net Anchor", "1,850,385 (Project-trained)"],
        ["F5 Pretraining Corpus", "~100k h Emilia (External)"],
        ["ODE Sampling", "16 Euler steps · Sway −1.0"],
        ["CFG Guidance", "2.0 (text) · 0.0 (null)"],
        ["Max F5 Blend Weight", "α_max ≤ 0.85 (long interior)"],
        ["Burst Transition", "20 ms (320) → 100 ms (1600)"],
        ["Edge Ramp & Lag", "64 smp (4 ms) · lag ±16 smp"],
      ],
      params: [
        { name: "Wave-U-Net (Ours)", val: "1.85M", pct: 4, kind: "trainable" },
        { name: "F5-TTS (Frozen)", val: "337.1M", pct: 100, kind: "frozen" },
        { name: "Vocos (Frozen)", val: "13.5M", pct: 10, kind: "frozen" },
      ],
      diff: [
        ["F5-TTS Gradient Updates", "off", "None (external checkpoint)", "off", "Frozen read-only"],
        ["Wave-U-Net 05b Anchor", "on", "Trained in Phase 05b pilot", "on", "Frozen anchor at edges/micro-gaps"],
        ["Pure vs. Hybrid Selection", "warn", "Selected on 400 val clips", "on", "Fixed Hybrid pipeline on test"],
        ["Observed-Only RMS & Mask", "off", "N/A", "on", "verify_anti_leakage_signature"],
        ["Duration-Aware Cosine Blend", "off", "N/A", "on", "Short gaps→U-Net, long→F5 (≤0.85)"],
      ],
    },
  };

  /* ==========================================================================
     3. State & DOM Handles
     ========================================================================== */
  const root = document.getElementById("architecture-explorer");
  if (!root) return;

  const svg = document.getElementById("architecture-svg");
  const mobilePipe = document.getElementById("arch-mobile-pipeline");
  const inspector = document.getElementById("architecture-inspector");
  const contextEl = document.getElementById("architecture-context");
  const noteEl = document.getElementById("architecture-note");
  const wbContent = document.getElementById("arch-workbench-content");
  const traceBtn = document.getElementById("arch-trace-btn");
  const stepPill = document.getElementById("arch-step-pill");
  const canvasCol = document.getElementById("arch-canvas-col");
  const mobToggleBtn = document.getElementById("arch-mob-view-btn");
  const ns = "http://www.w3.org/2000/svg";

  const state = {
    model: "flow",
    phase: "train",
    selectedId: "dit",
    wbTab: "specs", // "specs" | "lab" | "diff"
    traceTimer: null,
    labT: 0.85,     // Mini-FlowSE OT-CFM interactive t slider
    labCfg: 1.5,    // Mini-FlowSE interactive CFG scale
    labBurstMs: 140, // Method B interactive burst duration slider (ms)
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    return el;
  }

  function activeDiagram() {
    return DIAGRAMS[`${state.model}-${state.phase}`];
  }

  /* ==========================================================================
     4. SVG & Mobile Vertical Pipeline Rendering
     ========================================================================== */
  function renderDiagram() {
    const diag = activeDiagram();
    const byId = new Map(diag.nodes.map((n) => [n.id, n]));
    if (!byId.has(state.selectedId)) {
      state.selectedId = diag.defaultNode || diag.nodes[0].id;
    }

    contextEl.innerHTML = diag.context;
    noteEl.innerHTML = diag.note;

    // Update phase button label for Method B (Provenance vs Training)
    const trainBtn = document.querySelector('#architecture-phases button[data-phase="train"]');
    if (trainBtn) {
      trainBtn.textContent = state.model === "f5" ? "Provenance & Selection" : "Training";
    }

    // Update segmented button active states
    document.querySelectorAll("#architecture-models button").forEach((b) => {
      const act = b.dataset.model === state.model;
      b.classList.toggle("active", act);
      b.setAttribute("aria-pressed", String(act));
    });
    document.querySelectorAll("#architecture-phases button").forEach((b) => {
      const act = b.dataset.phase === state.phase;
      b.classList.toggle("active", act);
      b.setAttribute("aria-pressed", String(act));
    });

    // Build crisp SVG
    svg.setAttribute("viewBox", diag.viewBox);
    svg.replaceChildren();

    const titleEl = svgEl("title", { id: "architecture-svg-title" });
    titleEl.textContent = `${MODEL_SPECS[state.model].title} — ${state.phase}`;
    const descEl = svgEl("desc", { id: "architecture-svg-desc" });
    descEl.textContent = "Interactive source-checked computation graph. Click any block to inspect tensor shapes, formulas, and source code.";
    svg.append(titleEl, descEl);

    // Arrowhead markers matching light-editorial semantic palette
    const defs = svgEl("defs");
    const markerColors = {
      data: "#64748b",
      text: "#4338ca",
      skip: "#0d9488",
      supervision: "#dc2626",
      control: "#d97706",
      loop: "#0d9488",
    };
    Object.entries(markerColors).forEach(([type, fill]) => {
      const marker = svgEl("marker", {
        id: `arch-arr-${type}`,
        viewBox: "0 0 10 10",
        refX: "8.5",
        refY: "5",
        markerWidth: "7",
        markerHeight: "7",
        orient: "auto",
      });
      marker.append(svgEl("path", { d: "M 0.5 1.2 L 9 5 L 0.5 8.8 Z", fill }));
      defs.append(marker);
    });
    svg.append(defs);

    // 1. Structural zones
    const zoneLayer = svgEl("g");
    (diag.zones || []).forEach((z) => {
      zoneLayer.append(svgEl("rect", {
        x: z.x, y: z.y, width: z.w, height: z.h, rx: 14,
        class: `arch-zone-rect ${z.cls || ""}`,
      }));
      const zt = svgEl("text", { x: z.x + 12, y: z.y + 17, class: `arch-zone-title ${z.cls || ""}` });
      zt.textContent = z.label;
      zoneLayer.append(zt);
    });
    svg.append(zoneLayer);

    // 2. Edges
    const edgeLayer = svgEl("g", { id: "arch-edge-layer" });
    const labelLayer = svgEl("g", { id: "arch-label-layer" });
    diag.edges.forEach((e, idx) => {
      const p = svgEl("path", {
        d: e.d,
        class: `arch-edge arch-edge-${e.type}`,
        "marker-end": `url(#arch-arr-${e.type})`,
        "data-from": e.from,
        "data-to": e.to,
        "data-edge-idx": idx,
      });
      const t = svgEl("title");
      const nFrom = byId.get(e.from);
      const nTo = byId.get(e.to);
      t.textContent = `${nFrom ? nFrom.title : e.from} → ${nTo ? nTo.title : e.to}${e.label ? ` (${e.label})` : ""}`;
      p.append(t);
      edgeLayer.append(p);

      if (e.label && typeof e.lx === "number") {
        const g = svgEl("g", { class: "arch-edge-label-g", "data-from": e.from, "data-to": e.to });
        const approxW = Math.max(34, e.label.length * 6.2 + 12);
        g.append(svgEl("rect", {
          x: e.lx - approxW / 2,
          y: e.ly - 9,
          width: approxW,
          height: 18,
          rx: 9,
          class: `arch-edge-pill-bg edge-${e.type}`,
        }));
        const tx = svgEl("text", {
          x: e.lx,
          y: e.ly + 3.2,
          class: `arch-edge-pill-text edge-${e.type}`,
        });
        tx.textContent = e.label;
        g.append(tx);
        labelLayer.append(g);
      }
    });
    svg.append(edgeLayer);

    // 3. Nodes
    const nodeLayer = svgEl("g", { id: "arch-node-layer" });
    diag.nodes.forEach((n, idx) => {
      const g = svgEl("g", {
        class: `arch-node kind-${n.kind}${n.id === state.selectedId ? " is-selected" : ""}`,
        tabindex: "0",
        role: "button",
        "aria-label": `${n.title}. ${n.sub}. Shape ${n.shape}. Select for details.`,
        "data-node": n.id,
      });

      g.append(svgEl("rect", {
        x: n.x, y: n.y, width: n.w, height: n.h, rx: 11,
        class: "arch-node-card",
      }));

      // Left vertical semantic bar
      g.append(svgEl("rect", {
        x: n.x + 1.5, y: n.y + 8, width: 4, height: n.h - 16, rx: 2,
        class: "arch-node-bar",
      }));

      // Step number badge top-right
      const stepNum = String(idx + 1);
      const badgeW = n.status === "frozen" ? 56 : 22;
      const badgeText = n.status === "frozen" ? "FROZEN" : stepNum;
      const badgeFill = n.status === "frozen" ? "#e2e8f0" : "#e6f5f3";
      const badgeStroke = n.status === "frozen" ? "#94a3b8" : "#99d5cc";
      const badgeTxtColor = n.status === "frozen" ? "#475569" : "#0b7268";
      g.append(svgEl("rect", {
        x: n.x + n.w - badgeW - 9,
        y: n.y + 8,
        width: badgeW,
        height: 16,
        class: "arch-node-badge-bg",
        fill: badgeFill,
        stroke: badgeStroke,
        "stroke-width": "0.8",
      }));
      const bt = svgEl("text", {
        x: n.x + n.w - badgeW / 2 - 9,
        y: n.y + 19,
        "text-anchor": "middle",
        class: "arch-node-badge-text",
        fill: badgeTxtColor,
      });
      bt.textContent = badgeText;
      g.append(bt);

      // Node title, subtitle, shape
      const titleT = svgEl("text", { x: n.x + 15, y: n.y + 23, class: "arch-node-title" });
      titleT.textContent = n.title;
      g.append(titleT);

      const subT = svgEl("text", { x: n.x + 15, y: n.y + 41, class: "arch-node-sub" });
      subT.textContent = n.sub;
      g.append(subT);

      const shapeT = svgEl("text", { x: n.x + 15, y: n.y + 58, class: "arch-node-shape" });
      shapeT.textContent = n.shape;
      g.append(shapeT);

      // Optional internal sub-chips (e.g., inside 6x FlowDiTBlock1d!)
      if (Array.isArray(n.subchips) && n.subchips.length) {
        const chipCount = n.subchips.length;
        const padX = 14;
        const gap = 6;
        const chipW = (n.w - padX * 2 - gap * (chipCount - 1)) / chipCount;
        const chipY = n.y + n.h - 42;
        n.subchips.forEach((lbl, ci) => {
          const cx = n.x + padX + ci * (chipW + gap);
          g.append(svgEl("rect", {
            x: cx, y: chipY, width: chipW, height: 28, rx: 6,
            class: "arch-subchip-bg",
          }));
          const ct = svgEl("text", {
            x: cx + chipW / 2, y: chipY + 17,
            class: "arch-subchip-text",
          });
          ct.textContent = lbl;
          g.append(ct);
        });
      }

      // Hover highlights connected edges
      g.addEventListener("pointerenter", () => applyHighlight(n.id, false));
      g.addEventListener("pointerleave", () => applyHighlight(state.selectedId, false));
      nodeLayer.append(g);
    });
    svg.append(nodeLayer);
    svg.append(labelLayer);

    // 4. Native Mobile Vertical Pipeline Stepper (for crisp zero-overflow mobile UX)
    renderMobilePipeline(diag);

    // 5. Inspect active node & update workbench
    selectNode(state.selectedId, { fromTrace: false });
    renderWorkbench();
  }

  function renderMobilePipeline(diag) {
    if (!mobilePipe) return;
    const grouped = [];
    const seen = new Map();
    diag.nodes.forEach((n, idx) => {
      const stg = n.stage || "Pipeline";
      if (!seen.has(stg)) {
        const bucket = { stage: stg, items: [] };
        seen.set(stg, bucket);
        grouped.push(bucket);
      }
      seen.get(stg).items.push({ node: n, idx });
    });

    mobilePipe.innerHTML = grouped
      .map((grp, gIdx) => {
        const cards = grp.items
          .map(({ node, idx }) => {
            const st = STATUS_META[node.status] || STATUS_META.ops;
            return `
              <button type="button" class="arch-mob-card kind-${node.kind}${node.id === state.selectedId ? " is-selected" : ""}" data-mob-node="${node.id}">
                <div class="arch-mob-card-top">
                  <span class="arch-mob-card-title">${idx + 1}. ${escapeHtml(node.title)}</span>
                  <span class="arch-pill ${st.cls}">${st.label}</span>
                </div>
                <span class="arch-mob-card-sub">${escapeHtml(node.sub)}</span>
                <span class="arch-mob-card-shape">${escapeHtml(node.shape)}</span>
              </button>
            `;
          })
          .join("");
        const arrow = gIdx < grouped.length - 1 ? '<div class="arch-mob-arrow" aria-hidden="true">↓</div>' : "";
        return `<div class="arch-mob-stage"><div class="arch-mob-group-label">${escapeHtml(grp.stage)}</div>${cards}</div>${arrow}`;
      })
      .join("");

    mobilePipe.querySelectorAll(".arch-mob-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopTrace();
        selectNode(btn.dataset.mobNode);
      });
    });
  }

  function applyHighlight(focusId, animateFlow) {
    const diag = activeDiagram();
    const connectedNodes = new Set([focusId]);
    svg.querySelectorAll(".arch-edge").forEach((edge) => {
      const isConn = edge.dataset.from === focusId || edge.dataset.to === focusId;
      edge.classList.toggle("is-active", isConn);
      edge.classList.toggle("is-dim", !isConn);
      edge.classList.toggle("is-flowing", isConn && (animateFlow || Boolean(state.traceTimer)));
      if (isConn) {
        connectedNodes.add(edge.dataset.from);
        connectedNodes.add(edge.dataset.to);
      }
    });
    svg.querySelectorAll(".arch-edge-label-g").forEach((lbl) => {
      const isConn = lbl.dataset.from === focusId || lbl.dataset.to === focusId;
      lbl.classList.toggle("is-dim", !isConn);
    });
    svg.querySelectorAll(".arch-node").forEach((node) => {
      node.classList.toggle("is-dim", !connectedNodes.has(node.dataset.node));
    });
    // Ensure step readout reflects selected node
    const idx = diag.nodes.findIndex((n) => n.id === state.selectedId);
    if (stepPill && idx >= 0) {
      stepPill.textContent = `Block ${idx + 1} / ${diag.nodes.length}`;
    }
  }

  function selectNode(nodeId, { fromTrace = false } = {}) {
    const diag = activeDiagram();
    const idx = diag.nodes.findIndex((n) => n.id === nodeId);
    const n = idx >= 0 ? diag.nodes[idx] : diag.nodes[0];
    if (!n) return;
    state.selectedId = n.id;

    svg.querySelectorAll(".arch-node").forEach((el) => {
      el.classList.toggle("is-selected", el.dataset.node === n.id);
    });
    if (mobilePipe) {
      mobilePipe.querySelectorAll(".arch-mob-card").forEach((el) => {
        el.classList.toggle("is-selected", el.dataset.mobNode === n.id);
      });
    }

    applyHighlight(n.id, fromTrace);

    const byId = new Map(diag.nodes.map((x) => [x.id, x]));
    const incoming = diag.edges.filter((e) => e.to === n.id).map((e) => byId.get(e.from)?.title).filter(Boolean);
    const outgoing = diag.edges.filter((e) => e.from === n.id).map((e) => byId.get(e.to)?.title).filter(Boolean);
    const st = STATUS_META[n.status] || STATUS_META.ops;
    const filePath = SRC[n.src] || "";
    const fileName = filePath ? filePath.split("/").pop() : "";
    const fileUrl = filePath ? `${REPO_ROOT}${filePath}${n.lines || ""}` : "";

    inspector.innerHTML = `
      <div class="arch-inspector-sticky">
        <div class="arch-insp-badges">
          <span class="arch-pill kind-${n.kind}">${KIND_LABELS[n.kind] || n.kind}</span>
          <span class="arch-pill ${st.cls}">${st.label}</span>
        </div>
        <h4 class="arch-insp-title">${escapeHtml(n.title)}</h4>
        <div class="arch-insp-shape-box">
          <span class="arch-insp-label">Tensor Contract</span>
          <span class="arch-insp-shape">${escapeHtml(n.shape)}</span>
        </div>
        ${n.formula ? `<div class="arch-insp-math">${escapeHtml(n.formula)}</div>` : ""}
        <p class="arch-insp-desc">${escapeHtml(n.desc)}</p>
        <div class="arch-insp-io">
          ${incoming.length ? `<div><strong>IN ←</strong> ${escapeHtml(incoming.join(" · "))}</div>` : ""}
          ${outgoing.length ? `<div><strong>OUT →</strong> ${escapeHtml(outgoing.join(" · "))}</div>` : ""}
        </div>
        <div class="arch-insp-foot">
          ${fileUrl ? `<a class="arch-insp-link" href="${fileUrl}" target="_blank" rel="noopener">${escapeHtml(fileName)} ↗</a>` : "<span></span>"}
          <div class="arch-step-nav">
            <button type="button" id="arch-prev-step" aria-label="Previous block">← Prev</button>
            <button type="button" id="arch-next-step" aria-label="Next block">Next →</button>
          </div>
        </div>
      </div>
    `;

    const prevBtn = document.getElementById("arch-prev-step");
    const nextBtn = document.getElementById("arch-next-step");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        stopTrace();
        const prevIdx = (idx - 1 + diag.nodes.length) % diag.nodes.length;
        selectNode(diag.nodes[prevIdx].id);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        stopTrace();
        const nextIdx = (idx + 1) % diag.nodes.length;
        selectNode(diag.nodes[nextIdx].id);
      });
    }
  }

  /* ==========================================================================
     5. Animated Guided Signal Trace ("▶ Trace Signal Flow")
     ========================================================================== */
  function stopTrace() {
    if (state.traceTimer) {
      clearInterval(state.traceTimer);
      state.traceTimer = null;
    }
    if (traceBtn) {
      traceBtn.classList.remove("is-playing");
      traceBtn.textContent = "▶ Trace Signal Flow";
    }
    applyHighlight(state.selectedId, false);
  }

  function toggleTrace() {
    if (state.traceTimer) {
      stopTrace();
      return;
    }
    const diag = activeDiagram();
    let idx = diag.nodes.findIndex((n) => n.id === state.selectedId);
    if (idx < 0 || idx === diag.nodes.length - 1) idx = 0;
    traceBtn.classList.add("is-playing");
    traceBtn.textContent = "❚❚ Pause Trace";
    selectNode(diag.nodes[idx].id, { fromTrace: true });

    state.traceTimer = setInterval(() => {
      const curDiag = activeDiagram();
      idx += 1;
      if (idx >= curDiag.nodes.length) {
        stopTrace();
        return;
      }
      selectNode(curDiag.nodes[idx].id, { fromTrace: true });
    }, 1750);
  }

  /* ==========================================================================
     6. Deep-Dive Interactive Sub-Workbench (Specs · Mechanism Lab · Diff)
     ========================================================================== */
  function renderWorkbench() {
    const spec = MODEL_SPECS[state.model];
    document.querySelectorAll("#arch-wb-tabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.wb === state.wbTab);
    });

    if (state.wbTab === "specs") {
      wbContent.innerHTML = `
        <div class="arch-spec-grid">
          <div class="arch-spec-card">
            <h4>Tensor Shapes Contract</h4>
            <p class="chart-caption" style="margin:0 0 10px;">${escapeHtml(spec.shapeCaption)}</p>
            <div class="mini-table-scroll">
              <table class="arch-shape-table">
                <thead><tr><th>Component</th><th>Shape</th><th>Role</th></tr></thead>
                <tbody>
                  ${spec.shapes.map(([c, sh, r]) => `<tr><td><strong>${escapeHtml(c)}</strong></td><td>${escapeHtml(sh)}</td><td>${escapeHtml(r)}</td></tr>`).join("")}
                </tbody>
              </table>
            </div>
          </div>
          <div class="arch-spec-card">
            <h4>Final Configuration &amp; Parameter Budget</h4>
            <div class="arch-cfg-list">
              ${spec.configs.map(([k, v]) => `<div class="arch-cfg-item"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("")}
            </div>
            <div class="arch-param-bars">
              ${spec.params.map((p) => `
                <div class="arch-param-row">
                  <span style="font-weight:650;color:var(--text-primary);">${escapeHtml(p.name)}</span>
                  <div class="arch-param-track"><div class="arch-param-fill ${p.kind}" style="width:${Math.max(p.pct, p.pct > 0 ? 4 : 0)}%"></div></div>
                  <span class="mono" style="text-align:right;font-weight:700;color:var(--text-secondary);">${escapeHtml(p.val)}</span>
                </div>
              `).join("")}
            </div>
          </div>
        </div>
      `;
      return;
    }

    if (state.wbTab === "diff") {
      wbContent.innerHTML = `
        <div class="arch-spec-card" style="padding:14px;">
          <h4>${escapeHtml(spec.title)} — Training vs. Inference Component Contract</h4>
          <p class="chart-caption" style="margin:0 0 10px;">Explicitly verifies which supervision paths are removed at test time to guarantee zero target leakage.</p>
          <div class="mini-table-scroll">
            <table class="arch-diff-table">
              <thead><tr><th>Component / Mechanism</th><th>Training / Selection</th><th>Held-Out Inference</th></tr></thead>
              <tbody>
                ${spec.diff.map(([comp, trCls, trTxt, infCls, infTxt]) => `
                  <tr>
                    <td><strong>${escapeHtml(comp)}</strong></td>
                    <td><span class="diff-badge ${trCls}">${escapeHtml(trTxt)}</span></td>
                    <td><span class="diff-badge ${infCls}">${escapeHtml(infTxt)}</span></td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      `;
      return;
    }

    // Tab 2: Interactive Mechanism Lab tailored to each model!
    if (state.model === "flow") {
      renderFlowLab();
    } else if (state.model === "wave") {
      renderWaveLab();
    } else {
      renderHybridBlendLab();
    }
  }

  /* --- Lab A: Mini-FlowSE OT-CFM Trajectory & FlowDiTBlock1d Anatomy --- */
  function renderFlowLab() {
    const cfgTable = {
      1.0: { wer: "0.3506", utmos: "2.578", lsd: "5.662", note: "Pure conditional branch (v_c)" },
      1.5: { wer: "0.3126", utmos: "2.584", lsd: "5.638", note: "Frozen test choice — best on 4/5 metrics" },
      2.0: { wer: "0.2900", utmos: "2.578", lsd: "5.673", note: "Lowest WER, slight spectral overshoot" },
    };
    wbContent.innerHTML = `
      <div class="arch-lab-grid">
        <div class="arch-lab-box">
          <h4>Interactive OT-CFM Flow State (<code>x_t</code> from Noise → Clean Mel)</h4>
          <div class="arch-slider-row">
            <label for="lab-t-slider">Flow Timestep <code>t</code>:</label>
            <input id="lab-t-slider" type="range" min="0" max="100" value="${Math.round(state.labT * 100)}">
            <span class="arch-slider-val" id="lab-t-val">t = ${state.labT.toFixed(2)}</span>
          </div>
          <svg id="lab-flow-svg" class="arch-lab-svg" viewBox="0 0 460 154" role="img" aria-label="OT-CFM flow state interpolation diagram"></svg>
          <div class="arch-preset-row">
            <span style="font-size:0.74rem;font-weight:700;color:var(--text-muted);align-self:center;">Validation CFG sweep:</span>
            ${[1.0, 1.5, 2.0].map((w) => `<button type="button" class="arch-mini-btn${state.labCfg === w ? " active" : ""}" data-cfg="${w}">CFG w = ${w.toFixed(1)}</button>`).join("")}
          </div>
          <div id="lab-cfg-readout" class="arch-insp-math"></div>
        </div>

        <div class="arch-lab-box">
          <h4>Inside <code>FlowDiTBlock1d</code> &amp; The 4 Anti-Collapse Pillars</h4>
          <svg class="arch-lab-svg" viewBox="0 0 440 120" role="img" aria-label="FlowDiTBlock1d internal structure">
            <defs>
              <marker id="lab-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 1 1 L 9 5 L 1 9 Z" fill="#0d9488"/>
              </marker>
            </defs>
            <rect x="10" y="14" width="420" height="94" rx="10" fill="#f0fdfa" stroke="#99d5cc" stroke-dasharray="5 3"/>
            <text x="220" y="30" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#0b7268">6× FlowDiTBlock1d · AdaLN-Zero (9×320 · Warm: 0.1 / 0.2 / 0.1)</text>
            <rect x="20" y="42" width="114" height="52" rx="8" fill="#ffffff" stroke="#0284c7" stroke-width="1.5"/>
            <text x="77" y="64" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="750" fill="#14243a">Self-Attention</text>
            <text x="77" y="80" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="#52657e">8 heads · g=0.1</text>
            <line x1="134" y1="68" x2="156" y2="68" stroke="#0d9488" stroke-width="2" marker-end="url(#lab-arr)"/>
            <rect x="160" y="42" width="124" height="52" rx="8" fill="#eef2ff" stroke="#4338ca" stroke-width="1.8"/>
            <text x="222" y="64" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="750" fill="#312e81">Cross-Attention</text>
            <text x="222" y="80" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="#4338ca">Q:Audio · K/V:Text</text>
            <line x1="284" y1="68" x2="306" y2="68" stroke="#0d9488" stroke-width="2" marker-end="url(#lab-arr)"/>
            <rect x="310" y="42" width="108" height="52" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.5"/>
            <text x="364" y="64" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="750" fill="#14243a">ConvFFN1d</text>
            <text x="364" y="80" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" fill="#52657e">320→896→320 k=5</text>
          </svg>
          <div class="arch-pillar-list">
            <div class="arch-pillar"><strong>1. Extra Time Mask (70%)</strong><span>Zeroes 100–250 ms spans so WavLM/Mel cannot bypass text.</span></div>
            <div class="arch-pillar"><strong>2. 4× Gap Loss Weight</strong><span>Focuses Mel L1 + 0.5·MSE inside erased words.</span></div>
            <div class="arch-pillar"><strong>3. Aux CTC (λ = 0.25)</strong><span>Monotonic phoneme alignment (2.381 → 0.062).</span></div>
            <div class="arch-pillar"><strong>4. 20% Drop + CFG 1.5</strong><span>Warm g_ca=0.2 + guided velocity cuts extreme WER −22.4 pp.</span></div>
          </div>
        </div>
      </div>
    `;

    const drawFlowSvg = () => {
      const t = state.labT;
      const w = state.labCfg;
      const svgLab = document.getElementById("lab-flow-svg");
      const readout = document.getElementById("lab-cfg-readout");
      const tVal = document.getElementById("lab-t-val");
      if (tVal) tVal.textContent = `t = ${t.toFixed(2)}`;
      const cInfo = cfgTable[w];
      if (readout && cInfo) {
        readout.textContent = `CFG w=${w.toFixed(1)} (val extreme, 150 clips): WER ${cInfo.wer} · UTMOS ${cInfo.utmos} · LSD ${cInfo.lsd} dB — ${cInfo.note}`;
      }
      if (!svgLab) return;

      // Deterministic pseudo-noise, unconditional (null) smooth floor, conditional (w=1.0), and CFG-guided curve
      const ptsClean = [];
      const ptsUncond = [];
      const ptsCur = [];
      const N = 48;
      // Guided endpoint inside gap follows CFG extrapolation: u + w*(c - u)
      // w=1.0 stays over-smoothed (0.52), w=1.5 locks onto clean target (1.00), w=2.0 sharpens past peak (1.42)
      const cfgGain = w <= 1.0 ? 0.52 : w >= 2.0 ? 1.42 : 1.0;
      for (let i = 0; i < N; i++) {
        const u = i / (N - 1);
        const x = 22 + u * 416;
        const inGap = u >= 0.31 && u <= 0.69;
        const cleanVal = 0.50 + 0.24 * Math.sin(u * Math.PI * 4.2) + 0.14 * Math.cos(u * Math.PI * 9.5);
        const uncondVal = 0.50 + 0.07 * Math.sin(u * Math.PI * 4.2);
        const noiseVal = 0.50 + 0.34 * Math.sin(i * 12.9898) * Math.cos(i * 78.233);
        const guidedEndpoint = Math.max(0.06, Math.min(0.95, uncondVal + cfgGain * (cleanVal - uncondVal)));
        const curVal = inGap ? (1 - t) * noiseVal + t * guidedEndpoint : cleanVal;
        const yClean = 124 - cleanVal * 82;
        const yUncond = 124 - uncondVal * 82;
        const yCur = 124 - curVal * 82;
        ptsClean.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${yClean.toFixed(1)}`);
        if (inGap) {
          ptsUncond.push(`${ptsUncond.length === 0 ? "M" : "L"} ${x.toFixed(1)} ${yUncond.toFixed(1)}`);
        }
        ptsCur.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${yCur.toFixed(1)}`);
      }
      const gapX0 = 22 + 0.31 * 416;
      const gapW = 0.38 * 416;
      const stepNum = Math.round(t * 10);
      const strokeColor = w === 1.0 ? "#2563eb" : w === 2.0 ? "#d97706" : "#0d9488";
      const cfgHint =
        w === 1.0
          ? "w=1.0 unguided: damped phonetic peaks (higher WER 0.3506)"
          : w === 2.0
            ? "w=2.0 strong: sharpens peaks with mild overshoot (lower WER, higher LSD)"
            : "w=1.5 frozen: tracks clean target closely (best 4/5 metrics)";

      svgLab.innerHTML = `
        <rect x="${gapX0.toFixed(1)}" y="20" width="${gapW.toFixed(1)}" height="110" fill="#fef3c7" opacity="0.68"/>
        <line x1="${gapX0.toFixed(1)}" y1="20" x2="${gapX0.toFixed(1)}" y2="130" stroke="#d97706" stroke-dasharray="4 3"/>
        <line x1="${(gapX0 + gapW).toFixed(1)}" y1="20" x2="${(gapX0 + gapW).toFixed(1)}" y2="130" stroke="#d97706" stroke-dasharray="4 3"/>
        <text x="${(gapX0 + gapW / 2).toFixed(1)}" y="33" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9" font-weight="700" fill="#b45309">GAP · STEP ${stepNum}/10 · CFG w=${w.toFixed(1)}</text>
        <path d="${ptsUncond.join(" ")}" fill="none" stroke="#cbd5e1" stroke-width="1.4" stroke-dasharray="2 3"/>
        <path d="${ptsClean.join(" ")}" fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 3"/>
        <path d="${ptsCur.join(" ")}" fill="none" stroke="${strokeColor}" stroke-width="2.6" stroke-linecap="round"/>
        <text x="22" y="146" font-family="JetBrains Mono, monospace" font-size="8.9" fill="#52657e">${cfgHint}</text>
      `;
    };

    document.getElementById("lab-t-slider").addEventListener("input", (ev) => {
      state.labT = Number(ev.target.value) / 100;
      drawFlowSvg();
    });
    wbContent.querySelectorAll("button[data-cfg]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labCfg = Number(btn.dataset.cfg);
        wbContent.querySelectorAll("button[data-cfg]").forEach((b) => b.classList.toggle("active", b === btn));
        drawFlowSvg();
      });
    });
    drawFlowSvg();
  }

  /* --- Lab B: Wave-U-Net Compression & Receptive Field Ladder --- */
  function renderWaveLab() {
    const stages = [
      { lvl: "Input Stem", rate: "16.0 kHz", ch: "3 → 16", stride: "1×", w: 100, color: "#0284c7" },
      { lvl: "Stage 1",    rate: "8.0 kHz",  ch: "16 → 32", stride: "2×", w: 82,  color: "#0d9488" },
      { lvl: "Stage 2",    rate: "4.0 kHz",  ch: "32 → 64", stride: "4×", w: 66,  color: "#0d9488" },
      { lvl: "Stage 3",    rate: "2.0 kHz",  ch: "64 → 128", stride: "8×", w: 50, color: "#0d9488" },
      { lvl: "Bottleneck", rate: "1.0 kHz",  ch: "256 ch · dil 1..243", stride: "16×", w: 36, color: "#d97706" },
    ];
    wbContent.innerHTML = `
      <div class="arch-lab-grid">
        <div class="arch-lab-box">
          <h4>Low-Compression Rate Ladder (Why Phase Survives)</h4>
          <p class="chart-caption" style="margin:0;">Unlike the rejected 320× pilot, preserving a <strong>1 kHz bottleneck</strong> (16× total) plus 4 skip connections retains fine pitch harmonics.</p>
          <div style="display:flex;flex-direction:column;gap:8px;">
            ${stages.map((s) => `
              <div style="display:grid;grid-template-columns:86px 1fr 78px;gap:8px;align-items:center;font-size:0.76rem;">
                <strong style="color:var(--text-primary);">${s.lvl}</strong>
                <div style="background:var(--bg-surface);border:1px solid var(--border);border-radius:6px;padding:4px 8px;">
                  <div style="height:10px;width:${s.w}%;border-radius:4px;background:${s.color};margin-bottom:3px;"></div>
                  <span class="mono" style="font-size:0.7rem;color:var(--text-secondary);">${s.ch}</span>
                </div>
                <span class="mono" style="text-align:right;font-weight:700;color:var(--text-primary);">${s.rate}</span>
              </div>
            `).join("")}
          </div>
        </div>
        <div class="arch-lab-box">
          <h4>Supervised Objective &amp; Dual Role in Benchmark</h4>
          <div class="arch-insp-math">L = L_codec(FFT 256, 512, 1024) + 5.0 · L1_missing</div>
          <div class="arch-pillar-list">
            <div class="arch-pillar"><strong>Strong Phase Fidelity</strong><span>Mild SI-SDR 13.76 dB &amp; Extreme 3.82 dB (beats all Mel-vocoder models).</span></div>
            <div class="arch-pillar"><strong>Acoustic Ceiling</strong><span>Without text, Extreme WER climbs to 0.4970 — cannot invent missing words.</span></div>
            <div class="arch-pillar"><strong>No Vocoder Lag</strong><span>Direct 16 kHz waveform prediction with zero group-delay misalignment.</span></div>
            <div class="arch-pillar"><strong>Method B Stabilizer</strong><span>Reused frozen to anchor micro-gaps (≤20 ms) and 4 ms cosine boundaries.</span></div>
          </div>
        </div>
      </div>
    `;
  }

  /* --- Lab C: Method B Interactive Duration-Aware Hybrid Cosine Blending Simulator --- */
  function renderHybridBlendLab() {
    wbContent.innerHTML = `
      <div class="arch-lab-grid">
        <div class="arch-lab-box">
          <h4>Interactive Hybrid Blend Simulator (<code>pretrained_restoration.py:318–338</code>)</h4>
          <div class="arch-slider-row">
            <label for="lab-burst-slider">Erased Burst Duration:</label>
            <input id="lab-burst-slider" type="range" min="15" max="280" step="5" value="${state.labBurstMs}">
            <span class="arch-slider-val" id="lab-burst-val">${state.labBurstMs} ms</span>
          </div>
          <div class="arch-preset-row">
            <button type="button" class="arch-mini-btn${state.labBurstMs === 50 ? " active" : ""}" data-burst="50">Mild burst (50 ms)</button>
            <button type="button" class="arch-mini-btn${state.labBurstMs === 120 ? " active" : ""}" data-burst="120">Medium burst (120 ms)</button>
            <button type="button" class="arch-mini-btn${state.labBurstMs === 240 ? " active" : ""}" data-burst="240">Extreme burst (240 ms)</button>
          </div>
          <svg id="lab-blend-svg" class="arch-lab-svg" viewBox="0 0 460 168" role="img" aria-label="Duration-aware cosine blending weights across an erased gap"></svg>
        </div>

        <div class="arch-lab-box">
          <h4>Live Blending Readout &amp; Design Rationale</h4>
          <div id="lab-blend-math" class="arch-insp-math"></div>
          <div class="arch-pillar-list">
            <div class="arch-pillar"><strong>Short Micro-Gaps (≤ 20 ms)</strong><span><code>duration_ratio = 0</code> → Wave-U-Net carries 78.75%+ of the signal to preserve exact pitch &amp; phase.</span></div>
            <div class="arch-pillar"><strong>Long Semantic Gaps (≥ 100 ms)</strong><span><code>duration_ratio = 1</code> → F5-TTS reaches 85% weight in the interior to synthesize erased words.</span></div>
            <div class="arch-pillar"><strong>64-Sample Edge Ramps (4 ms)</strong><span>Raised-cosine window tapers F5 weight to 0% right at gap edges — zero step clicks.</span></div>
            <div class="arch-pillar"><strong>Outside the Gap (m = 1)</strong><span>100% original degraded waveform copied bit-exactly (<code>obs_max_err = 0.0</code>).</span></div>
          </div>
        </div>
      </div>
    `;

    const drawBlendSvg = () => {
      const ms = state.labBurstMs;
      const L = Math.round(ms * 16); // 16 samples per ms @ 16 kHz
      const shortSmp = 320;
      const longSmp = 1600;
      const maxW = 0.85;
      const edgeRamp = 64;
      const durRatio = Math.min(1, Math.max(0, (L - shortSmp) / (longSmp - shortSmp)));
      const alphaMax = (0.25 + 0.75 * durRatio) * maxW;
      const rampDenom = Math.max(1, Math.min(edgeRamp, Math.max(1, Math.floor(L / 2))));

      const valEl = document.getElementById("lab-burst-val");
      if (valEl) valEl.textContent = `${ms} ms`;

      const mathEl = document.getElementById("lab-blend-math");
      if (mathEl) {
        mathEl.textContent =
          `L = ${L} smp (${ms} ms) · duration_ratio = ${durRatio.toFixed(2)} · ` +
          `Peak F5 weight α_max = ${(alphaMax * 100).toFixed(1)}% · ` +
          `Wave-U-Net interior ≥ ${((1 - alphaMax) * 100).toFixed(1)}%`;
      }

      const svgBlend = document.getElementById("lab-blend-svg");
      if (!svgBlend) return;

      const padL = 44, padR = 18, padT = 18, plotW = 398, plotH = 108;
      const gapStartFrac = 0.14;
      const gapEndFrac = 0.86;
      const gx0 = padL + gapStartFrac * plotW;
      const gx1 = padL + gapEndFrac * plotW;
      const yOf = (w) => padT + plotH * (1 - w);

      const f5Pts = [];
      const unetPts = [];
      const samplesPlot = 80;
      for (let i = 0; i <= samplesPlot; i++) {
        const frac = i / samplesPlot;
        const pos = frac * (L - 1);
        const distEdge = Math.min(pos, (L - 1) - pos);
        const normDist = Math.min(1, Math.max(0, distEdge / rampDenom));
        const win = 0.5 * (1 - Math.cos(Math.PI * normDist));
        const alpha = alphaMax * win;
        const x = gx0 + frac * (gx1 - gx0);
        f5Pts.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${yOf(alpha).toFixed(1)}`);
        unetPts.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${yOf(1 - alpha).toFixed(1)}`);
      }
      const f5Area = `${f5Pts.join(" ")} L ${gx1.toFixed(1)} ${yOf(0).toFixed(1)} L ${gx0.toFixed(1)} ${yOf(0).toFixed(1)} Z`;

      svgBlend.innerHTML = `
        <rect x="${padL}" y="${padT}" width="${(gx0 - padL).toFixed(1)}" height="${plotH}" fill="#ecfdf5"/>
        <rect x="${gx1.toFixed(1)}" y="${padT}" width="${(padL + plotW - gx1).toFixed(1)}" height="${plotH}" fill="#ecfdf5"/>
        <rect x="${gx0.toFixed(1)}" y="${padT}" width="${(gx1 - gx0).toFixed(1)}" height="${plotH}" fill="#f8fafc"/>
        ${[0, 0.5, 0.85, 1.0].map((v) => `
          <line x1="${padL}" y1="${yOf(v).toFixed(1)}" x2="${padL + plotW}" y2="${yOf(v).toFixed(1)}" stroke="#e2e8f0" stroke-width="1" ${v === 0.85 ? 'stroke-dasharray="4 3"' : ""}/>
          <text x="${padL - 6}" y="${(yOf(v) + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="9" fill="#64748b">${Math.round(v * 100)}%</text>
        `).join("")}
        <path d="${f5Area}" fill="#0d9488" opacity="0.16"/>
        <path d="${f5Pts.join(" ")}" fill="none" stroke="#0d9488" stroke-width="2.5"/>
        <path d="${unetPts.join(" ")}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="5 3"/>
        <line x1="${gx0.toFixed(1)}" y1="${padT}" x2="${gx0.toFixed(1)}" y2="${padT + plotH}" stroke="#059669" stroke-width="1.5"/>
        <line x1="${gx1.toFixed(1)}" y1="${padT}" x2="${gx1.toFixed(1)}" y2="${padT + plotH}" stroke="#059669" stroke-width="1.5"/>
        <text x="${(padL + (gx0 - padL) / 2).toFixed(1)}" y="${padT + 14}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700" fill="#047857">OBS</text>
        <text x="${(gx1 + (padL + plotW - gx1) / 2).toFixed(1)}" y="${padT + 14}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="700" fill="#047857">OBS</text>
        <text x="${((gx0 + gx1) / 2).toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="#334155">Missing Burst (${ms} ms · ${L} samples)</text>
        <circle cx="52" cy="156" r="4" fill="#0d9488"/><text x="61" y="159" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#1e293b">F5-TTS weight α(p)</text>
        <circle cx="192" cy="156" r="4" fill="#2563eb"/><text x="201" y="159" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#1e293b">Wave-U-Net weight 1−α(p)</text>
        <circle cx="352" cy="156" r="4" fill="#059669"/><text x="361" y="159" font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#1e293b">100% Observed</text>
      `;
    };

    document.getElementById("lab-burst-slider").addEventListener("input", (ev) => {
      state.labBurstMs = Number(ev.target.value);
      wbContent.querySelectorAll("button[data-burst]").forEach((b) => b.classList.toggle("active", Number(b.dataset.burst) === state.labBurstMs));
      drawBlendSvg();
    });
    wbContent.querySelectorAll("button[data-burst]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.labBurstMs = Number(btn.dataset.burst);
        document.getElementById("lab-burst-slider").value = String(state.labBurstMs);
        wbContent.querySelectorAll("button[data-burst]").forEach((b) => b.classList.toggle("active", b === btn));
        drawBlendSvg();
      });
    });
    drawBlendSvg();
  }

  /* ==========================================================================
     7. Event Wiring & Init
     ========================================================================== */
  document.getElementById("architecture-models").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-model]");
    if (!btn) return;
    stopTrace();
    state.model = btn.dataset.model;
    state.selectedId = "";
    renderDiagram();
  });

  document.getElementById("architecture-phases").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-phase]");
    if (!btn) return;
    stopTrace();
    state.phase = btn.dataset.phase;
    state.selectedId = "";
    renderDiagram();
  });

  if (traceBtn) {
    traceBtn.addEventListener("click", toggleTrace);
  }

  svg.addEventListener("click", (ev) => {
    const node = ev.target.closest(".arch-node");
    if (!node) return;
    stopTrace();
    selectNode(node.dataset.node);
  });

  svg.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const node = ev.target.closest(".arch-node");
    if (!node) return;
    ev.preventDefault();
    stopTrace();
    selectNode(node.dataset.node);
  });

  document.getElementById("arch-wb-tabs").addEventListener("click", (ev) => {
    const btn = ev.target.closest("button[data-wb]");
    if (!btn) return;
    state.wbTab = btn.dataset.wb;
    renderWorkbench();
  });

  if (mobToggleBtn && canvasCol) {
    mobToggleBtn.addEventListener("click", () => {
      const showingSvg = canvasCol.classList.toggle("show-svg-mobile");
      mobToggleBtn.textContent = showingSvg ? "Switch to Mobile Stepper" : "Pan Full 2D SVG Graph";
    });
  }

  // Optional quick-jump buttons from the 3 model summary cards below
  document.querySelectorAll("[data-jump-arch]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopTrace();
      state.model = btn.dataset.jumpArch;
      state.phase = btn.dataset.jumpPhase || "infer";
      state.selectedId = "";
      renderDiagram();
      root.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  renderDiagram();
})();
