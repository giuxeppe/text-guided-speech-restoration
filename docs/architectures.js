/* Source-checked diagrams for the frozen project configuration. No model executes here. */
(() => {
  'use strict';
  const ROOT = 'https://github.com/giuxeppe/text-guided-speech-restoration/blob/main/';
  const FILE = {
    wave: 'src/speech_restore/models/waveform_restoration.py',
    loss: 'src/speech_restore/losses/waveform_restoration.py',
    flow: 'src/speech_restore/models/mini_flowse.py',
    f5: 'src/speech_restore/models/pretrained_restoration.py',
    f5run: 'notebooks/kaggle_09_method_b_f5tts_inpainting_16k.ipynb',
    wavecfg: 'configs/inpainting/ablation_0_wave_unet.json',
    flowcfg: 'configs/inpainting/ablation_3_flowse16k_text_ctc_cfg.json',
    history: 'RESEARCH_PIPELINE.md'
  };
  const N = (id, col, row, title, sub, kind, description, shape, source) =>
    ({id, x: 30 + 380 * col, y: 38 + 125 * row, title, sub, kind, description, shape, source: FILE[source]});
  const E = (from, to, label = '', type = 'data') => ({from, to, label, type});

  const diagrams = {
    'wave-train': {
      context: 'Wave-U-Net 05b · supervised waveform-domain training on the speaker-disjoint pilot. No transcript or vocoder enters this network.',
      note: 'The waveform loss uses the codec objective plus 5× missing-sample L1; observed L1 is logged, while observed waveform samples are copied exactly by the forward pass. The 05b checkpoint was trained earlier and reused in the final benchmark.',
      nodes: [
        N('clean',0,0,'Clean target y','supervision only','target','Reference waveform is used to calculate the loss during training; the predictor never receives it as an input.','[B, S] · 16 kHz','loss'),
        N('degraded',1,0,'Degraded x + masks','observed / valid','audio','The three input channels are degraded audio, observed-sample mask and valid-sample mask. Padded samples are excluded.','[B, 3, S]','wave'),
        N('input',1,1,'Conv1d stem','3 → 16 · kernel 7','model','A non-causal convolution embeds the three waveform channels. Input is padded to a multiple of 16.','[B, 16, S]','wave'),
        N('encoder',1,2,'Four encoder stages','dilations 1, 3, 9','model','Each stage refines features with three dilated residual units and then halves the time resolution with stride-2 Conv1d. Pre-downsample features are saved as skip tensors.','16 → 32 → 64 → 128 → 256 channels','wave'),
        N('context',1,3,'Dilated bottleneck','1, 3, 9, 27, 81, 243','model','Six depthwise dilated residual units provide long non-causal context at 1/16 temporal resolution.','[B, 256, S/16] (padded)','wave'),
        N('decoder',1,4,'Four decoder stages','upsample + skip concat','model','ConvTranspose1d doubles temporal resolution; the matching encoder skip is concatenated, fused with 1×1 convolution and refined.','256 → 128 → 64 → 32 → 16 channels','wave'),
        N('output',1,5,'Tanh → sample copy','predicted and restored','output','The 1-channel kernel-7 head predicts missing waveform samples. torch.where keeps the degraded input exactly on observed and valid samples.','[B, S]','wave'),
        N('loss',2,5,'Supervised objective','codec + 5× gap L1','loss','The loss compares restored waveform with clean target using waveform and multiresolution spectral terms, plus missing-region L1.','scalar','loss')
      ],
      edges: [E('degraded','input'),E('input','encoder'),E('encoder','context'),E('context','decoder'),E('encoder','decoder','skip','skip'),E('decoder','output'),E('degraded','output','observed copy','skip'),E('output','loss'),E('clean','loss','target','supervision')]
    },
    'wave-infer': {
      context: 'Wave-U-Net 05b · one deterministic forward pass at 16 kHz. The same trained network also supplies an acoustic anchor to the F5 hybrid.',
      note: 'The clean reference and the waveform training objective are absent during inference. A skip is passed from each encoder stage to the corresponding decoder stage; bit-exact preservation occurs after the prediction head.',
      nodes: [
        N('degraded',1,0,'Degraded x + masks','16 kHz · audio only','audio','Input consists of the damaged waveform, observed-sample mask and valid-sample mask. No text is consumed.','[B, 3, S]','wave'),
        N('stem',1,1,'Conv1d stem','3 → 16','model','Non-causal kernel-7 convolution; pad length to a multiple of 16.','[B, 16, S]','wave'),
        N('enc',1,2,'Encoder × 4','stride 2 each','model','Four 2× downsampling stages with local dilated residual refinement; features before downsampling become skips.','[B, 256, S/16] at exit','wave'),
        N('ctx',1,3,'Context × 6','depthwise dilations','model','Long-range residual context at the bottleneck with dilation 1 through 243.','[B, 256, S/16]','wave'),
        N('dec',1,4,'Decoder × 4','transposed conv + skips','model','Each upsampling block concatenates the matching encoder feature and fuses it before refinement.','[B, 16, S] at exit','wave'),
        N('wave',1,5,'Tanh head','predicted waveform','output','A kernel-7 Conv1d and tanh yield one predicted channel, cropped to original length.','[B, S]','wave'),
        N('copy',2,5,'Exact sample selection','observed x / missing ŷ','output','torch.where selects original degraded samples where observed and prediction where missing; invalid padding is zeroed.','[B, S] restored','wave')
      ],
      edges: [E('degraded','stem'),E('stem','enc'),E('enc','ctx'),E('ctx','dec'),E('enc','dec','4 skips','skip'),E('dec','wave'),E('wave','copy'),E('degraded','copy','observed','skip')]
    },
    'flow-train': {
      context: 'Method A Full · x₁-residual OT-CFM training, final ablation_3 config. Trainable DiT and text encoder; WavLM and 16 kHz HiFi-GAN are frozen.',
      note: 'Important: the 289-channel concatenation contains no text embedding. Phonemes enter as keys and values of cross-attention in six FlowDiT blocks. The clean Mel is used only to construct xₜ and calculate the training loss. The CTC head is training-only.',
      nodes: [
        N('clean',0,0,'Clean waveform y','training target','target','The clean 16 kHz waveform provides the target Mel. It is never supplied to the inference predictor.','[B, S]','flow'),
        N('degraded',1,0,'Degraded x + mask','16 kHz observations','audio','The damaged waveform and observed/valid masks form the acoustic conditioning. Additional contiguous audio time masks are applied with 70% probability during training.','[B, S] + [B, S] masks','flowcfg'),
        N('text',2,0,'Transcript','phoneme input','text','G2P converts text to phoneme IDs. Training drops text on 20% of examples to enable classifier-free guidance.','[B, L] IDs','flow'),
        N('targetmel',0,1,'Target log-Mel','80 bins · hop 256','target','HiFi-GAN-compatible Slaney log-Mel of clean audio, normalized with the final configuration statistics.','[B, 80, T]','flow'),
        N('acoustic',1,1,'Masked Mel + WavLM','frozen SSL features','audio','Conditioning waveform is zeroed in extra masked spans before both Mel and WavLM extraction. WavLM hidden states use a learnable weighted sum, LayerNorm 768, projection 768→128 and interpolation to Mel frames. Missing frames receive learned mask tokens.','Mel [B,80,T] · SSL [B,128,T]','flow'),
        N('phonemes',2,1,'Phoneme encoder','embedding 320 · 2 layers','text','Phoneme and position embeddings pass through two Transformer encoder layers (8 heads). This sequence supplies K/V to audio cross-attention.','[B,L,320]','flow'),
        N('noise',0,2,'Sample x₀ and t','Gaussian · uniform time','control','x₀ is Gaussian noise; t is sampled uniformly in (0,1). The path xₜ=[1−(1−σmin)t]x₀+tMclean is built in normalized Mel space.','x₀ [B,80,T] · t [B]','flow'),
        N('concat',1,2,'Acoustic concat','80 + 80 + 1 + 128 = 289','model','The channels are [xₜ, masked degraded Mel, frame observation mask, masked SSL]. A kernel-3 Conv1d stem maps 289→320. Text is separate.','[B,289,T] → [B,320,T]','flow'),
        N('dit',1,3,'FlowDiTBlock1d × 6','AdaLN · self/cross-attn','model','Each block has time-conditioned AdaLN-Zero, 8-head audio self-attention, audio-query/text-key-value cross-attention and depthwise ConvFFN 320→896→320.','[B,T,320]','flow'),
        N('ctc',2,3,'Auxiliary CTC','phoneme alignment','loss','The training-only linear head projects normalized DiT hidden states to phoneme logits. CTC uses non-dropped transcripts and contributes weight 0.25.','[B,T,|V|]','flow'),
        N('pred',1,4,'Predict clean Mel','observed Mel skip + Δθ','output','The final LayerNorm and Linear 320→80 output a residual Δθ. Prediction is m·Mdegraded + Δθ; this is a soft Mel anchor, not hard waveform preservation.','[B,80,T]','flow'),
        N('loss',1,5,'Weighted x₁ loss + CTC','L1 + 0.5 MSE; gap ×4','loss','Frame loss compares predicted x₁ with clean Mel, weighting missing/extra-masked frames 4×. Add 0.25·CTC on eligible transcripts.','scalar','flow')
      ],
      edges: [E('clean','targetmel'),E('degraded','acoustic'),E('text','phonemes'),E('text','ctc','CTC targets','supervision'),E('targetmel','noise','xₜ path','supervision'),E('noise','concat','xₜ'),E('acoustic','concat'),E('concat','dit'),E('phonemes','dit','K/V','text'),E('dit','ctc','hidden'),E('dit','pred'),E('acoustic','pred','observed Mel','skip'),E('pred','loss'),E('targetmel','loss','target','supervision'),E('ctc','loss','0.25','supervision')]
    },
    'flow-infer': {
      context: 'Method A Full · 10 midpoint ODE intervals, 20 velocity evaluations, with conditional and null phonemes processed as one 2B batch when CFG is active.',
      note: 'The clean waveform, target Mel and CTC head are absent. CFG = 1.5 uses vᵤ + 1.5(v꜀−vᵤ); for null mode the evaluator supplies null text. Generated Mel is decoded with frozen HiFi-GAN (symmetric 80 ms padding crop), then original observed samples are selected exactly.',
      nodes: [
        N('degraded',0,0,'Degraded waveform x','16 kHz','audio','Only degraded audio enters acoustic feature extractors and the final recomposition.','[B,S]','flow'),
        N('mask',1,0,'Observed mask m','sample → Mel frames','control','The sample mask is projected to valid Mel frames and identifies the observed acoustic context.','[B,S] → [B,T]','flow'),
        N('text',2,0,'Conditioning text','oracle / ASR / null / shuffled','text','G2P creates phoneme IDs for the selected evaluation mode. The same checkpoint serves all four modes.','[B,L]','flow'),
        N('features',0,1,'Log-Mel + WavLM','80 + 128 features','audio','Extract normalized 80-bin log-Mel and frozen WavLM from degraded audio; replace missing-frame conditioning with learned tokens.','[B,80,T] + [B,128,T]','flow'),
        N('noise',1,1,'Initial x₀ ∼ N(0,I)','normalized Mel state','control','The 80-bin generative state starts as Gaussian noise. Sampling uses 10 intervals of a uniform t schedule (sway=0).','[B,80,T]','flow'),
        N('phonemes',2,1,'Encoded phonemes','conditional + null','text','The two-layer phoneme Transformer encodes conditional tokens and a [BOS,NULL,EOS] branch for CFG. Text is not part of the acoustic channel concatenation.','[B,L,320]','flow'),
        N('concat',0,2,'289-channel stem','xₜ, Mel, m, WavLM','model','At each ODE evaluation, concatenate generative state and acoustic conditions, then project 289→320 channels.','[B,289,T]','flow'),
        N('dit',1,2,'Six FlowDiT blocks','text cross-attention','model','Self-attention over audio frames; text K/V cross-attention; time-conditioned AdaLN. Final head predicts a residual clean Mel estimate.','[B,80,T] x₁ estimate','flow'),
        N('cfg',2,2,'Velocity + CFG','conditional / null','control','Convert x₁ estimate to velocity using the OT-CFM path denominator, then combine conditional and unconditional velocities with scale 1.5.','[B,80,T] velocity','flow'),
        N('ode',1,3,'Midpoint ODE update','10 steps · 2 evaluations/step','control','Evaluate at t and the midpoint, update xₜ with midpoint velocity, and repeat until t=1. The conditional/unconditional passes are batched together.','[B,80,T] → generated Mel','flow'),
        N('vocoder',1,4,'Frozen HiFi-GAN 16 kHz','denormalize → decode','model','Denormalize and decode generated log-Mel; crop SpeechBrain inference padding symmetrically and restore target length.','[B,S] candidate','flow'),
        N('copy',1,5,'Exact waveform copy','observed x + missing candidate','output','Boundary processing operates within gaps; the final torch.where selects original observed samples bit-exactly.','[B,S] restored','flow')
      ],
      edges: [E('degraded','features'),E('mask','features'),E('mask','concat'),E('text','phonemes'),E('noise','concat'),E('features','concat'),E('concat','dit'),E('phonemes','dit','K/V','text'),E('dit','cfg'),E('phonemes','cfg','null / cond','text'),E('cfg','ode'),E('ode','dit','repeat','loop'),E('ode','vocoder','t=1'),E('vocoder','copy'),E('degraded','copy','observed','skip'),E('mask','copy','select','control')]
    },
    'f5-train': {
      context: 'Method B provenance · the 337M F5-TTS model and Vocos arrive as pretrained frozen checkpoints. This project did not train or fine-tune F5-TTS.',
      note: 'The two source paths are independent: the earlier project Wave-U-Net pilot yields the acoustic checkpoint, while external F5-TTS pretraining yields the generative checkpoint. Pure and Hybrid were compared on validation; the fixed hybrid was selected before the held-out test.',
      nodes: [
        N('pilot',0,0,'Speaker-disjoint pilot','2,048 train / 600 val','audio','The project trained the acoustic Wave-U-Net in phase 05b on its speaker-disjoint pilot.','16 kHz waveform clips','history'),
        N('external',2,0,'External pretraining','F5-TTS · Emilia corpus','target','The pretrained F5TTS_v1_Base checkpoint was developed outside this project. The training internals are not represented as a project experiment.','~337M parameters','f5run'),
        N('wtrain',0,1,'Wave-U-Net 05b training','supervised audio-only','model','Direct waveform model and its gap-weighted waveform/spectral training objective.','project-trained parameters','wave'),
        N('frozen',2,1,'Frozen F5-TTS + Vocos','external weights','model','The notebook loads the official F5 checkpoint and vocoder for inference; all parameters are frozen.','24 kHz Mel + waveform','f5run'),
        N('wckpt',0,2,'Wave-U-Net checkpoint','phase 05b best','output','This trained checkpoint is reused without updating its weights in the Method B hybrid.','16 kHz predictor','history'),
        N('validation',1,3,'Shared validation gaps','pure vs hybrid','control','The same degraded validation clips and text modes are passed to both systems.','400 validation clips','history'),
        N('comparison',1,4,'Pure and Hybrid evaluation','quality + intelligibility','loss','Validation compares pure F5 and duration-aware hybrid using the common metric suite. This is model selection, not gradient training.','WER / UTMOS / PESQ / STOI / LSD','history'),
        N('selected',1,5,'Frozen hybrid selected','test configuration','output','The validation-selected F5-TTS Hybrid is evaluated on held-out test.clean without weight updates.','fixed inference pipeline','history')
      ],
      edges: [E('pilot','wtrain'),E('wtrain','wckpt'),E('external','frozen'),E('wckpt','comparison','anchor'),E('frozen','comparison','generator'),E('validation','comparison'),E('comparison','selected')]
    },
    'f5-infer': {
      context: 'Method B Hybrid · frozen 24 kHz F5-TTS infilling and frozen 16 kHz Wave-U-Net run on the same damaged input; only missing samples are fused.',
      note: 'The projected edit mask passed to F5 is True on observed Mel frames and False on frames to generate (the inverse of an intuitive “missing=True” mask). F5 copies observed Mel frames; waveform bit-exactness is enforced only at the final 16 kHz sample selection. Blank text uses CFG 0, nonblank text CFG 2.',
      nodes: [
        N('degraded',0,0,'Degraded waveform x','16 kHz · observed-only','audio','Damaged audio is the only acoustic input. It also supplies the original observed samples at the end.','[B,S]','f5'),
        N('mask',1,0,'Sample observation mask','True = observed','control','Binary sample-level observation and valid masks. The 24 kHz frame projection uses conservative missing logic.','[B,S]','f5'),
        N('text',2,0,'Conditioning string','selected text mode','text','Correct, noisy ASR, shuffled or empty text passes through the same frozen checkpoint.','string per clip','f5'),
        N('resample',0,1,'Bandlimited resample','16 → 24 kHz','audio','The wrapper converts damaged audio to the F5 sample rate without clean audio.','[B,S×1.5]','f5'),
        N('frame',1,1,'F5 frame mask','True = keep Mel frame','control','Project sample observations to 24 kHz Mel frames; any frame touching a missing sample becomes an edit frame.','[B,T₂₄] bool','f5'),
        N('tokens',2,1,'F5 text tokens','character / pinyin utility','text','The F5 inference notebook converts nonempty text with its tokenizer utility; empty text uses a blank token.','token sequence','f5run'),
        N('mel',0,2,'Observed-only RMS + Mel','100 bins · 24 kHz','audio','Only nonzero degraded samples determine optional gain toward RMS 0.1. The observed Mel conditioning is retained and gaps zeroed.','[B,T₂₄,100]','f5run'),
        N('f5',1,2,'Frozen F5-TTS CFM','DiT · ConvNeXt text refinement','model','F5TTS_v1_Base samples missing Mel frames using 16 steps, sway −1 and CFG 2 for nonempty text (0 for blank).','[B,T₂₄,100] generated Mel','f5run'),
        N('unet',2,2,'Frozen Wave-U-Net','phase 05b checkpoint','model','The independent 16 kHz acoustic branch predicts a phase-aligned waveform anchor for gap edges and short bursts.','[B,S] anchor','f5'),
        N('vocoder',0,3,'Frozen Vocos','Mel → 24 kHz waveform','model','Copy observed Mel frames from conditioning, decode to waveform, undo RMS gain, resample back to 16 kHz.','[B,S] candidate','f5run'),
        N('align',1,3,'In-gap alignment','lag / polarity / local RMS','model','Observed collars guide limited lag and polarity search; local DC/RMS adjustment and 64-sample boundary ramps stay within each gap.','[B,S] adjusted candidate','f5'),
        N('fusion',2,3,'Duration-aware cosine blend','F5 weight ≤ 0.85','model','For each burst, short gaps and boundaries favor Wave-U-Net. The F5 weight rises with burst duration and distance from the edge.','[B,S] gap prediction','f5'),
        N('copy',1,4,'Exact sample selection','original x on observed','output','Final torch.where selects unchanged input samples on observed positions and blended candidate only inside missing bursts.','[B,S] restored','f5')
      ],
      edges: [E('degraded','resample'),E('degraded','unet','acoustic branch'),E('degraded','copy','original samples','skip'),E('mask','frame'),E('mask','unet','sample mask','control'),E('mask','copy','select','control'),E('text','tokens'),E('resample','mel'),E('frame','mel','keep frames','control'),E('mel','f5'),E('frame','f5','edit mask','control'),E('tokens','f5','text','text'),E('f5','vocoder'),E('vocoder','align'),E('align','fusion'),E('unet','fusion','anchor'),E('fusion','copy')]
    }
  };

  const svg = document.getElementById('architecture-svg');
  if (!svg) return;
  const inspector = document.getElementById('architecture-inspector');
  const context = document.getElementById('architecture-context');
  const note = document.getElementById('architecture-note');
  const ns = 'http://www.w3.org/2000/svg';
  let model = 'flow', phase = 'train', selected = 'concat';
  const el = (tag, attrs = {}) => {
    const node = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    return node;
  };
  function pathFor(a, b, edge) {
    const w = 340, h = 88;
    if (edge.type === 'loop') {
      const sx = a.x+w, sy = a.y+h/2, tx = b.x+w, ty = b.y+h/2;
      return `M ${sx} ${sy} H 1140 V ${ty} H ${tx+5}`;
    }
    const dx = (b.x+w/2)-(a.x+w/2), dy = (b.y+h/2)-(a.y+h/2);
    if (edge.type === 'supervision' && Math.abs(dy) > 160) {
      if (a.x < b.x) return `M ${a.x} ${a.y+h/2} H 12 V ${b.y+h/2} H ${b.x-8}`;
      return `M ${a.x+w} ${a.y+h/2} H 1140 V ${b.y+h/2} H ${b.x+w+8}`;
    }
    if ((edge.type === 'skip' || edge.type === 'control') && Math.abs(dy) > 160) {
      if (a.x <= b.x) return `M ${a.x} ${a.y+h/2} H 12 V ${b.y+h/2} H ${b.x-8}`;
      return `M ${a.x+w} ${a.y+h/2} H 1140 V ${b.y+h/2} H ${b.x+w+8}`;
    }
    if (Math.abs(dy) > 160 && Math.abs(dx) > 220) {
      if (a.x < b.x) return `M ${a.x} ${a.y+h/2} H 12 V ${b.y+h/2} H ${b.x-8}`;
      return `M ${a.x+w} ${a.y+h/2} H 1140 V ${b.y+h/2} H ${b.x+w+8}`;
    }
    if (Math.abs(dy) > 85 && Math.abs(dx) < 220) return `M ${a.x+w/2} ${a.y+h} L ${b.x+w/2} ${b.y-7}`;
    if (dx > 0) return `M ${a.x+w} ${a.y+h/2} L ${b.x-8} ${b.y+h/2}`;
    if (dx < 0) return `M ${a.x} ${a.y+h/2} L ${b.x+w+8} ${b.y+h/2}`;
    return `M ${a.x+w/2} ${a.y+h} L ${b.x+w/2} ${b.y-7}`;
  }
  function draw() {
    const diagram = diagrams[`${model}-${phase}`];
    context.textContent = diagram.context;
    note.textContent = diagram.note;
    svg.replaceChildren();
    svg.append(el('title', {id:'architecture-svg-title'}), el('desc', {id:'architecture-svg-desc'}));
    svg.querySelector('title').textContent = `${model === 'wave' ? 'Wave-U-Net' : model === 'flow' ? 'Mini-FlowSE' : 'F5-TTS Hybrid'} — ${phase === 'train' ? 'training' : 'inference'}`;
    svg.querySelector('desc').textContent = 'Directed dataflow diagram. Select a block for its tensor contract and source.';
    const defs = el('defs');
    for (const [type,color] of Object.entries({data:'#8194a9',skip:'#4de0ce',text:'#a78bfa',supervision:'#f6aa72',control:'#e4c66b',loop:'#4de0ce'})) {
      const marker = el('marker',{id:`arch-arrow-${type}`,viewBox:'0 0 12 12',refX:'10',refY:'6',markerWidth:'8',markerHeight:'8',orient:'auto'});
      marker.append(el('path',{d:'M 1 1 L 11 6 L 1 11 Z',fill:color})); defs.append(marker);
    }
    svg.append(defs);
    const byId = Object.fromEntries(diagram.nodes.map(n => [n.id,n]));
    for (const edge of diagram.edges) {
      const a=byId[edge.from], b=byId[edge.to];
      if (!a || !b) throw new Error(`Unknown architecture edge ${edge.from} → ${edge.to}`);
      const line=el('path',{d:pathFor(a,b,edge),class:`arch-edge arch-edge-${edge.type}`,'marker-end':`url(#arch-arrow-${edge.type})`});
      const title=el('title'); title.textContent=`${a.title} → ${b.title}${edge.label ? `: ${edge.label}` : ''}`; line.append(title); svg.append(line);
    }
    for (const n of diagram.nodes) {
      const group=el('g',{class:`arch-node arch-${n.kind}${selected===n.id?' is-selected':''}`,tabindex:'0',role:'button','aria-label':`${n.title}. ${n.sub}. Select for details`, 'data-node':n.id});
      group.append(el('rect',{x:n.x,y:n.y,width:340,height:88,rx:14}));
      const title=el('text',{x:n.x+18,y:n.y+34,class:'arch-node-title'}); title.textContent=n.title;
      const sub=el('text',{x:n.x+18,y:n.y+62,class:'arch-node-sub'}); sub.textContent=n.sub;
      group.append(title,sub); svg.append(group);
    }
    if (!byId[selected]) selected=diagram.nodes[0].id;
    inspect(byId[selected]);
    for (const button of document.querySelectorAll('#architecture-models button, #architecture-phases button')) {
      const active=button.dataset.model===model || button.dataset.phase===phase;
      button.setAttribute('aria-pressed',String(active));
    }
  }
  function inspect(n) {
    selected=n.id;
    svg.querySelectorAll('.arch-node').forEach(node => node.classList.toggle('is-selected',node.dataset.node===selected));
    inspector.replaceChildren();
    const tag=document.createElement('span'); tag.className=`arch-inspector-tag arch-${n.kind}`; tag.textContent=n.kind;
    const h=document.createElement('h4'); h.textContent=n.title;
    const shape=document.createElement('p'); shape.className='arch-shape'; shape.textContent=n.shape;
    const p=document.createElement('p'); p.textContent=n.description;
    inspector.append(tag,h,shape,p);
    if(n.source){const a=document.createElement('a');a.href=ROOT+n.source;a.target='_blank';a.rel='noopener';a.textContent=`View ${n.source.split('/').pop()} ↗`;inspector.append(a);}
  }
  document.getElementById('architecture-models').addEventListener('click',e=>{
    const button=e.target.closest('button[data-model]'); if(!button)return; model=button.dataset.model; selected=''; draw();
  });
  document.getElementById('architecture-phases').addEventListener('click',e=>{
    const button=e.target.closest('button[data-phase]'); if(!button)return; phase=button.dataset.phase; selected=''; draw();
  });
  svg.addEventListener('click',e=>{
    const node=e.target.closest('.arch-node'); if(node) inspect(diagrams[`${model}-${phase}`].nodes.find(n=>n.id===node.dataset.node));
  });
  svg.addEventListener('keydown',e=>{
    if(e.key!=='Enter'&&e.key!==' ')return;
    const node=e.target.closest('.arch-node'); if(!node)return; e.preventDefault();
    inspect(diagrams[`${model}-${phase}`].nodes.find(n=>n.id===node.dataset.node));
  });
  draw();
})();
