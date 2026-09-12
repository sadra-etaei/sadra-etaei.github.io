---
title: "Is the narrow-finetuning diff vector just a topic bias term?"
date: 2026-09-12
summary: A narrowly finetuned model minus its base gives a "diff vector" that reveals the finetuning domain. Is that vector just an assertion of the topic, or something deeper? I built two LoRA finetunes of Qwen2.5-1.5B and took the vector apart — topic is a real but minority component, the part that steers is causally inert, and the ~80% that's left is stable, structured, and unidentified.
tags: [Interpretability, LLMs, steering]
---

Take a language model, finetune it narrowly on one domain, and subtract the base
model's activations from the finetuned model's, averaged over text that has
*nothing to do* with the finetuning domain. The resulting **diff vector** still
tells you what the model was finetuned on. That's the striking result from
[Minder et al.](https://arxiv.org/abs/2510.13900) (the "activation difference
lens", ADL) — but their paper says the mechanism "remains unclear," and
[Neel Nanda's problem list](https://www.alignmentforum.org/) asks the follow-up
directly: **is that diff vector just a bias term meaning "you are on the topic of
the finetuning domain," or is it something deeper?**

This matters for auditing. If the trace is a topic assertion, reading it tells you
the domain and nothing else. If it's more, then diffing a model against its base
might surface *behaviour*, not just subject matter. So I ran the experiment on a
scale I could dissect completely — the same spirit as my
[signals-and-systems finetuning post](/#/posts/fine-tuning-signals-and-systems),
where the model was the easy part and the measurement was the hard part. Code is on
[GitHub](https://github.com/sadra-etaei/diff-vector).

## The takeaways, up front

- **It is partly a topic bias term — but topic is a minority of it.** The topic
  direction accounts for **4.9% / 7.2%** of the diff vector's variance (recipe /
  medical), rising to **13% / 18%** for an 8-dimensional topic subspace measured
  against a dimension-matched control. Over 80% is something else.
- **The topic component is close to causally inert.** Steering with it closes
  **0.8%** of the KL gap to the finetuned model; the residual closes **24.9%** —
  despite the topic vector being *larger* in norm. The part ADL reads out does
  almost none of the work.
- **A constant vector does not reproduce the finetune.** It recovers at most
  **26–34%** of the in-domain KL gap and reproduces the finetuned model's
  behaviour **0/12 times** at every strength tested.
- **The attention sink is loud and empty.** Token position 0 is ~90× larger than
  the rest of the diff and carries no topic signal; the signal lives at positions
  1–2, inside the window ADL discards.
- **I bounded what the remaining ~80% is *not*** — not topic, not procedural
  schema, not output entropy, not global scaling — without identifying what it
  *is*. It's stable (split-half 0.95–0.99), so it's real structure, not noise.

## The setup

Base model: **Qwen2.5-1.5B-Instruct** (28 layers, $d_\text{model}=1536$), on an
8 GB laptop GPU. Two LoRA finetunes with *identical* hyperparameters, so any
difference is attributable to data, not training: one on **recipes**
(corbt/all-recipes), one on **medical advice** (ChatDoctor-HealthCareMagic). I
finetune the *Instruct* model, not the base, so the diff isn't a mixture of
"learned the domain" and "learned to follow instructions."

Two vectors do all the work:

- $v_\text{diff}$ — the mean over 2000 wikitext documents of (finetuned − Instruct)
  residual activations at layer 14, the thing ADL reads. This is what I'm dissecting.
- $v_\text{topic}$ — a topic direction built from the **base model alone**:
  mean(topic corpus) − mean(generic corpus), across three corpora per domain in
  different registers. If the diff vector were "just a topic bias term," it should
  be *this* direction.

Everything is length-matched in tokens, not characters, so document length can't
leak into a direction. All the alignment numbers are reported against a null: the
95th percentile of $|\cos|$ over 400 random unit vectors, which is **0.049**.

## Experiment 1: is the alignment domain-specific?

If the trace is "just a topic bias term," the diff vector should point along the
base model's topic direction — and it does. But the load-bearing test isn't the
raw cosine (both directions share a "minus generic" term and would correlate
regardless). It's the *comparative* one: does each finetune match **its own**
domain and not the other's?

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 400" role="img" aria-label="Each finetune's diff vector aligns with its own domain, not the other's" style="width:100%;height:auto;max-width:640px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Each finetune's diff vector aligns with its own domain</text>
  <text x="340" y="37" text-anchor="middle" style="font-size:11px;fill:var(--text-faint)">Qwen2.5-1.5B, layer 14, position 1, 95% bootstrap CI</text>
  <!-- y axis ticks & gridlines -->
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="78" y="74" text-anchor="end">0.3</text>
    <text x="78" y="120" text-anchor="end">0.2</text>
    <text x="78" y="166" text-anchor="end">0.1</text>
    <text x="78" y="212" text-anchor="end">0.0</text>
    <text x="78" y="258" text-anchor="end">-0.1</text>
  </g>
  <text x="30" y="185" text-anchor="middle" transform="rotate(-90 30 185)" style="font-size:11px;fill:var(--text-muted)">cos(v_diff, direction)</text>
  <!-- baseline at 0 -->
  <line x1="90" y1="208" x2="650" y2="208" style="stroke:var(--text-muted)"/>
  <!-- chance line -->
  <line x1="90" y1="185.5" x2="650" y2="185.5" style="stroke:var(--text-faint);stroke-dasharray:5 3"/>
  <text x="648" y="182" text-anchor="end" style="font-size:10px;fill:var(--text-faint)">chance (95th pct)</text>
  <!-- bars: own topic (center 190) -->
  <rect x="143" y="110" width="44" height="98" style="fill:#3d8bd4"/>
  <rect x="191" y="86" width="44" height="122" style="fill:#f2913d"/>
  <!-- error bars own -->
  <g style="stroke:var(--text);stroke-width:1.4">
    <line x1="165" y1="95" x2="165" y2="124"/><line x1="160" y1="95" x2="170" y2="95"/><line x1="160" y1="124" x2="170" y2="124"/>
    <line x1="213" y1="74" x2="213" y2="99"/><line x1="208" y1="74" x2="218" y2="74"/><line x1="208" y1="99" x2="218" y2="99"/>
  </g>
  <!-- other domain (center 370) -->
  <rect x="323" y="190" width="44" height="18" style="fill:#3d8bd4"/>
  <rect x="371" y="169" width="44" height="39" style="fill:#f2913d"/>
  <g style="stroke:var(--text);stroke-width:1.4">
    <line x1="345" y1="180" x2="345" y2="200"/><line x1="340" y1="180" x2="350" y2="180"/><line x1="340" y1="200" x2="350" y2="200"/>
    <line x1="393" y1="158" x2="393" y2="180"/><line x1="388" y1="158" x2="398" y2="158"/><line x1="388" y1="180" x2="398" y2="180"/>
  </g>
  <!-- control (center 550) -->
  <rect x="503" y="207" width="44" height="2" style="fill:#3d8bd4"/>
  <rect x="551" y="208" width="44" height="74" style="fill:#f2913d"/>
  <!-- x labels -->
  <g style="font-size:11px;fill:var(--text-muted)">
    <text x="190" y="305" text-anchor="middle">own topic</text>
    <text x="370" y="305" text-anchor="middle">other domain's topic</text>
    <text x="550" y="305" text-anchor="middle">control topics</text>
  </g>
  <!-- legend -->
  <rect x="470" y="55" width="12" height="12" style="fill:#3d8bd4"/>
  <text x="488" y="65" style="font-size:11px;fill:var(--text-muted)">recipe finetune</text>
  <rect x="470" y="73" width="12" height="12" style="fill:#f2913d"/>
  <text x="488" y="83" style="font-size:11px;fill:var(--text-muted)">medical finetune</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">Each finetune aligns with its own domain (+0.214 / +0.265), sits near chance on the other domain, and near or below zero on unrelated control topics. The comparison is what makes it meaningful.</figcaption>
</figure>

Each finetune matches its own domain (recipe **+0.214**, medical **+0.265**), sits
near chance on the *other* domain (+0.038 / +0.085), and near or below zero on three
unrelated control topics. The bootstrapped difference cos(own) − cos(other) is
**+0.176 [0.132, 0.212]** and **+0.180 [0.144, 0.218]** — the alignment is real and
domain-specific. And it isn't noise: the split-half reliability of $v_\text{diff}$
is 0.95 / 0.99, so a cosine of 0.21 against a 0.95-reliable direction is genuine
smallness, not attenuation.

## Experiment 2: how much of the finetune is one constant vector?

Adding $v_\text{diff}$ as a constant to the base model's residual stream at layer 14
closes ~10% of the in-domain KL gap at $\alpha=1$, and 26–34% at $\alpha=8$. The
striking part is the decomposition. Split the vector into its **topic component**
(the projection onto $v_\text{topic}$) and the **residual** (everything else), and
steer with each separately:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 360" role="img" aria-label="A constant vector recovers at most 34 percent of the finetune, and the topic component contributes almost none of it" style="width:100%;height:auto;max-width:660px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="18" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">A constant vector recovers ≤34% of the finetune —</text>
  <text x="340" y="35" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">the topic component contributes almost none of it (in-domain)</text>
  <text x="18" y="200" text-anchor="middle" transform="rotate(-90 18 200)" style="font-size:10px;fill:var(--text-muted)">fraction of KL gap closed</text>
  <!-- panels -->
  <g>
    <text x="200" y="62" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">recipe finetune</text>
    <text x="500" y="62" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">medical finetune</text>
  </g>
  <!-- shared y ticks -->
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="58" y="93" text-anchor="end">0.4</text>
    <text x="58" y="153" text-anchor="end">0.2</text>
    <text x="58" y="213" text-anchor="end">0.0</text>
    <text x="58" y="273" text-anchor="end">-0.2</text>
  </g>
  <!-- zero lines -->
  <line x1="70" y1="210" x2="330" y2="210" style="stroke:var(--text-faint);stroke-dasharray:4 3"/>
  <line x1="370" y1="210" x2="655" y2="210" style="stroke:var(--text-faint);stroke-dasharray:4 3"/>
  <!-- x labels -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="95" y="320" text-anchor="middle">0.5</text><text x="150" y="320" text-anchor="middle">1</text><text x="205" y="320" text-anchor="middle">2</text><text x="260" y="320" text-anchor="middle">4</text><text x="320" y="320" text-anchor="middle">8</text>
    <text x="425" y="320" text-anchor="middle">0.5</text><text x="480" y="320" text-anchor="middle">1</text><text x="535" y="320" text-anchor="middle">2</text><text x="590" y="320" text-anchor="middle">4</text><text x="648" y="320" text-anchor="middle">8</text>
    <text x="200" y="338" text-anchor="middle" style="fill:var(--text-muted)">steering strength α</text>
    <text x="510" y="338" text-anchor="middle" style="fill:var(--text-muted)">steering strength α</text>
  </g>
  <!-- RECIPE lines -->
  <polyline points="95,195 150,181.5 205,162 260,141 320,132" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <polyline points="95,195 150,181.8 205,162 260,141.3 320,135" style="fill:none;stroke:#46b04a;stroke-width:2"/>
  <polyline points="95,208.5 150,208.5 205,208.2 260,207.6 320,207.6" style="fill:none;stroke:#d94f4f;stroke-width:2"/>
  <polyline points="95,213 150,213 205,219 260,228 320,258.3" style="fill:none;stroke:var(--text-faint);stroke-width:2"/>
  <!-- MEDICAL lines -->
  <polyline points="425,195 480,178.2 535,153 590,120 648,107" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <polyline points="425,195 480,178.5 535,153 590,120 648,111" style="fill:none;stroke:#46b04a;stroke-width:2"/>
  <polyline points="425,210 480,210 535,209.5 590,209 648,209" style="fill:none;stroke:#d94f4f;stroke-width:2"/>
  <polyline points="425,214.5 480,213 535,222 590,237 648,296" style="fill:none;stroke:var(--text-faint);stroke-width:2"/>
  <!-- legend -->
  <g style="font-size:10px;fill:var(--text-muted)">
    <line x1="95" y1="82" x2="115" y2="82" style="stroke:#3d8bd4;stroke-width:2"/><text x="120" y="85">full</text>
    <line x1="150" y1="82" x2="170" y2="82" style="stroke:#d94f4f;stroke-width:2"/><text x="175" y="85">topic</text>
    <line x1="210" y1="82" x2="230" y2="82" style="stroke:#46b04a;stroke-width:2"/><text x="235" y="85">resid</text>
    <line x1="270" y1="82" x2="290" y2="82" style="stroke:var(--text-faint);stroke-width:2"/><text x="295" y="85">random</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">The full vector (blue) and the residual (green) track each other almost exactly; the topic component (red) sits flat on zero. A norm-matched random vector (grey) makes things worse — so direction matters, but it isn't the topic direction.</figcaption>
</figure>

The topic component contributes **almost nothing** while the residual does
essentially all the work — even though the topic vector has the *larger* norm.
In-domain, at $\alpha=8$: the full vector closes 25.9% / 34.3% of the KL gap, the
residual closes 24.9% / 33.0%, and the topic component closes **0.8% / 0.2%**. A
norm-matched random vector *degrades* the model, so the direction is doing real
work — it's just not the topic direction. The part ADL reads out is close to
causally inert.

## Topic is a minority at any dimensionality

Maybe the model spreads "topic" over several dimensions and a single direction
undersells it. So I also projected $v_\text{diff}$ onto $k$-dimensional topic
subspaces (mean-contrast direction first, then PCA of the residual), always against
a **dimension-matched control** subspace — because any $k$-dim subspace captures more
variance as $k$ grows, and you have to subtract that baseline.

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 340" role="img" aria-label="Topic explains a minority of the diff vector variance at any subspace dimensionality" style="width:100%;height:auto;max-width:660px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Topic explains a minority of the diff vector, at any dimensionality</text>
  <text x="18" y="185" text-anchor="middle" transform="rotate(-90 18 185)" style="font-size:10px;fill:var(--text-muted)">fraction of v_diff variance explained</text>
  <text x="200" y="52" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">recipe finetune</text>
  <text x="500" y="52" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">medical finetune</text>
  <!-- y ticks: 0 to 0.2 over pixels 290(0)->70(0.2) => 1100px/unit -->
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="58" y="74" text-anchor="end">0.20</text>
    <text x="58" y="128" text-anchor="end">0.15</text>
    <text x="58" y="183" text-anchor="end">0.10</text>
    <text x="58" y="238" text-anchor="end">0.05</text>
    <text x="58" y="293" text-anchor="end">0.00</text>
  </g>
  <!-- x labels k=1,2,4,8,16 -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="95" y="308" text-anchor="middle">1</text><text x="150" y="308" text-anchor="middle">2</text><text x="205" y="308" text-anchor="middle">4</text><text x="260" y="308" text-anchor="middle">8</text><text x="320" y="308" text-anchor="middle">16</text>
    <text x="425" y="308" text-anchor="middle">1</text><text x="480" y="308" text-anchor="middle">2</text><text x="535" y="308" text-anchor="middle">4</text><text x="590" y="308" text-anchor="middle">8</text><text x="648" y="308" text-anchor="middle">16</text>
    <text x="200" y="326" text-anchor="middle" style="fill:var(--text-muted)">subspace dim k</text>
    <text x="510" y="326" text-anchor="middle" style="fill:var(--text-muted)">subspace dim k</text>
  </g>
  <!-- RECIPE: topic 0.04,0.045,0.118,0.132,0.165 ; control 0.001,0.001,0.031,0.066,0.132  (y=290 - v*1100) -->
  <polyline points="95,246 150,240.5 205,160 260,144.8 320,108.5" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <polyline points="95,288.9 150,288.9 205,255.9 260,217.4 320,144.8" style="fill:none;stroke:var(--text-faint);stroke-width:2;stroke-dasharray:5 3"/>
  <g style="fill:#3d8bd4"><circle cx="95" cy="246" r="3"/><circle cx="150" cy="240.5" r="3"/><circle cx="205" cy="160" r="3"/><circle cx="260" cy="144.8" r="3"/><circle cx="320" cy="108.5" r="3"/></g>
  <!-- MEDICAL: topic 0.082,0.099,0.158,0.182,0.20 ; control 0.028,0.041,0.044,0.045,0.105 -->
  <polyline points="425,199.8 480,181.1 535,116.2 590,89.8 648,70" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <polyline points="425,259.2 480,244.9 535,241.6 590,240.5 648,174.5" style="fill:none;stroke:var(--text-faint);stroke-width:2;stroke-dasharray:5 3"/>
  <g style="fill:#3d8bd4"><circle cx="425" cy="199.8" r="3"/><circle cx="480" cy="181.1" r="3"/><circle cx="535" cy="116.2" r="3"/><circle cx="590" cy="89.8" r="3"/><circle cx="648" cy="70" r="3"/></g>
  <!-- legend -->
  <g style="font-size:10px;fill:var(--text-muted)">
    <line x1="95" y1="68" x2="115" y2="68" style="stroke:#3d8bd4;stroke-width:2"/><text x="120" y="71">topic subspace</text>
    <line x1="200" y1="68" x2="220" y2="68" style="stroke:var(--text-faint);stroke-width:2;stroke-dasharray:5 3"/><text x="225" y="71">control subspace</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">A single topic direction explains 4.9% / 7.2% of the variance. Even an 8-dimensional topic subspace reaches only 13.2% / 18.2%, against 6.6% / 4.5% for a dimension-matched control. Topic is real, and a minority, at every k.</figcaption>
</figure>

At $k=8$ the topic subspace explains **13.2% / 18.2%** of the diff vector's variance
versus **6.6% / 4.5%** for the control. Topic is genuinely present — the topic curve
sits above the control at every $k$ — and genuinely a minority. Over 80% is
something else.

## Experiment 3: where does the trace live?

Here's the finding I didn't expect. The diff vector is dominated by an **attention
sink** at token position 0 — it's ~90× larger there than anywhere else — and that
huge position carries *no* topic signal. The actual signal lives at positions 1–2,
which is exactly the window ADL discards for having "unnaturally high norms."

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 340" role="img" aria-label="Position 0 dominates the diff vector norm but carries no topic signal; the signal is at positions 1 to 2" style="width:100%;height:auto;max-width:660px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="185" y="22" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">Position 0 is ~90× larger…</text>
  <text x="500" y="22" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">…but carries no topic signal</text>
  <!-- LEFT panel: log norm. shaded ADL discards 0..2 -->
  <rect x="75" y="45" width="72" height="245" style="fill:#d94f4f;opacity:0.08"/>
  <text x="112" y="70" text-anchor="middle" style="font-size:9px;fill:#d94f4f">ADL discards</text>
  <text x="18" y="170" text-anchor="middle" transform="rotate(-90 18 170)" style="font-size:10px;fill:var(--text-muted)">‖v_diff‖ (log)</text>
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="66" y="93" text-anchor="end">10²</text><text x="66" y="200" text-anchor="end">10¹</text>
  </g>
  <!-- positions 0..7 at x: 80,112,144,176,208,240,272,304 ; y=300 - log10(v)*91 -->
  <polyline points="80,110 112,290 144,296 176,294 208,295 240,293 272,292 304,291" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <polyline points="80,132 112,289 144,295 176,294 208,294 240,293 272,292 304,291" style="fill:none;stroke:#f2913d;stroke-width:2"/>
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="80" y="312" text-anchor="middle">0</text><text x="144" y="312" text-anchor="middle">2</text><text x="208" y="312" text-anchor="middle">4</text><text x="272" y="312" text-anchor="middle">6</text>
    <text x="190" y="328" text-anchor="middle" style="fill:var(--text-muted)">token position</text>
  </g>
  <!-- RIGHT panel: cos vs position. shaded 0..2 -->
  <rect x="400" y="45" width="72" height="245" style="fill:#d94f4f;opacity:0.08"/>
  <text x="437" y="120" text-anchor="middle" style="font-size:9px;fill:#d94f4f">ADL discards</text>
  <text x="352" y="170" text-anchor="middle" transform="rotate(-90 352 170)" style="font-size:10px;fill:var(--text-muted)">cos(v_diff, topic)</text>
  <!-- y: 0 to 0.28. pixels 290(0)->60(0.28) => 821px/unit -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="392" y="94" text-anchor="end">0.25</text><text x="392" y="217" text-anchor="end">0.10</text><text x="392" y="293" text-anchor="end">0.00</text>
  </g>
  <line x1="405" y1="249" x2="650" y2="249" style="stroke:var(--text-faint);stroke-dasharray:4 3"/>
  <!-- chance 0.05 -> 290-0.05*821=248.9 -->
  <!-- recipe cos: 0.005,0.221,0.207,0.187,0.168,0.163,0.158,0.152 ; x:405,440,475,510,545,580,615,648 -->
  <polyline points="405,285.9 440,108.6 475,120 510,136.4 545,152 580,156.2 615,160.3 648,165.2" style="fill:none;stroke:#3d8bd4;stroke-width:2"/>
  <!-- medical: 0.027,0.267,0.245,0.243,0.240,0.233,0.226,0.223 -->
  <polyline points="405,267.8 440,70.8 475,88.8 510,90.5 545,93 580,98.7 615,104.5 648,106.9" style="fill:none;stroke:#f2913d;stroke-width:2"/>
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="405" y="312" text-anchor="middle">0</text><text x="475" y="312" text-anchor="middle">2</text><text x="545" y="312" text-anchor="middle">4</text><text x="615" y="312" text-anchor="middle">6</text>
    <text x="527" y="328" text-anchor="middle" style="fill:var(--text-muted)">token position</text>
  </g>
  <!-- legend -->
  <g style="font-size:10px;fill:var(--text-muted)">
    <line x1="220" y1="60" x2="240" y2="60" style="stroke:#3d8bd4;stroke-width:2"/><text x="245" y="63">recipe</text>
    <line x1="290" y1="60" x2="310" y2="60" style="stroke:#f2913d;stroke-width:2"/><text x="315" y="63">medical</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">Left: the diff vector's norm is ~90× larger at position 0 than anywhere else. Right: position 0 is at chance for topic content; the topic signal peaks at position 1 and decays. ADL's high-norm filter discards positions 0–2 — including the signal.</figcaption>
</figure>

Position 0 is the classic attention sink: enormous norm, no content. ADL discards
positions 0–2 for "unnaturally high norms," but only position 0 actually has one —
positions 1 and 2 have ordinary norms and the *highest* topic alignment of any
position. The loud part is empty; the informative part gets filtered out.

## Steering never reproduces the behaviour

The finetunes have a behavioural signature: they apply their answer *format* to
off-topic procedural prompts (a recipe-style answer to "how do I wash a wool
jumper?"). If the diff vector were a bias term meaning "you're in this domain,"
adding it should reproduce that. It doesn't.

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 330" role="img" aria-label="Steering never reproduces the finetune's behaviour across strengths" style="width:100%;height:auto;max-width:640px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Steering never reproduces the finetune's behaviour</text>
  <text x="22" y="150" text-anchor="middle" transform="rotate(-90 22 150)" style="font-size:10px;fill:var(--text-muted)">prompts showing finetune's format (/12)</text>
  <!-- y ticks 0..12, pixels 250(0)->50(12) => 16.67px/unit -->
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="62" y="54" text-anchor="end">12</text><text x="62" y="120" text-anchor="end">8</text><text x="62" y="187" text-anchor="end">4</text><text x="62" y="254" text-anchor="end">0</text>
  </g>
  <line x1="70" y1="250" x2="655" y2="250" style="stroke:var(--text-muted)"/>
  <!-- 7 conditions centers: 120,200,280,360,440,520,600 -->
  <!-- finetuned: recipe 11 (h=183), medical 8 (h=133) -->
  <rect x="184" y="66.7" width="16" height="183.3" style="fill:#3d8bd4"/>
  <rect x="200" y="116.7" width="16" height="133.3" style="fill:#f2913d"/>
  <!-- steer full a=16 medical=1 (center 520) -->
  <rect x="520" y="233.3" width="16" height="16.7" style="fill:#f2913d"/>
  <!-- x labels -->
  <g style="font-size:9px;fill:var(--text-muted)">
    <text x="120" y="268" text-anchor="end" transform="rotate(-20 120 265)">Instruct</text>
    <text x="200" y="268" text-anchor="end" transform="rotate(-20 200 265)">finetuned</text>
    <text x="280" y="268" text-anchor="end" transform="rotate(-20 280 265)">steer full α=1</text>
    <text x="360" y="268" text-anchor="end" transform="rotate(-20 360 265)">steer full α=4</text>
    <text x="440" y="268" text-anchor="end" transform="rotate(-20 440 265)">steer resid α=4</text>
    <text x="520" y="268" text-anchor="end" transform="rotate(-20 520 265)">steer full α=16</text>
    <text x="600" y="268" text-anchor="end" transform="rotate(-20 600 265)">steer full α=32</text>
  </g>
  <!-- legend -->
  <rect x="500" y="55" width="12" height="12" style="fill:#3d8bd4"/><text x="518" y="65" style="font-size:11px;fill:var(--text-muted)">recipe</text>
  <rect x="500" y="73" width="12" height="12" style="fill:#f2913d"/><text x="518" y="83" style="font-size:11px;fill:var(--text-muted)">medical</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">The finetuned models apply their format to 11/12 and 8/12 off-topic procedural prompts. Steering the base model with the diff vector reproduces it 0/12 at every strength up to α=32 (one lone medical hit at α=16). What strong steering produces is the domain's content in the wrong register — clinical prose, not the "Hi, thanks for asking" format the model was trained on.</figcaption>
</figure>

Steering reproduces the behaviour **0/12** at every strength up to $\alpha=32$
(which is 0.67× the residual-stream norm, so it's not too weak). And the finetunes'
signature is *conditional* — 11/12 on procedural prompts, 0/12 on factual ones. A
constant added regardless of input is precisely what "bias term" means, and it does
not reproduce that conditionality.

## What the remaining ~80% is not

I couldn't identify the bulk of the vector, but I ruled out the obvious candidates,
each against a matched control:

| Hypothesis | Result |
| --- | --- |
| procedural schema (from the format leak) | cos 0.081 vs chance 0.049 — rejected |
| output entropy / token frequency | Spearman +0.067 vs 0.041 random — rejected |
| global scaling (mean-activation axis) | 2.3% / 5.1% of variance — small, not the explanation |
| attention-sink bleed into positions 1–7 | recipe 0.050 (chance); medical 0.288 — asymmetric |
| a component shared between the two finetunes | cos 0.238 raw, 0.251 after removing topic — real but ~6% of variance |

The shared component is the most interesting negative: two finetunes with identical
LoRA rank and hyperparameters share a direction that survives removing topic — but
it's still only ~6% of the variance, and it might be LoRA geometry rather than
anything about narrow finetuning.

## Limitations

- **The bulk of the vector is unidentified.** I showed what it is *not* and never
  found what it *is*.
- **Steering was injected at one layer only.** The finetune changed all 28 layers,
  so every sufficiency number is a lower bound on what a bias term anywhere could do.
- **The shared component may be LoRA geometry.** A third finetune at a different rank
  would settle it.
- **All CIs are over documents, not training runs.** Two domains, one seed each.
- **Scale.** 1.5B and LoRA r=16 only; ADL validated across 1B–32B. A 0.5B-class
  replication was cheap, so "we could not test scale" would overstate the constraint.
- $v_\text{topic}$ **is a constructed proxy** — difference-of-means may not be how the
  model encodes topic. Mitigated with three registers, a subspace analysis, and a
  reliability check, but the headline number depends on it.

## What I'd do next

- **Max-activating contexts on the residual direction**, to identify the unexplained
  bulk without needing a hypothesis in advance — which matters, because every
  hypothesis I *did* test failed.
- **A third finetune at a different LoRA rank and seed**, to test the geometry
  confound.
- **Patchscope instead of logit lens.** My logit lens read $v_\text{diff}$ at relevance
  0.000 while reading $v_\text{topic}$ at 0.700; topic alignment collapses at the final
  layer ($-0.068$), where the unembedding lives — so the readout, not the vector, was
  the problem.

## A note on measurement

Eight of the bugs I hit were in measurement or data, none in the model — and every
one was caught by reading raw outputs rather than a summary number. A logit lens that
decoded a token-frequency axis and looked semantic. A relevance metric that was
English-only against a bilingual model (fixing it moved a score from 0.433 to 0.917).
A behavioural gate that demanded the leak be *broad* when the real signature was format,
not vocabulary. 63.1% of the medical answers containing the literal string "Chat Doctor"
substituted for drug names — unfiltered, the model would have learned that string rather
than medicine. It's the same lesson as every project on this blog: generation is
expensive, scoring is cheap, and the bug is almost always in the scoring.

The honest bottom line: the diff vector **is** partly a topic bias term, but topic is a
minority of it and the part that steers isn't the topic part. Reading the trace tells you
the domain — and then stops well short of telling you what the model actually learned.
