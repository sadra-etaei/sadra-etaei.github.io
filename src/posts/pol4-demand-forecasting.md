---
title: "Forecasting winter travel demand: the model that placed 2nd at Pol 4"
date: 2026-09-14
summary: A hackathon forecast of search demand for 321 cities × 30 winter nights, from data as of the day before the month began. The trick was noticing it isn't a time-series problem at all — part of the answer is already known — so we forecast only the unknown remainder with a chain-ladder projection corrected by one LightGBM. Placed 2nd.
tags: [Forecasting, LightGBM, hackathon]
---

Most of the posts on this blog are things I built from scratch to understand
them. This one is different: a **hackathon**, on real data, against the clock,
judged by the company that owns the problem — and the thing that mattered wasn't
a clever model but noticing what *kind* of problem it was. I placed **2nd** at the
Pol 4 hackathon run by [Jabama](https://jabama.com), Iran's largest
short-term-rental platform. Code and the full technical report are on
[GitHub](https://github.com/sadra-etaei/demand_forecasting).

## The task

Forecast **total search demand** — the number of searches a Jabama listing page
receives — for every city and every check-in night of **Azar 1404** (a winter
month, 22 Nov – 21 Dec 2025), using only data available as of the day before it
starts. That's 321 cities × 30 nights = **9,630 forecasts**, scored by
volume-weighted absolute percentage error:

$$
\text{WAPE} = \frac{\sum_{c,t}|\hat y_{c,t} - y_{c,t}|}{\sum_{c,t} y_{c,t}},
\qquad \text{accuracy} = 1 - \text{WAPE}.
$$

WAPE is volume-weighted, and the 20 largest cities carry 82% of Azar demand — so
the metric is decided almost entirely by the big cities, which shaped every
decision we made.

## What the data says

Before any modelling, a day reading the raw logs — 3.3 million rows, 284 million
searches, 321 cities that sit in just seven provinces, and only two years of
history — turned up the facts the model would have to respect:

- **Winter inverts the country's geography.** In summer people go to the mountains
  and the Caspian coast; in Azar the Persian Gulf islands (Kish, Qeshm, Hormuz)
  take 23.6% of demand on their own. A model that learned "where people travel"
  from the whole year points at the wrong map for winter.
- **Thursday is the week.** A Thursday check-in draws 2.2× the searches of a
  Saturday-to-Wednesday night, and weekend-retreat towns near Tehran skew 1.8–2.2×
  against 1.27 nationally.
- **Yalda is a trough, not a peak.** The longest night of the year — you'd expect
  a travel spike — measures the *lowest* index in the whole Azar horizon (0.73):
  families celebrate at home. Nowruz, by contrast, isn't a four-day holiday but a
  twelve-day elevated season.
- **A war displaced demand rather than suppressing it.** When the 12-day war began
  in June 2025, searches by log date collapsed, but demand for war-period check-ins
  *rose* 1.3–3.3× as people left for northern mountain and Caspian towns
  (Kelardasht ×3.75, Chalus ×2.74) while Tehran fell to ×0.86.

None of these are things a generic forecaster knows in advance. They're the reason
a model built for *this* data beat a pretrained one built for time series in
general (more on that below).

## The insight: part of the answer is already known

Here's the observation the whole solution turns on. We verified two facts on the
raw logs before touching a model: **nobody searches after their check-in date**,
and **nobody searches more than 59 days ahead**. So on the forecast date, part of
each night's demand *has already been searched* — and the organisers hand you
exactly that part (`evaluation.csv`). The target splits cleanly:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 210" role="img" aria-label="Demand splits into a known accrued part A and an unknown remainder U; we forecast only U" style="width:100%;height:auto;max-width:640px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="26" text-anchor="middle" style="font-size:14px;font-family:'JetBrains Mono',monospace;fill:var(--text-muted)">demand  y  =  A  +  U</text>
  <!-- A segment (known ~30%) -->
  <rect x="70" y="52" width="174" height="52" rx="4" style="fill:var(--code-bg);stroke:var(--border)"/>
  <text x="157" y="82" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">A · already searched</text>
  <text x="157" y="98" text-anchor="middle" style="font-size:10px;fill:var(--text-faint)">known (≈30%)</text>
  <!-- U segment (unknown ~70%) -->
  <rect x="244" y="52" width="406" height="52" rx="4" style="fill:var(--accent-soft);stroke:var(--accent)"/>
  <text x="447" y="82" text-anchor="middle" style="font-size:12px;fill:var(--accent)">U · still to come — we forecast this</text>
  <text x="447" y="98" text-anchor="middle" style="font-size:10px;fill:var(--text-muted)">unknown (≈70%)</text>
  <!-- braces / labels -->
  <text x="70" y="128" style="font-size:10px;fill:var(--text-faint)">from evaluation.csv, exactly</text>
  <text x="650" y="128" text-anchor="end" style="font-size:10px;fill:var(--text-faint)">the only thing to model</text>
  <text x="340" y="168" text-anchor="middle" style="font-size:11px;fill:var(--text-muted)">and the forecast is floored at the known part:  ŷ ≥ A</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">The target y is a known accrual A plus an unknown remainder U. A forecast that just echoed A would score a true WAPE of 0.71 — it's only ~30% of the answer. We forecast U, and use A as both a feature and a hard floor.</figcaption>
</figure>

This reframes everything. It's not a plain time-series extrapolation; it's a
**booking-curve / claims-reserving** problem, the same shape an insurer faces
projecting claims that haven't been reported yet. And the reason ~70% is still
unknown a few weeks out is that this is a last-minute market:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 680 320" role="img" aria-label="Booking curve: share of a night's final demand already searched, by days before check-in" style="width:100%;height:auto;max-width:640px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="340" y="22" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Most searches arrive in the final week</text>
  <!-- axes -->
  <line x1="80" y1="270" x2="650" y2="270" style="stroke:var(--text-muted)"/>
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="72" y="64" text-anchor="end">100%</text>
    <text x="72" y="124" text-anchor="end">75%</text>
    <text x="72" y="185" text-anchor="end">50%</text>
    <text x="72" y="245" text-anchor="end">25%</text>
  </g>
  <text x="26" y="165" text-anchor="middle" transform="rotate(-90 26 165)" style="font-size:11px;fill:var(--text-muted)">share of demand searched</text>
  <!-- shaded final week L=7..0 : x from 509 to 640 -->
  <rect x="509" y="55" width="141" height="215" style="fill:var(--accent);opacity:0.07"/>
  <text x="579" y="250" text-anchor="middle" style="font-size:10px;fill:var(--accent)">55% arrives here</text>
  <!-- curve points (L,share): 30,9 ; 21,14 ; 14,22 ; 7,45 ; 3,70 ; 1,89 ; 0,100 -->
  <polyline points="80,251 248,240.6 379,223.8 509,175.5 584,123 621,83.1 640,60" style="fill:none;stroke:var(--accent);stroke-width:2.2"/>
  <g style="fill:var(--accent)"><circle cx="80" cy="251" r="3"/><circle cx="379" cy="223.8" r="3"/><circle cx="509" cy="175.5" r="3"/><circle cx="640" cy="60" r="3"/></g>
  <!-- annotations -->
  <text x="92" y="243" style="font-size:10px;fill:var(--text-muted)">a month ahead: only 9%</text>
  <text x="636" y="52" text-anchor="end" style="font-size:10px;fill:var(--text-muted)">11% on the check-in day</text>
  <!-- x labels -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="80" y="286" text-anchor="middle">30</text><text x="248" y="286" text-anchor="middle">21</text><text x="379" y="286" text-anchor="middle">14</text><text x="509" y="286" text-anchor="middle">7</text><text x="640" y="286" text-anchor="middle">0</text>
    <text x="365" y="304" text-anchor="middle" style="fill:var(--text-muted)">days before check-in (lead L)</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">A month ahead only 9% of a night's searches have arrived; 55% arrive in the final week and 11% on the check-in day itself. By the time a spike shows in live searches it's too late for Jabama to add supply or reprice — a month-ahead forecast is the only early signal.</figcaption>
</figure>

## The method

The **completion curve** $f_c(L)$ — the share of a city's demand searched by
$L$ days ahead — gives a training-free baseline: divide the known accrual by the
share that should have arrived, $\hat y = A / f_c(L)$. That "chain-ladder"
projection is the reference every model has to beat.

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 700 210" role="img" aria-label="Pipeline: search logs to accrual cube to 96 features to LightGBM to forecast, with evaluation.csv feeding features and the forecast floor" style="width:100%;height:auto;max-width:680px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <defs>
    <marker id="pa" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" style="fill:var(--text-faint)"/>
    </marker>
  </defs>
  <!-- boxes -->
  <g style="font-family:'Inter',sans-serif">
    <rect x="8" y="50" width="118" height="54" rx="7" style="fill:var(--code-bg);stroke:var(--border)"/>
    <text x="67" y="72" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">search logs</text>
    <text x="67" y="88" text-anchor="middle" style="font-size:9px;fill:var(--text-faint)">log date · city · check-in</text>
    <rect x="150" y="50" width="118" height="54" rx="7" style="fill:var(--code-bg);stroke:var(--border)"/>
    <text x="209" y="72" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">accrual cube</text>
    <text x="209" y="88" text-anchor="middle" style="font-size:10px;font-family:'JetBrains Mono',monospace;fill:var(--text-faint)">R[c, t, L]</text>
    <rect x="292" y="50" width="118" height="54" rx="7" style="fill:var(--code-bg);stroke:var(--border)"/>
    <text x="351" y="72" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">96 features</text>
    <text x="351" y="88" text-anchor="middle" style="font-size:9px;fill:var(--text-faint)">state · pace · season · calendar</text>
    <rect x="434" y="50" width="118" height="54" rx="7" style="fill:var(--accent-soft);stroke:var(--accent);stroke-width:1.5"/>
    <text x="493" y="72" text-anchor="middle" style="font-size:12px;fill:var(--accent)">LightGBM</text>
    <text x="493" y="88" text-anchor="middle" style="font-size:9px;fill:var(--text-muted)">one model, all cities</text>
    <rect x="576" y="50" width="116" height="54" rx="7" style="fill:var(--code-bg);stroke:var(--border)"/>
    <text x="634" y="72" text-anchor="middle" style="font-size:12px;fill:var(--text-muted)">forecast</text>
    <text x="634" y="88" text-anchor="middle" style="font-size:9px;font-family:'JetBrains Mono',monospace;fill:var(--text-faint)">max(ŷ, A)</text>
  </g>
  <!-- arrows -->
  <g style="stroke:var(--text-faint)">
    <line x1="126" y1="77" x2="149" y2="77" marker-end="url(#pa)"/>
    <line x1="268" y1="77" x2="291" y2="77" marker-end="url(#pa)"/>
    <line x1="410" y1="77" x2="433" y2="77" marker-end="url(#pa)"/>
    <line x1="552" y1="77" x2="575" y2="77" marker-end="url(#pa)"/>
  </g>
  <!-- evaluation.csv feeding features + floor -->
  <rect x="230" y="150" width="160" height="40" rx="7" style="fill:var(--code-bg);stroke:var(--border);stroke-dasharray:4 3"/>
  <text x="310" y="167" text-anchor="middle" style="font-size:11px;font-family:'JetBrains Mono',monospace;fill:var(--text-muted)">evaluation.csv</text>
  <text x="310" y="182" text-anchor="middle" style="font-size:9px;fill:var(--text-faint)">known accrual A</text>
  <path d="M 351 150 L 351 106" style="fill:none;stroke:var(--text-faint)" marker-end="url(#pa)"/>
  <path d="M 390 165 L 634 165 L 634 106" style="fill:none;stroke:var(--text-faint);stroke-dasharray:4 3" marker-end="url(#pa)"/>
  <text x="512" y="160" style="font-size:9px;fill:var(--text-faint)">hard floor  ŷ ≥ A</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">The accrual cube R[c, t, L] holds, for each city and night, the searches logged at least L days ahead — so y = R[·,·,0] and the known accrual A is one slice of it. The known accrual enters both as features and as a hard floor on the forecast.</figcaption>
</figure>

The model itself is deliberately boring: **one LightGBM across all 321 cities**,
96 features, trained in log space to predict a *correction* to the chain-ladder
baseline rather than the raw count. Three choices did the heavy lifting:

- **One pooled model, not one per city.** A small town has seen each annual
  holiday at most twice; pooled across 321 cities the model sees Yalda ~640
  times. Pooling is how sparse cities learn calendar effects at all.
- **A scale-free target.** A model trained on absolute counts learned *levels*
  from peak months — 93% of its split gain went to city-volume features — and
  over-forecast the low winter season by 30%. Predicting a log-space correction
  to the baseline, with an L1 loss (which targets the median and shrugs off the
  heavy-tailed volume), fixed that.
- **The baseline matters more than the features.** Offering the model season and
  weekday information *as extra features* barely moved it. Changing the *baseline
  it corrects* did.

That last point is the whole story of how the model got good, so here it is
directly.

## The biggest win: winter books later

A completion curve pooled over the whole year is wrong for winter, because winter
travellers book later than the annual average — so a year-round curve thinks more
of a winter night's demand has already arrived than really has, and under-projects
the remainder. We re-estimated the curve using only same-season check-ins and made
*that* the model's baseline. It was, by a distance, the single largest source of
improvement in the project — and we could check it against reality: projecting the
partial Azar 1404 accrual forward with the season-matched curve was off by **+1.5%**
at a 10-day gap, where the year-round curve was off by **−7.9%**.

Here's the whole build, decision by decision, on winter cutoffs:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 700 330" role="img" aria-label="Winter median WAPE dropping through each modelling decision, from 18.4 percent to 13.5 percent" style="width:100%;height:auto;max-width:660px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <!-- x grid ticks 13..19 -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <line x1="300" y1="40" x2="300" y2="300" style="stroke:var(--border)"/>
    <line x1="640" y1="40" x2="640" y2="300" style="stroke:var(--border)"/>
    <text x="300" y="314" text-anchor="middle">13</text>
    <text x="357" y="314" text-anchor="middle">14</text>
    <text x="413" y="314" text-anchor="middle">15</text>
    <text x="470" y="314" text-anchor="middle">16</text>
    <text x="527" y="314" text-anchor="middle">17</text>
    <text x="583" y="314" text-anchor="middle">18</text>
    <text x="640" y="314" text-anchor="middle">19</text>
  </g>
  <!-- rows -->
  <g style="font-size:11px;fill:var(--text-muted)">
    <text x="290" y="54" text-anchor="end">simple projection A/f_city</text>
    <text x="290" y="99" text-anchor="end">core-57 model</text>
    <text x="290" y="144" text-anchor="end">+ city clusters (65)</text>
    <text x="290" y="189" text-anchor="end">+ history, HMM, season curves (96)</text>
    <text x="290" y="234" text-anchor="end">+ log target</text>
    <text x="290" y="279" text-anchor="end" style="fill:var(--accent);font-weight:600">final: + season-matched baseline</text>
  </g>
  <!-- lollipop stems + dots ; muted, final in accent -->
  <g style="stroke:var(--border)">
    <line x1="300" y1="50" x2="606" y2="50"/><line x1="300" y1="95" x2="578" y2="95"/><line x1="300" y1="140" x2="538" y2="140"/><line x1="300" y1="185" x2="464" y2="185"/><line x1="300" y1="230" x2="408" y2="230"/><line x1="300" y1="275" x2="328" y2="275"/>
  </g>
  <g style="fill:#3a5a80">
    <circle cx="606" cy="50" r="7"/><circle cx="578" cy="95" r="7"/><circle cx="538" cy="140" r="7"/><circle cx="464" cy="185" r="7"/><circle cx="408" cy="230" r="7"/>
  </g>
  <circle cx="328" cy="275" r="8" style="fill:var(--accent)"/>
  <g style="font-size:11px;font-family:'JetBrains Mono',monospace;fill:var(--text-muted)">
    <text x="618" y="54">18.4%</text><text x="590" y="99">17.9%</text><text x="550" y="144">17.2%</text><text x="476" y="189">15.9%</text><text x="420" y="234">14.9%</text>
    <text x="343" y="279" style="fill:var(--accent);font-weight:600">13.5%</text>
  </g>
  <text x="470" y="330" text-anchor="middle" style="font-size:10px;fill:var(--text-faint)">median WAPE on winter cutoffs — lower is better</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">Winter median WAPE fell from 18.4% (the training-free projection) to 13.5% (final). The two largest steps both come from season-matching — the curves as features, then the season-matched projection as the baseline the model corrects.</figcaption>
</figure>

## Under the hood: the target and the weighting

The overview above hides the two decisions that took longest to get right.

**The target is a log-space correction, not a count.** The model predicts
$z = \log(1+y) - \log(1+b)$, the correction to a baseline $b$ (the season-matched
projection), and inverts it as $\hat y = \max(\exp(\hat z + \log(1+b)) - 1,\; A)$.
An earlier *ratio* target predicted $\tau = U/S$ — the remainder over the city's
expected scale — with sample weight $S$, which is elegant because
$\sum S\,|\hat\tau - \tau|$ is *exactly* WAPE's numerator: the L1 loss literally
is the metric. Both were close on the backtest; the log target won on the real
Azar 1404 data, most clearly at the long extrapolation that most resembles the
live task. Because L1 targets the conditional median and the back-transform is
monotone, returning from log space adds no bias.

**The weighting is deliberately *not* the metric.** Weighting each row by its
volume $y$ aligns the loss with WAPE perfectly — and spans a ratio of 444,000:1
across rows, leaving an *effective* sample of only 62,590 out of 1.6M training
rows. That throws away almost all the data to satisfy the metric. Weighting by
$\sqrt{1+y}$ instead raises the effective sample five-fold, and it won the backtest
outright (pooled WAPE 0.194 vs 0.218). Exact metric alignment turned out to be
worth less than the data it costs you.

**Why LightGBM, and why not deep learning.** Under an L1 objective LightGBM sets
each leaf to a *weighted median*, which a few very heavy rows can shift but not
dominate; XGBoost and CatBoost, whose leaves come from a gradient line-search,
diverged under the same heavy-tailed weights. And with roughly 63k effective
observations across two annual cycles, a zero-shot foundation model (TimesFM 2.5)
made the forecast 13.5% *worse* — it ranks Tehran above Qeshm for winter, because
it has never seen this country's calendar.

The 96 features fall into ten groups, each answering a different question about a
(city, night):

| Group | n | What it encodes |
| --- | ---: | --- |
| Booking state | 12 | known accrual, lead, completion curves, chain-ladder projections |
| Booking pace | 5 | searches added in the last 7 and prior 7 days, velocity, acceleration |
| City level & profile | 15 | 28/91/364-day volumes, daily rate, month & weekday indices, year-on-year |
| Geography & group | 5 | latitude, longitude, distance to Tehran, province, city group |
| Calendar | 20 | Persian & Hijri month/day, weekend & holiday flags, blocks, bridges |
| City clusters | 8 | seven multi-label tourism clusters plus a primary code |
| Lags | 7 | latest *complete* same-weekday demand and earlier weeks, same date last year |
| Rolling & trend | 12 | rolling means, volatility, EWMA, ratios, 28-day slope, year-on-year trend |
| Regime (HMM) | 6 | filtered states of a 3-state Gaussian HMM on demand anomalies |
| Season curves | 6 | the season-matched completion curves and booking pace |

Every feature reads only data available at its cutoff, and lags use the most
recent *complete* same-weekday date, never a fixed $t-7$ that would lie in the
future at long leads. City names and codes are never features — cities are
described by what they *are* and how they *behave*, so the model can generalise to
a city it has barely seen.

## Sharing information without gaming the metric

Those clusters (islands, Caspian, Gulf coast, industrial, historical, religious,
weekend-retreat) are *multi-label*, because real cities overlap — Isfahan is both
historical and industrial; Mashhad both historical and religious. They let a
sparse city borrow strength from similar ones **as model inputs**.

What they are *not* is a way to aggregate the output — the oldest trick on a WAPE
leaderboard. The same predictions for Azar 1403 score 0.339 at city level, 0.318
at province level, and **0.181 as a single national number**, not because a single
forecast improved but because errors cancel inside a group. We forecast every city
on its own; the brief penalises exactly this, and the 221 smallest cities
contribute only 1.7% of the total error anyway, so there is almost nothing to gain
by pooling them.

## Testing it honestly

The part I'm proudest of isn't the model, it's the evaluation. Every decision was
made on a **119-cutoff walk-forward backtest**: pick a forecast date, forecast the
next 30 days using only data available then, score against the demand that
actually materialised, and repeat every 3 days across a full year. A three-fold
validation we used early on *lied* — it favoured a feature set the 119-cutoff
backtest then showed was worse — so we threw it out and fixed a selection score in
advance (weighting winter, because Azar is winter, and the tail, because one bad
month is expensive).

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 700 340" role="img" aria-label="WAPE of each 30-day forecast across a year of backtests, final model versus the naive projection" style="width:100%;height:auto;max-width:680px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="360" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">A year of 30-day forecasts, backtested</text>
  <!-- axes -->
  <line x1="70" y1="290" x2="665" y2="290" style="stroke:var(--text-muted)"/>
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="62" y="73" text-anchor="end">50</text><text x="62" y="122" text-anchor="end">40</text><text x="62" y="171" text-anchor="end">30</text><text x="62" y="220" text-anchor="end">20</text><text x="62" y="269" text-anchor="end">10</text>
  </g>
  <text x="24" y="175" text-anchor="middle" transform="rotate(-90 24 175)" style="font-size:11px;fill:var(--text-muted)">WAPE (%)</text>
  <!-- Nowruz band -->
  <rect x="255" y="45" width="48" height="245" style="fill:var(--text-faint);opacity:0.08"/>
  <text x="279" y="60" text-anchor="middle" style="font-size:9px;fill:var(--text-faint)">Nowruz</text>
  <text x="480" y="60" text-anchor="middle" style="font-size:9px;fill:var(--text-faint)">12-day war in horizon</text>
  <!-- naive (grey) -->
  <polyline points="70,226.4 120,206.9 180,233.8 250,236.2 270,99.3 300,216.6 330,241.1 360,167.7 400,226.4 440,216.6 470,109.1 490,89.5 510,109.1 560,192.2 600,241.1 630,231.3 660,226.4" style="fill:none;stroke:var(--text-faint);stroke-width:1.8"/>
  <!-- model (accent) -->
  <polyline points="70,236.2 120,206.9 180,248.4 250,255.8 270,206.9 300,260.7 330,270.4 360,241.1 400,265.5 440,250.9 470,118.8 490,89.5 510,153.1 560,241.1 600,260.7 630,263.1 660,265.5" style="fill:none;stroke:var(--accent);stroke-width:2.2"/>
  <!-- x labels -->
  <g style="font-size:9px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="70" y="306" text-anchor="middle">2024-11</text><text x="230" y="306" text-anchor="middle">2025-01</text><text x="330" y="306" text-anchor="middle">2025-03</text><text x="450" y="306" text-anchor="middle">2025-06</text><text x="560" y="306" text-anchor="middle">2025-08</text><text x="660" y="306" text-anchor="middle">2025-11</text>
  </g>
  <!-- legend -->
  <line x1="360" y1="330" x2="382" y2="330" style="stroke:var(--text-faint);stroke-width:1.8"/><text x="388" y="333" style="font-size:11px;fill:var(--text-muted)">naive projection</text>
  <line x1="500" y1="330" x2="522" y2="330" style="stroke:var(--accent);stroke-width:2.2"/><text x="528" y="333" style="font-size:11px;fill:var(--text-muted)">final model</text>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">The model tracks the naive projection on calm horizons and pulls away after shocks and seasonal turns. Around Nowruz its error peaks near 22% where the projection reaches 44%. The stubborn spike in early summer is the horizon containing a 12-day war — a one-off nothing before the cutoff could predict.</figcaption>
</figure>

Backtest result: **median WAPE 0.143**, winter median **0.135**, beating the best
training-free projection on **92%** of cutoffs. But a backtest can flatter you, so
the real test was replaying the exact task one year earlier — forecast on the
equivalent date for all of **Azar 1403**, score on complete demand:

| Forecast | WAPE | accuracy | total-demand bias |
| --- | --- | --- | --- |
| **Final model** | **0.170** | **83.0%** | +0.3% |
| Naive season-matched projection | 0.171 | 82.9% | −1.3% |
| Naive year-round projection | 0.204 | 79.6% | −13.5% |
| Same weekday last year | 0.354 | 64.6% | −0.1% |
| Accrual only (ŷ = A) | 0.702 | 29.8% | −70.2% |

83.0% accuracy, total demand within 0.3%, the first week within 5%, and — the
thing Jabama actually cares about — **82% of city-level demand spikes flagged a
month ahead**, when live searches would show them far too late to act on.

## Where the error lives

The error isn't spread evenly. The Caspian region — 115 towns, more than half of
all demand — carries most of it, so we diagnosed it on its own:

| City group | cities | share of demand | backtest WAPE | replay WAPE |
| --- | ---: | ---: | ---: | ---: |
| Caspian region | 115 | 53.5% | 0.182 | 0.255 |
| Touristic islands | 6 | 12.5% | 0.095 | 0.084 |
| Industrial (Tehran, Karaj) | 2 | 10.6% | 0.127 | 0.084 |
| Religious (Mashhad) | 1 | 8.0% | 0.113 | 0.100 |
| Weekend retreats | 6 | 7.6% | 0.236 | 0.149 |
| Historical (Isfahan, Kashan) | 2 | 4.6% | 0.154 | 0.172 |
| Other small towns | 178 | 2.5% | 0.443 | 0.333 |

The Caspian error turned out to be a *weekday-shape* problem, not a level one: in
the replay the region's monthly total was within 1.5%, but early-week nights were
over-forecast (Monday +27%) and Thursdays under-forecast (−13%). Two measured
mechanisms explain it. Winter Caspian trips are far more weekend-heavy than the
year-round pattern the model's weekday index assumes — Thursday/Friday is 2.07× a
weekday in Azar against 1.35× year-round — and weekend check-ins book later (32% of
a Thursday's searches have arrived a week out, against 41% for a weekday). Weather
is *not* the driver: day-to-day regional error correlates 0.02 with realised rain
or temperature. Tellingly, giving the model this weekday information as extra
features didn't fix it; only rebuilding the *baseline* did — the same lesson as
season-matching.

## What the model actually leans on

Running exact TreeSHAP on the live forecast rows shows the model doesn't so much
predict a number as **arbitrate between projections**. Its leading features, by
demand-weighted contribution, are dominated by season-matched booking state:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 700 360" role="img" aria-label="Top feature contributions by SHAP, dominated by season-matched booking-state features" style="width:100%;height:auto;max-width:680px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="350" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Share of the model's adjustments, by feature (top 10 of 96)</text>
  <!-- bars: x from 250, scale 8.5% -> ~400px => 47px/% -->
  <g style="font-family:'JetBrains Mono',monospace;font-size:10px">
    <!-- rows at y=48,76,...,48+9*30=318 (step 30) -->
    <text x="242" y="52" text-anchor="end" style="fill:var(--text-muted)">naive_total_city_season</text>
    <rect x="250" y="41" width="400" height="15" style="fill:#e8a33d"/><text x="658" y="53" style="fill:var(--text-muted)">8.5%</text>
    <text x="242" y="82" text-anchor="end" style="fill:var(--text-muted)">naive_over_scale_season</text>
    <rect x="250" y="71" width="301" height="15" style="fill:#e8a33d"/><text x="559" y="83" style="fill:var(--text-muted)">6.4%</text>
    <text x="242" y="112" text-anchor="end" style="fill:var(--text-muted)">A_share_of_vol28</text>
    <rect x="250" y="101" width="212" height="15" style="fill:#3a5a80"/><text x="470" y="113" style="fill:var(--text-muted)">4.5%</text>
    <text x="242" y="142" text-anchor="end" style="fill:var(--text-muted)">remaining_frac_season</text>
    <rect x="250" y="131" width="207" height="15" style="fill:#e8a33d"/><text x="465" y="143" style="fill:var(--text-muted)">4.4%</text>
    <text x="242" y="172" text-anchor="end" style="fill:var(--text-muted)">naive_total_city</text>
    <rect x="250" y="161" width="202" height="15" style="fill:#3a5a80"/><text x="460" y="173" style="fill:var(--text-muted)">4.3%</text>
    <text x="242" y="202" text-anchor="end" style="fill:var(--text-muted)">vol_28</text>
    <rect x="250" y="191" width="202" height="15" style="fill:var(--text-faint)"/><text x="460" y="203" style="fill:var(--text-muted)">4.3%</text>
    <text x="242" y="232" text-anchor="end" style="fill:var(--text-muted)">f_city_season</text>
    <rect x="250" y="221" width="193" height="15" style="fill:#e8a33d"/><text x="451" y="233" style="fill:var(--text-muted)">4.1%</text>
    <text x="242" y="262" text-anchor="end" style="fill:var(--text-muted)">naive_over_scale</text>
    <rect x="250" y="251" width="193" height="15" style="fill:#3a5a80"/><text x="451" y="263" style="fill:var(--text-muted)">4.1%</text>
    <text x="242" y="292" text-anchor="end" style="fill:var(--text-muted)">rate_over_A</text>
    <rect x="250" y="281" width="150" height="15" style="fill:#3a5a80"/><text x="408" y="293" style="fill:var(--text-muted)">3.2%</text>
    <text x="242" y="322" text-anchor="end" style="fill:var(--text-muted)">dow</text>
    <rect x="250" y="311" width="141" height="15" style="fill:#1a9e9a"/><text x="399" y="323" style="fill:var(--text-muted)">3.0%</text>
  </g>
  <!-- legend -->
  <g style="font-size:10px;fill:var(--text-muted)">
    <rect x="250" y="340" width="11" height="11" style="fill:#e8a33d"/><text x="266" y="350">season-matched</text>
    <rect x="360" y="340" width="11" height="11" style="fill:#3a5a80"/><text x="376" y="350">booking state</text>
    <rect x="465" y="340" width="11" height="11" style="fill:var(--text-faint)"/><text x="481" y="350">city level</text>
    <rect x="548" y="340" width="11" height="11" style="fill:#1a9e9a"/><text x="564" y="350">calendar</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">Six of the top eight features are season-matched booking-state or scale features. On average the model moves the baseline by only about ±14% — the baseline does the work, and the features decide the correction.</figcaption>
</figure>

The interesting part is that several leading features are three different
*projections of the same night's total*, and their disagreement is the signal. For
Qeshm, a Thursday 20 days out with 9,118 searches already logged:

| Projection of the night's total | share searched | implied total |
| --- | ---: | ---: |
| National year-round curve | 17.4% | 52,300 |
| City year-round curve | 33.1% | 27,500 |
| City season-matched curve (baseline) | 26.5% | 34,300 |
| **Final forecast** | — | **36,500** |

City-against-national says Qeshm books far earlier than the country (island trips
need flights); season-against-year-round says this winter books ~20% later than
Qeshm's own habit. The model starts from the season-matched projection and adds
about 6% for a strong Thursday in the island high season. That's the whole model
in one row: pick the right prior, then nudge.

## What didn't work

A result that only reports its wins isn't a result. Everything below was rejected
on the same backtest, on evidence, not taste:

| Idea | Outcome |
| --- | --- |
| A pretrained time-series foundation model (TimesFM 2.5, zero-shot) as prior | Selection score 13.5% *worse*; with two annual cycles it ranks Tehran above Qeshm for winter and misses the geography |
| Weather features | Day-to-day regional error had correlation 0.02 with realised rain/temperature — not the driver |
| A separate national daily model, city forecasts reconciled to it | Worse at national totals than just summing the city forecasts (0.115 vs 0.105) |
| Removing "dead" (zero-importance) features | 5–7% *worse* — with a small effective sample, inert columns regularise by dilution |
| Season-and-weekday curves as *extra features* | Barely moved; the same information worked only once built into the baseline |
| XGBoost, CatBoost | Diverged under the heavy-tailed volume weights; LightGBM's weighted-median leaves held up |

The lesson that repeats across every project on this blog: **measure the decision,
not the intuition.** "Dead" features helped. A foundation model hurt. The tidy
national model lost to a plain sum. You only learn that by scoring it.

And five silent bugs — none of which raised an error — changed results before we
caught them by reading raw outputs: a floor-vs-truncation bug shifted every lunar
holiday by two days; pandas category codes mapped the same Persian month to
different integers in training and test; a seasonal index defaulted to 0 instead
of 1 and inflated the target a hundredfold at early cutoffs. The common thread was
**a quantity meaning different things in training and test** — which became a rule:
every feature is either scale-free or ships with a coverage indicator.

## Turning the forecast into action

The judges were half business, half technical, and Jabama's two real problems —
running out of rentals when demand spikes, and pricing to match demand — both
reduce to one question: *where and when will demand spike, and by how much?* Since
55% of a night's searches arrive in its final week, a live dashboard sees a spike
too late to add supply or reprice; a month-ahead forecast is the only early signal.
Three uses fall straight out of the model:

- **A spike watchlist per city, 2–4 weeks ahead** — on the replay it flagged 82% of
  real spikes a month in advance — to prompt hosts to open blocked dates where
  demand will outrun listings.
- **A demand index for every city and night** (the forecast over the city's typical
  day) as the demand side of price recommendations: up on forecast peaks,
  discounted on forecast dips like mid-week or Yalda.
- **A daily re-run.** Accuracy isn't flat across the horizon — it climbs sharply as
  a date approaches and more of its demand becomes known:

<figure style="margin:1.75rem 0">
<svg viewBox="0 0 640 280" role="img" aria-label="Forecast accuracy rises from about 73 percent at 22 to 30 days ahead to 95 percent within the next week" style="width:100%;height:auto;max-width:560px;display:block;margin:0 auto;font-family:'Inter',sans-serif">
  <text x="320" y="20" text-anchor="middle" style="font-size:13px;fill:var(--text-muted)">Accuracy rises as the date approaches</text>
  <!-- axes: accuracy 60-100%, y 230(60)->50(100) => 4.5px/% -->
  <line x1="90" y1="230" x2="600" y2="230" style="stroke:var(--text-muted)"/>
  <g style="font-size:10px;fill:var(--text-faint);font-family:'JetBrains Mono',monospace">
    <text x="82" y="54" text-anchor="end">100%</text><text x="82" y="144" text-anchor="end">80%</text><text x="82" y="234" text-anchor="end">60%</text>
  </g>
  <text x="30" y="140" text-anchor="middle" transform="rotate(-90 30 140)" style="font-size:11px;fill:var(--text-muted)">forecast accuracy</text>
  <!-- bars: days 1-7 94.9, 8-14 86.6, 15-21 80.3, 22-30 72.7. h=(acc-60)*4.5 -->
  <rect x="120" y="72.0" width="90" height="158" style="fill:var(--accent)"/>
  <rect x="240" y="112.3" width="90" height="117.7" style="fill:#3a5a80"/>
  <rect x="360" y="138.7" width="90" height="91.4" style="fill:#3a5a80"/>
  <rect x="480" y="171.9" width="90" height="58.2" style="fill:var(--text-faint)"/>
  <g style="font-size:11px;font-family:'JetBrains Mono',monospace;fill:var(--text-muted)">
    <text x="165" y="64" text-anchor="middle">95%</text><text x="285" y="104" text-anchor="middle">87%</text><text x="405" y="131" text-anchor="middle">80%</text><text x="525" y="164" text-anchor="middle">73%</text>
  </g>
  <g style="font-size:11px;fill:var(--text-muted)">
    <text x="165" y="248" text-anchor="middle">days 1–7</text><text x="285" y="248" text-anchor="middle">8–14</text><text x="405" y="248" text-anchor="middle">15–21</text><text x="525" y="248" text-anchor="middle">22–30</text>
    <text x="345" y="270" text-anchor="middle" style="font-size:10px;fill:var(--text-faint)">how far ahead the check-in date is</text>
  </g>
</svg>
<figcaption style="font-family:var(--font-sans);font-size:0.82rem;color:var(--text-faint);text-align:center;margin-top:0.6rem;line-height:1.5">Replay accuracy by horizon window: ~73% for the far end (days 22–30, where under 17% of demand has been searched) rising to ~95% for the coming week. Re-running daily means every date is eventually forecast at its most accurate.</figcaption>
</figure>

## Where it's weakest

- **Long leads carry the error.** 74% of the absolute error falls in days 15–30
  of the horizon, where under 17% of demand has been searched — those nights rest
  almost entirely on the learned prior.
- **Peaks are under-called by design.** An L1 objective targets the median, so the
  tallest Thursdays come in ~9% low. For supply planning an upper quantile would
  be more useful than the median — the same model with a quantile objective gives
  it (future work).
- **Two years of history.** Each calendar position has been seen twice, so a
  one-off event can masquerade as a seasonal effect. No amount of modelling
  recovers the 12-day war or a single unexplained 1.8× Thursday.

Expected accuracy on the live month: roughly **81–85%**. Second place, and the
part I'd defend hardest is that the number is honest — it's the combination of a
year of backtests, a full-task replay, and an out-of-sample check on the real
target month, not a single hopeful figure.
