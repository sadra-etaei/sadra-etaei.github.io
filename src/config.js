// ─── Edit this file to make the site yours ───────────────────────────────
// Everything personal lives here: name, bio, links, projects.

export const site = {
  name: 'Sadra Etaei',
  // Short one-liner shown under your name on the home page.
  tagline: 'AI researcher · founder of Amytis',
  // A couple of sentences about you, shown on the home page.
  intro: 'I like math , nlp , RL and I`m also interested in mechanistic interpretability and AI safety ',
  // A short "currently" note shown in the hero (set to null to hide).
  currentlyBuilding: { label: 'Amytis', url: 'https://amytis.ai' },
  // Longer bio for the About section on the home page.
  about: `I'm an Electrical engineering student studying in Shiraz university and an AI Researcher / Engineer  with a focus on  natural language processing, and reinforcement learning. I like building things from scratch  and writing about what I learn along the way.

I mostly like building intelligence and more than that I like seeing how that intelligence works.

Recently, I founded Amytis (amytis.ai), an AI learning platform that turns any topic — or your own notes, slides and lecture recordings — into a personal course of short lessons, with answers grounded in your own material.`,
  // Place your resume at public/resume.pdf (or change the filename here).
  resumeFile: 'resume.pdf',
  email: 'etaeisadra@gmail.com',
  links: [
    { label: 'GitHub', url: 'https://github.com/sadra-etaei' },
    { label: 'X', url: 'https://x.com/EtaeiSadra' },
    { label: 'LinkedIn', url: 'https://www.linkedin.com/in/sadra-etaei-143862350/' },
  ],
}

export const projects = [
  {
    title: 'Amytis',
    description:
      'an AI learning platform I founded in 2026 — give it a topic, or upload your notes, slides and lecture recordings, and it builds a personal course of short lessons with answers that cite their source',
    url: 'https://amytis.ai',
    tags: ['AI', 'edtech'],
    year: '2026',
  },
  {
    title: 'demand-forecasting',
    description:
      'a 2nd-place hackathon forecast of travel-search demand for 321 cities × 30 winter nights — a booking-curve / chain-ladder projection corrected by one global LightGBM, built on a leak-free 119-cutoff walk-forward backtest',
    url: 'https://github.com/sadra-etaei/demand_forecasting',
    tags: ['Forecasting', 'LightGBM'],
    year: '2026',
  },
  {
    title: 'diff-vector',
    description:
      'taking apart the narrow-finetuning "diff vector" from the activation-difference lens — is it just a topic bias term? Topic turns out to be a real but minority, and near causally-inert, component',
    url: 'https://github.com/sadra-etaei/diff-vector',
    tags: ['Interpretability', 'LLMs'],
    year: '2026',
  },
  {
    title: 'S-S finetuning',
    description:
      'a LoRA / rejection-sampling fine-tune of Qwen2.5-Math-1.5B on signals & systems problems, with a sympy-based verifier and a hard look at what actually moves an eval number',
    url: 'https://github.com/sadra-etaei/S-S_finetuning',
    tags: ['LoRA', 'fine-tuning'],
    year: '2026',
  },
  // {
  //   title: 'arithmetic-circuits',
  //   description:
  //     "reverse-engineered how Qwen2.5-0.5B adds two numbers — the attention heads that fetch digits, the MLPs that compute, and the model's most-significant-first carry",
  //   url: 'https://github.com/sadra-etaei/arithmetic_circuits',
  //   tags: ['Interpretability', 'LLMs'],
  //   year: '2026',
  // },
  {
    title: 'mini-gpt',
    description:
      'a decoder-only GPT built from first principles in PyTorch, trained on TinyStories — with KV caching for O(n) generation and a full sampling suite (temperature, top-k, top-p, beam search)',
    url: 'https://github.com/sadra-etaei/mini-gpt',
    tags: ['LLMs', 'GPT'],
    year: '2026',
  },
  {
    title: 'BERT',
    description:
      'a reimplementation of BERT',
    url: 'https://github.com/sadra-etaei/BERT',
    tags: ['NLP', 'pretraining'],
    year: '2026',
  },
  {
    title: 'img-transformer',
    description:
      'a reimplementation of the image transformer paper , implemented 2D local Attention and a vision transformer',
    url: 'https://github.com/sadra-etaei/img-transformer',
    tags: ['NLP', 'Image Generation','ViT'],
    year: '2026',
  },
  {
    title: 'mini-transformer',
    description:
      'a reimplementation of the Attention is all you need paper using pytorch ',
    url: 'https://github.com/sadra-etaei/mini-transformer',
    tags: ['Transformer', 'NLP'],
    year: '2025',
  },
  {
    title: 'char-lm',
    description: 'built a character level language model using an N-Layer LSTM in python',
    url: 'https://github.com/sadra-etaei/char-lm',
    tags: ['NLP','Language-modeling'],
    year: '2026',
  },
  {
    title: 'Word2vec',
    description: 'implemented Word2vec from scratch using python and numpy',
    url: 'https://github.com/sadra-etaei/word2vec',
    tags: ['NLP','Word embeddings'],
    year: '2026',
  },
  {
    title: 'GloVe',
    description: 'implemented GloVe from scratch using python and numpy',
    url: 'https://github.com/sadra-etaei/GloVe',
    tags: ['NLP','Word embeddings'],
    year: '2026',
  },
]
