# AlertSense: AI alert triage for cloud infrastructure

## How to work with me (Clive)
- I'm a 2nd-year Systems Design Engineering student. Explain in plain, simple language. No em dashes or semicolons.
- Go one step at a time. Before each step, say in 1 to 2 sentences what it does and why.
- Keep code simple and readable. Small files, clear names, comments on anything non-obvious.
- Every command goes in its own code block.
- After each finished step, tell me how to check it worked (a command to run or something to look at).
- Commit to git after each working step with a clear message.
- Never commit secrets. API keys go in a `.env` file that is in `.gitignore`.
- Never make up results. Every number in the README or results must come from a real run.
- At the end of each week, write docs/week-N-notes.md explaining in plain, simple language what was built, why each choice was made, what the results were, and likely interview questions with answers.

## The story (why this project)
At my co-op I handled high-CPU monitoring alerts on load balancers by hand: open graphs, run commands, decide if the alert was real or false, then close it or escalate. Many were false alarms. This project builds a tool that does that first pass automatically.

**Rule: use NO data, configs, hostnames, client names, runbooks or screenshots from my employer.** Only public data and public docs.

## What it does
1. Streams server metrics (CPU, memory, network).
2. An ML model flags anomalies (real problems vs normal spikes).
3. For each alert, an LLM triage agent looks at the metric window, searches a small library of public troubleshooting docs (RAG), and returns: real or false alarm, likely cause, next steps, and cited sources.
4. A live dashboard shows metrics, alerts and triage notes as they happen.
5. An evaluation report measures the detector and the triage.

## Data
- Metrics: Numenta Anomaly Benchmark (NAB) on GitHub. Use the realAWSCloudwatch CPU utilization series and NAB's labels as ground truth.
- RAG docs: 20 to 50 public troubleshooting docs (Linux performance, public cloud monitoring guides).

## Tech stack
Python, pandas, scikit-learn, PyTorch, FastAPI, WebSockets, small React or Next.js dashboard, Azure OpenAI or OpenAI API, embeddings with FAISS or Chroma, Docker, Azure (Container Apps or App Service), GitHub Actions.

## Build phases (target: done by about Dec 28, 2026)
### Week 1: data and baseline
- Repo set up, project structure, README stub.
- Load NAB data, explore and plot it.
- Baseline detectors: rolling z-score and Isolation Forest.
- Measure precision, recall and F1 against NAB labels. Save results to `results/`.

### Week 2: PyTorch model and live service
- PyTorch model (LSTM or 1D autoencoder) that scores how unusual each window is.
- Results table comparing it to the baselines.
- FastAPI service that replays a metric stream and pushes points and alerts over WebSocket.
- Simple live dashboard.

### Week 3: LLM triage with RAG
- Collect public docs, chunk, embed, store.
- Triage agent: input = alert + metric window. Output = structured JSON (verdict, cause, next steps, sources).
- Show triage notes on the dashboard.

### Week 4: eval, deploy, polish
- Triage eval set of about 50 alert scenarios with expected verdicts. Measure accuracy and how often the cited sources support the answer.
- Dockerize, deploy to Azure, GitHub Actions for tests.
- README: problem, demo GIF, architecture diagram, results tables, how to run.
- Draft 3 resume bullets using only real measured numbers.

## Must-haves
Baseline vs PyTorch comparison with real metrics, live dashboard, LLM triage with RAG, eval numbers, Azure deploy, strong README.

## Nice-to-haves
GitHub Actions CI, cost per triage, latency numbers, alert grouping.
