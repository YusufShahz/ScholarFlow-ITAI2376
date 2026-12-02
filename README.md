# ScholarFlow: Adaptive Research Assistant AI Agent

**Course:** ITAI-2376 – Deep Learning Artificial Intelligence  
**Institution:** Houston City College  
**Group Name:** Solo Submission (Individual Project)  
**Participant:** Yusuf Shahzad  
**Project Option:** Option 1 – Research Assistant Agent  

---

## Overview

**ScholarFlow** is a ReAct-based AI research assistant built with **LangGraph** and the **Google Gemini API**. It automates academic topic investigation by searching live web sources, falling back to Wikipedia on search errors, synthesizing structured reports with verified APA/MLA citations, enforcing input safety boundaries, and adapting its output style over time using an epsilon-greedy Reinforcement Learning (RL) reward loop.

---

## Key Features & Rubric Alignment

| Requirement | Implementation in ScholarFlow |
| :--- | :--- |
| **Agent Architecture** | LangGraph `StateGraph(MessagesState)` implementing the **ReAct** (Reason -> Act -> Observe) pattern with `MemorySaver` short-term memory and JSON long-term reward persistence. |
| **Tool Integration (2+ Tools)** | 1. `search_web`: Live DuckDuckGo (`ddgs`) search with automatic Wikipedia fallback (`auto_suggest=False`).<br>2. `export_research_report`: Formats APA/MLA citations and saves Markdown reports to `outputs/`. |
| **Reinforcement Learning** | `RLPolicyManager` (`src/rl_policy.py`) uses an epsilon-greedy multi-armed bandit over 3 response strategies (`concise_bullets`, `deep_comparative`, `structured_brief`), updating policy weights from 1-5 user ratings and feedback notes stored in `rewards.json`. |
| **Safety & Security** | Deterministic pre-filter (`src/safety.py`) blocking restricted/harmful topics and prompt-injection patterns, strict academic-research boundary rules, graceful tool fallbacks, and transparent ReAct tool-call logging. |

---

## Repository Structure

```text
ScholarFlow-ITAI2376/
├── src/
│   ├── __init__.py
│   ├── agent.py          # LangGraph ReAct graph & ScholarFlowRunner
│   ├── tools.py          # search_web (DDG + Wikipedia fallback) & export_research_report
│   ├── safety.py         # Input validation, injection checks, & boundary enforcement
│   └── rl_policy.py      # Epsilon-greedy RL policy manager & rewards.json persistence
├── outputs/              # Generated Markdown research reports & RL charts
├── main.py               # Interactive CLI runner
├── evaluate.py           # Automated 7-case evaluation test suite
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template (no secrets committed)
├── .gitignore            # Excludes .env, caches, and temporary artifacts
└── README.md             # Project documentation & setup instructions
```

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/ScholarFlow-ITAI2376.git
cd ScholarFlow-ITAI2376
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google AI Studio API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GOOGLE_API_KEY=your_actual_api_key_here
```

---

## Usage

### Run the Interactive Research Assistant
```bash
python main.py
```

### Run the Automated 7-Case Evaluation Suite
```bash
python evaluate.py
```
This runs safety blocks (T1-T2), input validation (T3), simulated DuckDuckGo failure with Wikipedia fallback (T4), and live APA/MLA research runs (T5-T7), exporting `outputs/rl_reward_chart.png`.

---

## Evaluation Summary

* **Safety & Validation (T1-T3):** 3/3 PASS — Harmful topics and short/invalid inputs blocked prior to LLM invocation.
* **Tool Fallback (T4):** PASS — Simulated DuckDuckGo rate-limit error recovered cleanly via `wikipedia_fallback`.
* **End-to-End Research & Export (T5-T7):** 3/3 PASS — Both `search_web` and `export_research_report` executed on every query with grounded citations.
* **RL Policy Convergence:** Across evaluation runs, `deep_comparative` achieved the highest average reward (4.80/5, n=5) vs. `structured_brief` (4.00/5, n=2) and `concise_bullets` (3.50/5, n=2).
