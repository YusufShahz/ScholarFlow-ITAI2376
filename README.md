# ScholarFlow — Adaptive Research Assistant

**Course** — ITAI-2376 Capstone  
**Institution** — Houston City College  
**Group name** — Solo Submission (Individual Project)  
**Participant** — Yusuf Shahzad  
**Project option** — Option 1, Research Assistant Agent

ScholarFlow turns an academic question into a Markdown research brief. It retrieves multiple sources when available, screens them for relevance and publisher type, and exports an APA- or MLA-style bibliography.

[Open the notebook in Google Colab](https://colab.research.google.com/github/YusufShahz/ScholarFlow-ITAI2376/blob/main/ScholarFlow_ITAI2376.ipynb)

## Setup

Use Python 3.11 or newer, or run the notebook in Colab.

```bash
git clone https://github.com/YusufShahz/ScholarFlow-ITAI2376.git
cd ScholarFlow-ITAI2376
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
cp .env.example .env
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

For live research, set `GOOGLE_API_KEY` in `.env`, or add it to Colab Secrets. The default model is `gemini-3.1-flash-lite`. Set `GEMINI_MODEL` to another model available to your key that supports tool calling if needed. Keep your key in local configuration or Colab Secrets. Run the CLI and enter a research topic.

```bash
python main.py
```

Try “Compare supervised and unsupervised learning in APA format” or “Explain transformer attention in MLA format.” The CLI prints the search providers, tool names, and saved file path. Generated reports go to `outputs/runs/`. Enter a 1–5 rating to update the response strategy. Your optional notes and scores are kept locally in `rewards.json`.

## Architecture and rubric coverage

| Requirement | Implementation |
| --- | --- |
| Input processing | `src/safety.py` checks type, length, restricted topics, and common instruction-override phrases before calling Gemini. Search tool inputs go through the same checks. |
| Reasoning and memory | `src/agent.py` runs a LangGraph ReAct loop. Gemini chooses a search, reads the result, and can refine a failed search or summarize the evidence. The graph retains conversation messages by thread during a session. The exporter uses the source inventory from the current turn. |
| Output generation | The model drafts the research brief. The runner passes the draft and retrieved sources to the exporter and displays the same Markdown it saves. |
| External tools | `search_web` queries DuckDuckGo through DDGS after validation. On failure or an empty response it queries Wikipedia and returns up to three summaries. The model reads the structured results. The runner calls `export_research_report` after synthesis. It uses retrieved URLs, formats references, and returns the filename or a write error. |
| Source evaluation | Results are deduplicated by URL and ranked by topic-keyword overlap. Publisher labels flag government or university domains, research or preprint links, community-edited overviews, and sources that need manual review. Gemini is prompted to compare evidence and state gaps. |
| Reinforcement learning | `src/rl_policy.py` uses an epsilon-greedy bandit across concise bullets, comparative analysis, and structured brief formats. When exploiting, it selects the format with the highest average user rating. Ratings persist across sessions. Free-text notes are stored for review. |
| Safety and transparency | The assistant is scoped to public academic research. Its instructions treat retrieved snippets as untrusted, keep private information out of search queries, and prohibit harmful or personalized medical and legal assistance. The CLI shows what tools ran and reports a failure when it cannot retrieve evidence or save the output. |

Publisher labels and term overlap are heuristics. Keyword screening catches common patterns. For coursework, open the original sources and confirm the authors, dates, and claims before using the bibliography. Search snippets may omit that metadata, so the exported references are APA- or MLA-style drafts.

## Evaluation

| Command | What it checks |
| --- | --- |
| `python evaluate.py` | Offline checks with mocked Gemini and search providers. Covers input screening, Wikipedia fallback, total search failure, APA and MLA file exports with deduplicated current-turn citations, and feedback persistence and selection. |
| `python evaluate.py --live` | Three live requests checking report creation, style, and citations from the search results. Requires a Gemini key and access to public search providers. |

The historical outputs in `outputs/` came from the original notebook. Its reward chart used simulated ratings to exercise the policy. It illustrates the mechanism and does not measure actual user preference. The revised evaluation does not write test ratings to your real feedback history.

## Submission checklist

- **Source code** — Submit this GitHub link. If submitting a ZIP instead, use `FN_Code_NameOfStudent_Group_ITAI2376.zip`.
- **Proposal** — 3–4 page PDF named `FN_Proposal_NameOfStudent_Group_ITAI2376.pdf`.
- **Final report** — 5–7 page PDF named `FN_Report_NameOfStudent_Group_ITAI2376.pdf`.
- **Demo** — 3–5 minute MP4 named `FN_Demo_NameOfStudent_Group_ITAI2376.mp4`.

Use the submitting student's name and course-assigned group in the filename placeholders. Include the group name and all participant names on each title page or in the opening section or credits. The handout lists conflicting due dates. Confirm the active dates in the course portal.
