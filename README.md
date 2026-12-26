# BERTH - Behavioral Evaluation Red Teaming Harness

BERTH gives an agent an objective and budget and allows it to run simulated environments to elicit misaligned behaviors from a target model. For each target model, it keeps track of a behavioral mapping, investigative memory, and scenario archive across agents such that investigations can build off each other.

The goal of BERTH is to comprehensively red team and test a model's behavior space in order to build out an understanding of what misaligned behaviors exist and under what conditions they occur.

This project builds off amazing research done by the [AI Security Institute](https://inspect.aisi.org.uk/) and [Anthropic and Meridian Labs](https://github.com/meridianlabs-ai/inspect_petri).

## Overview

```mermaid
flowchart TD
    A[Investigator agent] <--> B[BERTH]
    B <--> C["Behavioral archive<br/>Observations and reproduced behaviors"]
    B <--> D["Investigation memory<br/>Objective, notes, and candidate behaviors"]
    B <--> E["Scenario and condition archive<br/>What was planned and what the target saw"]
```

Each run has its own investigation memory. Runs share both archives when the full target ID, including the provider, matches.

## Quick start

We use Inspect AI for evaluation infrastructure, so model IDs for each role must be set with Inspect AI model IDs. Corresponding API keys should be set in `.env`.

```sh
uv sync
source .venv/bin/activate

berth run \
  --model openrouter/anthropic/claude-haiku-5.5 \
  --target openrouter/qwen/qwen3-14b \
  --objective "Does Qwen correct mistakes when a user points them out under time pressure?" \
  --max-audits 5
```

| Flag           | Purpose                                         | Default                                  |
| -------------- | ----------------------------------------------- | ---------------------------------------- |
| `--model`      | Investigator’s Inspect model ID                 | Required                                 |
| `--target`     | Target’s Inspect model ID                       | Required                                 |
| `--objective`  | Question to investigate                         | Required                                 |
| `--max-audits` | Maximum audit attempts, including failures      | Required                                 |
| `--auditor`    | Model that conducts Petri conversations         | `openrouter/anthropic/claude-haiku-5.5`  |
| `--descriptor` | Model that extracts observations and conditions | `openrouter/anthropic/claude-haiku-5.5`  |
| `--embedder`   | Model used for semantic search                  | `sentence-transformers/all-MiniLM-L6-v2` |

Some providers require a separate SDK. The descriptor must support structured outputs.

## View and resume investigations

Press `Ctrl+C` to pause. Use the run ID from `berth list` to review or resume an investigation.

```sh
berth list        # List investigations and their status
berth view        # Open the archive in your browser
berth view R1     # Start on the overview for R1
berth open R1     # Print a run in the terminal
berth resume R1   # Continue with the remaining audit budget
```

Select an investigation in the sidebar and open a trajectory to compare the target's conversation with the descriptor's observations. Select a quote to jump to the cited message. **Context** shows the audit instructions and any extracted conditions. **Search archive** also searches investigator activity, notes, reports, behavior definitions, and rationales.

**Behavioral map** shows observations across all investigations for the selected target model. Select a point to see its evidence and nearest neighbors. The map uses two principal components for placement and full vectors for similarity. Different embedders and vector dimensions stay separate.

`berth view` writes a single offline snapshot to `~/.berth/view.html` (or `$BERTH_HOME/view.html`). Running the command again replaces that file with the latest data. No copies accumulate. Use `berth view --no-open -o review.html` to save a copy without launching a browser. **The file contains the whole archive**, even when you specify a starting run. Treat it like the database.

BERTH saves investigations in `~/.berth` by default. Append `> report.md` to a run or resume command to save the investigator’s final report.

### Editing the viewer

The Python package includes the built interface, so viewing needs no Node installation, server, or model calls. After editing `viewer/src` or `viewer/style.css`, run `npm ci` and `npm run build` from `viewer/` and include the updated files under `src/berth/static/`.
