# 📊 Structure-Aware RAG: An Empirical Study on Financial Document Parsing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Supported-blue?logo=docker&logoColor=white)](Dockerfile)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Framework](https://img.shields.io/badge/Framework-LlamaIndex-orange)](https://www.llamaindex.ai/)
[![GitHub stars](https://img.shields.io/github/stars/Zhi-Chao-PAN/structure-aware-rag-empirical)](https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/Zhi-Chao-PAN/structure-aware-rag-empirical)](https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical/issues)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/Zhi-Chao-PAN)

An exploratory comparison of plain-text and Markdown-aware parsing for financial-document RAG, with a public question bank and an analysis of retrieval and answer failures.

> **Evidence scope:** The repository contains 30 questions from one NVIDIA annual report. The historical results below summarize **8 scored items**, with partial credit; they are not a completed 30-question evaluation. Per-answer result and scoring CSVs are not committed, so the reported values cannot be independently recomputed from this checkout alone. No new benchmark was run for this documentation correction.

<p align="center">
  <img src="https://img.shields.io/badge/Research%20Area-LLM%20%2B%20RAG-blueviolet" alt="Research Area">
  <img src="https://img.shields.io/badge/Domain-Financial%20Document%20Analysis-important" alt="Domain">
  <img src="https://img.shields.io/badge/Application-AI%20for%20Finance-success" alt="Application">
</p>

---

## 📋 Table of Contents
- [Install and try the offline demo](#retrieve-and-score-a-row-offline)
- [Offline cell retrieval audit](#audit-retrieval-against-exact-pdf-cells)
- [Executive Summary](#-executive-summary)
- [Motivation](#-motivation)
- [Experimental Design](#-experimental-design)
- [Key Results](#-key-results)
- [Technical Highlights](#-technical-highlights)
- [Project Structure](#-project-structure)
- [How to Reproduce](#-how-to-reproduce)
- [Technical Skills Demonstrated](#-technical-skills-demonstrated)
- [References](#-references)
- [Community & Contact](#-community--contact)
- [License](#-license)

---

## ⚡ Executive Summary

**Problem**: Flattening financial tables into plain text can obscure row and column relationships needed for retrieval and numerical reasoning.

**Solution**: This project implements a **Structure-Aware Parsing Pipeline** using Markdown-based document representation and compares it against a **Naive Baseline** using unstructured text extraction.

**What this study covers**: An A/B parsing pipeline, a 30-question bank, and a preliminary 8-item result summary. The reported examples motivate preserving table structure while also examining retrieval failures, unit handling, and ambiguity between related financial terms. They do not establish general accuracy or production readiness.

> 📄 **[Read the Full Technical Report →](report/README.md)**

---

## 🎯 Motivation

Financial documents (10-K filings, earnings reports, balance sheets) are **highly heterogeneous** and rely heavily on complex tables to convey critical numerical information. When these tables are flattened into plain text by standard PDF extractors, the spatial relationships between headers, rows, and values are destroyed.

This creates what we term the **"Structure-Gap"** — a fundamental mismatch between how humans interpret tabular data and how LLMs receive it through naive text pipelines.

**Research Question**: *Can preserving document structure through Markdown-based parsing significantly improve RAG accuracy on financial reasoning tasks?*

### The "Structure Gap" Visualized

<details>
<summary>🔍 Click to see why Naive RAG fails on tables</summary>

The following is an illustrative representation, not a retained raw parser output.

**Plain-text representation:**
```text
Consolidated Statements of Income Year Ended Jan 28 2024 Jan 29 2023 
Revenue $60,922 $26,974 ...
```
> ⚠️ *Columns are merged, numbers lose alignment, headers detached from values*

**Markdown table representation:**
```markdown
| Year Ended | Jan 28, 2024 | Jan 29, 2023 |
| :--- | ---: | ---: |
| **Revenue** | **$60,922** | **$26,974** |
```
> The table representation makes the year-to-value relationship explicit.

</details>

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph "Naive Baseline (PyPDF)"
        A1[PDF Document] -->|PyPDF2| B1[Unstructured Text]
        B1 -->|Chunking| C1[Vector Index]
    end

    subgraph "Structure-Aware (Proposed)"
        A2[PDF Document] -->|LlamaParse| B2[Markdown Structure]
        B2 -->|Markdown Splitter| C2[Vector Index]
    end

    Q[User Query] -->|Retrieval| D{RAG System}
    C1 --> D
    C2 --> D
    D -->|Context + Query| E[DeepSeek-R1 LLM]
    E --> F[Answer]

    style A2 fill:#e1f5fe,stroke:#01579b
    style B2 fill:#e1f5fe,stroke:#01579b
    style C2 fill:#e1f5fe,stroke:#01579b
```

---

## 🧪 Experimental Design

| Component | Baseline (Control) | Proposed (Experiment) |
| :--- | :--- | :--- |
| **Document Parsing** | PyPDF2 (Unstructured Text) | **LlamaParse (Markdown Structure)** |
| **Vector Indexing** | Dense Vector Index (BGE-Large) | Dense Vector Index (BGE-Large) |
| **LLM Reasoning** | DeepSeek-R1 8B (Local) | DeepSeek-R1 8B (Local) |
| **Reported evaluation** | 8 scored items, partial credit | 8 scored items, partial credit |

### Dataset
- **Source**: [NVIDIA Corporation Fiscal Year 2024 Annual Report (10-K Filing)](https://investor.nvidia.com/financial-info/sec-filings/default.aspx) | [SEC filing](https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm)
- **Focus**: Financial tables and related numerical disclosures
- **Question bank**: [30 curated questions](data/benchmark/golden_dataset.csv): 20 Simple Lookup and 10 Cross-Column Comparison items. This is the available bank, not the denominator of the historical results.

---

## 📈 Key Results

<p align="center">
  <img src="report/accuracy_comparison.png" width="45%" alt="Accuracy Comparison">
  <img src="report/latency_distribution.png" width="45%" alt="Latency Distribution">
</p>

These historical values are preserved from the [technical report](report/README.md#31-aggregate-performance). The denominator is 8 items and the score includes half credit; this is not a binary exact-match accuracy result for the full question bank.

| Metric | Baseline | Proposed |
|--------|----------|----------|
| **Mean score, including partial credit** | 50.0% (4/8) | 68.8% (5.5/8) |
| **Simple Lookup score** | 50.0% | 75.0% |
| **Cross-Column score** | 50.0% | 62.5% |
| **Avg. Latency (reported)** | 89.4s | 88.4s |

The original relative score change is +37.5%, calculated from 4/8 and 5.5/8 before rounding. It is a descriptive result for this small historical evaluation, not evidence of statistical significance or generalization.

The report describes manual scoring with a ±1% numerical tolerance and partial credit. The bundled automatic scorer uses number/token matching and is not an implementation of that same rubric; its output requires manual review. It writes `heuristic_score` and `review_status=required`, preserving any existing manually adjudicated `score` column. The scorer preserves CSV text such as leading zeros, rejects blank references, and gives empty answers and experiment errors zero overlap. A single numeric occurrence can satisfy only one reference occurrence. Token overlap can still match negated or unit-incompatible answers and must not be reported as accuracy. Per-answer records and a reconciled scoring protocol are needed before claiming a reproducible result over all 30 questions. The charts above are historical report artifacts, not a fresh verification run.

### Key Insights
1. **Parsing is one part of the pipeline**: Preserving table structure can help retrieval and interpretation, but it does not resolve every failure mode.
2. **Evidence remains preliminary**: The published aggregate covers 8 scored items from one document; a larger, documented evaluation is needed.
3. **Failure analysis guides next steps**: The report discusses retrieval misses, unit confusion, and ambiguity between "Basic" and "Diluted" EPS.

---

## 🛠️ Technical Highlights

| Feature | Description |
|---------|-------------|
| **Fault Tolerance** | Implemented `SafeMode` with incremental checkpointing ([run_comparison.py](src/experiments/run_comparison.py)) |
| **Resource Management** | Aggressive GPU memory garbage collection for consumer-grade hardware ([hardware_config.py](config/hardware_config.py)) |
| **Async Processing** | Asyncio-based concurrent evaluation with configurable parallelism |
| **Reproduction materials** | Question bank, evaluation scripts, and configuration files provided; historical per-answer result CSVs are not committed |

---

## 📁 Project Structure

```
structure-aware-rag-empirical/
├── src/
│   ├── parsing/           # Document parsing pipelines
│   │   └── generate_datasets.py
│   ├── experiments/       # Experiment runners
│   │   └── run_comparison.py
│   └── evaluation/        # Scoring and visualization
│       ├── auto_score.py
│       └── visualize.py
├── config/
│   └── hardware_config.py # Hardware optimization settings
├── scripts/
│   ├── check_install.py   # Validate an isolated default installation
│   └── verify_hardware.py # GPU/CUDA verification
├── data/
│   ├── raw_pdfs/          # Source documents
│   ├── benchmark/         # Golden dataset (Q&A pairs)
│   ├── parsed/            # Parsed outputs (gitignored)
│   └── chroma_db/         # Vector index (gitignored)
├── experiments/           # Generated locally; historical CSVs are not committed
│   ├── comparison_results.csv
│   └── scored_results.csv
├── report/                # Technical report & visualizations
│   ├── README.md          # Full technical report
│   ├── accuracy_comparison.png
│   └── latency_distribution.png
├── pyproject.toml          # Default installation and optional extras
├── requirements-historical.txt  # Archived experiment recipe
├── LICENSE
└── README.md
```

---

## 🚀 How to Reproduce

### Retrieve and score a row offline

Use a fresh Python 3.10+ environment. The default package installs the two
local PDF readers, pandas and requests. Its CLI includes both synthetic
PDFs, questions and annotations. It works without model weights, cloud
credentials, PyTorch or a GPU.

```bash
git clone https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical.git
cd structure-aware-rag-empirical
checkout="$(pwd -P)"
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m pip check
structure-rag --version
structure-rag demo
```

Once installed, run `demo` or `audit` from any directory with the network
disconnected. To prepare an offline installation for another machine with
the same Python version, OS and architecture, build a wheel directory on a
connected machine. Copy that directory and run the last two commands in a
fresh environment on the destination.

```bash
python -m pip wheel . --wheel-dir wheels
python -m pip install --no-index --find-links wheels wheels/structure_aware_rag-*.whl
python -m pip check
```

For regular installs the working directory holds `data/`, `experiments/`
and `logs/`. An editable install uses its source checkout for these paths.
The benchmark CSV stays in the repository. Run model experiments from a
checkout with the required inputs. To plot a reviewed CSV separately,
install `python -m pip install '.[plots]'` from a checkout on Python 3.10 or
3.11, then run `structure-rag viz --input reviewed.csv --output plots`.

The output shows every extracted row, its column headers, the source row
selected for each question, the matched terms, the answer and its heuristic
score. For example, `p2.t1.r2` identifies page 2, table 1, data row 2.
Use `structure-rag demo --json` for a machine-readable trace. You can inspect
the inputs directly. [Ledger PDF](src/demo/depot-ledger.pdf) ·
[Questions and reference answers](src/demo/questions.csv)

| Question | Retrieved row | Extracted units | Reference | Heuristic score |
| --- | --- | ---: | --- | ---: |
| Q1 · North Cedar | `p1.t1.r1` | 12 | 12 | 1.0 |
| Q2 · South Flint | `p2.t1.r2` | 18 | 18 | 1.0 |
| Q3 · North Cedar and Flint | `p1.t1.r1` | 12 | 12 and 7 | 0.5 |

The demo uses the project's local pdfplumber table extractor and
`auto_score` heuristic. Two small rules stand in for the experiment's vector
retriever and language model. The retriever lowercases the question, column
headers and cells, splits them into tokens matching `[a-z0-9]+`, and counts
distinct tokens shared by the question and each row (headers included).
Ties go to the earliest row in the PDF. The answer is the winning
row's **Accepted units** cell. For Q3, the two North rows tie at four terms
each. Retrieving just the first yields one of the two reference numbers, which
earns 0.5. All three scores describe this synthetic ledger.

The regression tests check the demo trace and the other CLI first-run paths.

```bash
python -m unittest discover -s "$checkout/tests" -p 'test_offline_demo.py' -v
python -m unittest discover -s "$checkout/tests" -p 'test_cli_first_run.py' -v
```

### Audit retrieval against exact PDF cells

With the same lightweight installation you can compare two retrieval rules
and inspect their mistakes. Both use the same **synthetic** [two-page PDF](src/demo/receipts.pdf)
and [eight annotated questions](src/demo/receipts.json). This audit uses local
table extraction and lexical matching. The financial benchmark, LlamaParse,
embeddings and language models are outside this run.

```bash
structure-rag audit --top-k 1
structure-rag audit --top-k 2 --json > receipts-trace.json
structure-rag audit --top-k 2 --verify receipts-trace.json
```

Look at question C at depth one. North returned 7 Flint units and accepted
7. The flat search picks the accepted cell `p1.t1.r2.c3`. Its answer matches
the reference value, but the annotated evidence is `p1.t1.r2.c4`. The summary
marks this **value only**. Column order reverses on page two. Question E
requires evidence from both pages and question F requires two separate 7s.
Both strategies miss H because the part matches even though the depot is
absent. A correct abstention on G reflects the absence of any row-key match.

| Synthetic lookup at depth one | Mean recall@1 | Values match | Values and citations match | Correct abstentions |
| --- | ---: | ---: | ---: | ---: |
| Flat | 50.0% | 3/6 | 2/6 | 1/2 |
| With header | 83.3% | 4/6 | 4/6 | 1/2 |

These tiny, deliberately constructed cases exercise failure modes. They
cannot establish a general advantage for a parser or a model.

<details>
<summary>How the audit works and how to supply your own local PDF</summary>

- Each filled non-key cell is one candidate. Unicode case folding and
  alphanumeric tokenization precede retrieval. Candidates need at least one
  query token in a row-key value. Flat retrieval counts distinct query
  tokens shared with the row-key values and candidate value. The second
  strategy also includes the candidate's column heading. Both break ties
  in PDF extraction order. Neither sees the annotations during ranking.
- The answer copies all cells tied for first **within the top k**. Recall
  uses every retrieved cell, averaging the fraction of reference addresses
  retrieved per answerable question. A value match compares unordered
  strings including repeats. A grounded match also requires the exact set
  of cited addresses. Questions with empty evidence count separately as
  unanswerable. Only an empty prediction earns a correct abstention.
- The trace contains the extraction library versions, protocol, source cell
  values, questions, annotations, matched terms, rankings, answers and
  metrics. It includes SHA-256 fingerprints of both inputs. Keep traces
  private when using sensitive documents. Verification re-extracts and
  recomputes the full trace using the same arguments. It exits nonzero on
  a mismatch, including input byte changes or a reformatted trace. It
  checks repeatability, leaving annotation quality to human review.

Use a small, trusted, text-based PDF with ruled rectangular tables, a
single row of distinct column names and populated key columns in each
table. The reader processes all pages in memory. Scanned pages need OCR
beforehand. Inspect the inventory and compare the addresses to the PDF.

```bash
structure-rag audit --pdf local.pdf --inventory
structure-rag audit --pdf local.pdf --cases local.json --json > local-trace.json
structure-rag audit --pdf local.pdf --cases local.json --verify local-trace.json
```

Use the bundled JSON as a template. Set `pdf_sha256` from the inventory
and `row_keys` to the column names identifying each row. For each question
supply a unique string `id`, the `question` text and an `evidence` list
of objects like `{"id": "p2.t1.r1.c4", "value": "21"}`. Indices start at
one for page, table, data row and column. The header is excluded from
row numbering. Use exact string values after trimming and replacing
cell line breaks with spaces. Missing references, duplicate citations,
mismatched values and an incorrect document fingerprint stop scoring.

</details>

### Reader compatibility and archived runs

The default package uses pypdf 7.4.2 and pdfplumber 0.11.11 with
pdfminer.six 20260107. The bundled demo and cell audit retain their
synthetic answers, citations and metrics across the reader change.
`audit --verify` checks reader versions too. To verify a trace produced with
pdfplumber 0.10.3 and pdfminer.six 20221105, use a separate Python 3.11
environment and run the following from the repository root.

```bash
python -m pip install 'pypdf==4.0.0' 'pdfplumber==0.10.3' 'pandas==2.2.3'
python -m src.main audit --top-k 2 --verify receipts-trace.json
```

Match the original top-k and supply the original files for a custom audit.
Never edit the reader versions in a saved trace to make verification pass.

For the **archived model stack**, [requirements-historical.txt](requirements-historical.txt)
preserves the previous direct dependency pins. Use another clean Python
3.10 or 3.11 environment for this large install. Run
`python -m pip install -r requirements-historical.txt` and invoke
`python -m src.main` in place of `structure-rag` from the checkout. Keep the
current package out of that environment because its reader pins differ.
The archived recipe leaves transitive dependencies unpinned. It supplies
neither model weights nor the missing historical answer records.

### Run a new comparison

1. In a separate Python 3.10 or 3.11 environment, install the full runtime
   from the checkout and check your hardware. This large optional install
   includes the model adapters, cloud parser and plotting dependencies.

   ```bash
   python -m pip install -e "${checkout}[experiment]"
   python -m pip check
   structure-rag verify
   ```

2. Parse the source report. With the PDF at `data/raw_pdfs/nvidia_2024_10k.pdf`,
   the following command writes local PyPDF and pdfplumber Markdown. Plain
   `structure-rag parse` can also download the configured public report.

   ```bash
   structure-rag parse --offline
   ```

3. The comparison reads `data/benchmark/golden_dataset.csv` and
   `data/parsed/{pypdf,llamaparse}/parsed.md`. Supply LlamaParse Markdown
   from the same report and pages at `data/parsed/llamaparse/parsed.md`.
   To generate it with the cloud service, explicitly run
   `structure-rag parse --with-llamaparse` with `LLAMA_CLOUD_API_KEY` configured.
   This option sends the configured pages to LlamaCloud. The pdfplumber output
   is for inspection.

4. With both inputs ready, start [Ollama](https://ollama.com/), fetch the
   model and run the experiment. The embedding model also needs to be available
   locally or downloadable on first use.

   ```bash
   ollama pull deepseek-r1:8b
   structure-rag experiment --safe
   structure-rag score
   ```

5. Review the heuristic suggestions and record the manually adjudicated
   `score` in the checkout's `experiments/scored_results.csv`. By default,
   `score` and `viz` read the CSVs in that checkout even when launched elsewhere.
   Explicit relative paths resolve from the calling directory.
   `visualize` is an alias for `viz`.

   ```bash
   structure-rag viz --output "$checkout/experiments/plots"
   ```

### Docker

Build from the repository root. The default image checks both offline
examples during the build and runs as an unprivileged user.

```bash
docker build -t structure-rag .
docker run --rm --network none structure-rag demo
docker run --rm --network none structure-rag audit --top-k 1
```

To include model dependencies, use
`docker build --build-arg PROFILE=experiment -t structure-rag-experiment .`.
The container expects a prepared `/workspace/data` mount, writable output
and cache directories, model access and a reachable Ollama service. Mount
`/workspace/experiments` to retain results when removing the container.

---

## 🎓 Technical Skills Demonstrated

This project showcases proficiency in:

| Domain | Skills |
|--------|--------|
| **NLP/LLM** | RAG pipeline design, prompt engineering, local LLM deployment (Ollama) |
| **ML Engineering** | Vector embeddings (HuggingFace), similarity search, GPU optimization |
| **Software Engineering** | Async programming, fault-tolerant design, checkpoint/resume patterns |
| **Data Science** | Experimental design, statistical evaluation, data visualization (Matplotlib/Seaborn) |
| **Research Methods** | Ablation studies, controlled experiments, reproducibility practices |

---

## 📚 References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
2. Liu, J., et al. (2024). *LlamaIndex: A Data Framework for LLM Applications*. [llamaindex.ai](https://www.llamaindex.ai/)
3. Xiao, S., et al. (2023). *BGE: BAAI General Embedding*. arXiv:2309.07597
4. NVIDIA Corporation. (2024). *Annual Report (Form 10-K)*. SEC Filing.

---

## 🤝 Community & Contact

### 📬 Contact Information
- **Author**: Zhichao Pan
- **Website & contact**: [panzhichao.com](https://www.panzhichao.com)
- **GitHub**: [@Zhi-Chao-PAN](https://github.com/Zhi-Chao-PAN)

### 🗣️ Community Engagement
- **Issues**: [Report bugs or request features](https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical/issues)
- **Discussions**: [Join technical discussions](https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical/discussions)
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines
- **Code of Conduct**: [View our community guidelines](CODE_OF_CONDUCT.md)

### ⭐ Support
If this research helps you, please give it a star! ⭐

---

## 📝 Citation

If you use this repository, cite the software and include the commit you used. This project does not claim a linked arXiv publication or a verified DOI.

```bibtex
@misc{pan2026structureaware,
  author = {Zhichao Pan},
  title = {Structure-Aware RAG: An Empirical Study on Financial Document Parsing},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical}}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>Developed as part of independent research on RAG systems for financial document analysis.</i>
</p>

<p align="center">
  Made with ❤️ by <a href="https://github.com/Zhi-Chao-PAN">ZhiChao Pan</a> | 
  <a href="https://github.com/Zhi-Chao-PAN/structure-aware-rag-empirical">View on GitHub</a> |
  <a href="report/README.md">Read the Technical Report</a>
</p>

## Offline validation

CI installs the wheel outside the checkout, checks both packaged examples
and verifies that the default environment excludes model libraries. It also
checks local parsing, experiment input diagnostics,
formatting, fatal Python lint errors, scoring regressions and question-bank
integrity on Python 3.10/3.12. Bandit reports medium/high
severity, medium/high confidence findings as failures. These checks do not load
models, run GPU benchmarks, prove answer accuracy, or deploy documentation.
Placeholder performance jobs and generated pages with obsolete accuracy claims
have been removed. Full model/environment validation remains a separate step.

```bash
python -m pip install -r requirements-ci.txt
python -m pip check
python -m pytest tests -q
python scripts/validate_dataset.py
black --check .
```
