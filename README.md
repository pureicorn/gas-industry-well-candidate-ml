# Predictive Well Candidate Selection — ML Decision Support System

[![Python CI](https://github.com/pureicorn/gas-industry-well-candidate-ml/actions/workflows/python-ci.yml/badge.svg)](https://github.com/pureicorn/gas-industry-well-candidate-ml/actions/workflows/python-ci.yml)

[Чекпоинт 3. Экономика LLM-пайплайна](gtm_costs/README.md) · [Замеры и расчёты](gtm_costs/RESULTS.md) · [График расходов](gtm_costs/budget.svg)

[Чекпоинт 2. Сборка контекста для LLM](gtm_context/README.md) · [Результаты по 34 запросам](gtm_context/RESULTS.md)

**Bachelor thesis project · Gas Industry · Business Analysis · ML · XAI · Decision Support**

A portfolio implementation of a **machine-learning decision-support module for selecting candidate wells for well interventions (ГТМ)**.

The thesis describes a project for automating the preliminary selection and ranking of wells using binary classification and explainable ML. The proposed module is designed as a decision-support tool: it recommends candidates and explains the factors behind the recommendation rather than replacing the domain expert.

## Project in one sentence

**Production well data → preprocessing → ML classification → candidate probability → ranking → SHAP explanation → decision support.**

## Why the project matters

The thesis identifies several bottlenecks in the existing process:

- large amounts of heterogeneous production data;
- delayed data updates;
- a high share of manual analysis;
- strong dependence on expert judgement;
- no automated mechanism for preliminary well-candidate selection.

The proposed solution moves the process toward proactive, data-driven support while keeping the final decision with the specialist.

## What I designed

The thesis covers more than model training. It includes:

- business-process analysis **AS IS / TO BE**;
- solution architecture and integration approach;
- data model / ERD;
- functional requirements;
- user-interface concept;
- ML classification;
- explainable AI with **SHAP**;
- candidate ranking;
- implementation plan;
- technical-economic justification;
- organizational change analysis.

## ML task

The target is binary classification:

```text
1 — candidate for GTM
0 — not a candidate for GTM
```

The thesis describes the following input features:

| Feature | Meaning |
|---|---|
| `reservoir_pressure_mpa` | reservoir pressure |
| `water_cut_percent` | water cut |
| `gas_rate_th_m3_day` | gas production rate |
| `temperature_c` | temperature |
| `previous_repairs` | number of previous repairs |
| `complications` | operational complications |
| `previous_gtm` | previously performed GTM type |

The original Colab implementation trains:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- SVM

and compares Accuracy, Precision, Recall and F1-score.

The thesis selects **SVM** as the best model for the reported validation experiment, with **F1 = 0.6667, Recall = 1.0 and Precision = 0.5**. These are thesis-validation results and are not presented as production performance.

## Explainable AI

A central part of the project is interpretability.

SHAP is used for:

- global feature-importance analysis;
- local explanations for individual wells;
- generating text explanations of positive and negative feature contributions.

Example logic:

```text
Well
  |
  +--> predicted probability
  |
  +--> candidate / non-candidate
  |
  +--> SHAP explanation
          |
          +--> factors increasing probability
          +--> factors decreasing probability
```

This is important because the system is intended to **support** engineering decisions rather than operate as an unexplained black box.

## Proposed technology stack

The thesis specifies:

**Python · pandas · NumPy · scikit-learn · SHAP · PostgreSQL · REST API · Power BI · Git · PyCharm / VS Code**

The architecture also considers Windows Server / Linux as deployment environments.

## System architecture

![Architecture](docs/figures/architecture.png)

The proposed architecture connects the existing information environment with an analytical / ML layer through integration and ETL mechanisms.

## Data model

![Data model](docs/figures/data_model.png)

The thesis includes entities for wells, production data, repairs, complications, GTM history and ML predictions.

## Candidate-selection interface

![Candidate dashboard](docs/figures/candidate_dashboard.png)

The interface concept includes candidate ranking, probability, priority and explanation of the model decision.

## GTM program formation

![Program dashboard](docs/figures/program_dashboard.png)

The user can review the generated candidate list and form the final GTM program with human control over the decision.

## SHAP explanation

![SHAP summary](docs/figures/shap_summary.png)

![SHAP local explanation](docs/figures/shap_local.png)

The thesis demonstrates both global and local interpretation of model predictions.

## Business-process transformation

The proposed TO BE process changes the workflow from mostly manual expert analysis to an automated recommendation loop:

```text
AS IS
Data collection
    ↓
Manual consolidation
    ↓
Expert analysis
    ↓
Candidate selection
    ↓
Manual reporting

TO BE
ISUD / source data
    ↓
ETL + preprocessing
    ↓
ML classification
    ↓
Candidate ranking
    ↓
SHAP explanation
    ↓
Specialist review
    ↓
GTM program
```

The key principle is **human-in-the-loop decision support**.

## Economic justification

The thesis contains a technical-economic assessment.

Reported project-level values include approximately:

- capital investment: **3.32–3.40 mln RUB** in the final thesis calculations;
- expected annual economic effect: approximately **2.0–2.06 mln RUB**;
- payback period: approximately **1.5–1.6 years**.

The thesis itself contains slightly different intermediate figures across calculation sections, so this repository preserves the final reported range rather than presenting one intermediate value as exact.

## Public repository scope

This repository is intentionally structured as a **public-safe portfolio implementation**.

It does **not** contain:

- corporate production databases;
- real operational well datasets;
- credentials or internal API keys;
- confidential enterprise infrastructure;
- the full thesis document.

Instead, the runnable demo uses **synthetic data with the same feature schema** so the ML workflow can be reproduced locally.

The original Colab export is retained in `legacy/` for traceability.

## Repository structure

```text
gas-industry-well-candidate-ml/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── well_candidate_classification.py
│   └── run_demo.py
│
├── tests/
│   └── test_well_candidate_classification.py
│
├── data/
│   └── sample/
│       └── README.md
│
├── docs/
│   ├── ARCHITECTURE.md
│   └── figures/
│       ├── architecture.png
│       ├── data_model.png
│       ├── candidate_dashboard.png
│       ├── program_dashboard.png
│       ├── shap_summary.png
│       ├── shap_local.png
│       └── to_be_process.png
│
└── legacy/
    └── gas_industry_well_candidate_colab_export.py
```

## Quick Start

### 1. Clone

```bash
git clone https://github.com/pureicorn/gas-industry-well-candidate-ml.git
cd gas-industry-well-candidate-ml
```

### 2. Create environment

```bash
python -m venv .venv
```

### 3. Activate

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the reproducible demo

```bash
python src/run_demo.py
```

### 6. Run tests

```bash
python -m pytest -q
```

## What is original thesis work vs. public refactoring?

**Source-derived thesis work:**

- business problem and process analysis;
- candidate-well classification concept;
- five-model comparison;
- SVM selection for the thesis experiment;
- SHAP-based explainability;
- architecture, data model, interface and implementation concept;
- economic justification.

**Public portfolio refactoring:**

- package-like Python structure;
- synthetic reproducible dataset;
- scikit-learn pipelines;
- automated tests;
- GitHub Actions CI;
- public-safe repository organization.

This distinction is intentional: the portfolio repo demonstrates the engineering approach without exposing production or corporate data.

## Portfolio positioning

**Business Analyst · Data Analyst · Data Scientist · ML / AI Analyst · BI Analyst · Business Transformation Consultant · Decision Science**

> A machine-learning decision-support prototype for candidate well selection, combining business-process analysis, predictive modeling, explainable AI, data architecture and implementation planning.
