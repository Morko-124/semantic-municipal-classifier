# Municipal NLP Classifier · Public Demo

Portfolio-safe demo of a municipal/civic-service NLP classifier. The project classifies citizen requests into a hierarchical taxonomy using deterministic rules, domain flows, semantic context files, subject-memory hooks and auditable scoring.

This version is designed for recruiters and technical reviewers: it keeps the architecture and business logic patterns of a real civic-tech classifier while using synthetic data, generic labels and public-safe artifacts only.

## What this demonstrates

- Text normalization for noisy citizen-service messages.
- Category resolution using direct type rules, curated subject rules, routing flows and fallback policy.
- Subcategory resolution constrained to sibling labels to reduce cross-domain leakage.
- Semantic JSON contexts with positive evidence, negative evidence and blocking rules.
- Optional Stanza-based signal extraction with cache support.
- Separate compact production output and detailed audit output.
- A public training workflow for reviewed corrections, trigger mining and retraining planning.

## Repository structure

```text
semantic_runtime/        Runtime classifier: normalization, rules, scoring and orchestration.
tools/                   Validation and audit utilities for semantic contexts and outputs.
training_pipeline/       Public-safe supervised-learning workflow examples.
demo_assets/             Synthetic context rules, empty subject memory and demo direct-type rules.
data/sample_input.csv    Small synthetic input file for an end-to-end demo.
config/                  Runtime weights, thresholds and safety options.
```

## Run the demo

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_predict.py \
  --input data/sample_input.csv \
  --taxonomy-path taxonomy_catalog.json \
  --models-dir demo_assets \
  --tipo-direct-csv demo_assets/sample_tipo_direct.csv \
  --context-dir demo_assets/subcategory_rework/data/context_json_seed \
  --subject-memory-path demo_assets/subject_memory/subject_memory_index.json \
  --prod-output outputs/demo_prod.csv \
  --audit-output outputs/demo_audit.csv \
  --no-stanza-nlp
```

The script creates the output directory automatically.

## Outputs

`demo_prod.csv` is intentionally compact. It keeps the input columns plus final category, final subcategory, validity, lightweight scores and source labels.

`demo_audit.csv` is intentionally verbose. It includes candidates, positive and negative evidence, blocked contexts, normalized signals and processing timings. This file is meant for debugging, evaluation and reviewer workflows, not for public production exports.

## Training workflow

The `training_pipeline/` folder is included to show how reviewed corrections can be absorbed safely:

1. Compare production predictions against reviewed audit labels.
2. Export correction deltas.
3. Mine candidate triggers and routing-flow signals.
4. Rebuild sanitized training tables.
5. Generate a retraining plan for private model artifacts stored outside the public repository.

The public repository does **not** ship real training data, private masters, trained binaries or production caches.

## Privacy and public-demo scope

This version was sanitized for portfolio publication:

- No real citizen requests.
- No personal data.
- No real case IDs, addresses, emails, phone numbers or coordinates.
- No private models, caches, spreadsheets, generated masters or production exports.
- Local acronyms and organization-specific flows were replaced by generic civic-service labels.
- Health-center references were converted into demo/reference entities.
