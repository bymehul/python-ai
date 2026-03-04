# VirtualTCOre

`VirtualTCOre` is a C++20 security-ML core focused on fast CVE exploitation risk inference.
It is now organized as a reusable library (`vtcore`) with thin CLI apps for training and querying.

## What This Repo Contains

- A reusable static library: `libvtcore.a`
- Public headers under `include/vtcore/`
- Core implementation under `src/vtcore/`
- CLI apps:
  - `vt_train`: builds a runtime model from configured data sources
  - `vt_ask`: queries a built model
- Config-driven data source selection (`kev_nvd`, `generic_csv`)

## Repository Layout

```text
.
├── include/vtcore/
│   ├── vtcore.hpp
│   └── experimental.hpp
├── src/vtcore/
│   └── vtcore.cpp
├── apps/
│   ├── train_main.cpp
│   └── ask_main.cpp
├── configs/
│   ├── kev_nvd.ini
│   └── generic_csv.ini
├── known_exploited_vulnerabilities.csv
├── Makefile
└── README.md
```

## Build Requirements

- Linux
- `g++` with C++20 support
- OpenMP (`-fopenmp`)
- `make`

## Build

```bash
make clean all
```

Artifacts:
- `libvtcore.a`
- `vt_train`
- `vt_ask`

## Quick Start

### 1) Train with KEV + NVD source

`configs/kev_nvd.ini` defaults to:
- KEV CSV in repo root (`known_exploited_vulnerabilities.csv`)
- NVD JSON directory at an absolute local path

Override paths when needed:

```bash
./vt_train \
  --config configs/kev_nvd.ini \
  --set source.nvd_dir=/path/to/nvd/json/folder \
  --set output.model_path=exploit_model.vtlib
```

### 2) Query the model

```bash
./vt_ask --config configs/kev_nvd.ini --model exploit_model.vtlib "CVE-2023-34362"
./vt_ask --config configs/kev_nvd.ini --model exploit_model.vtlib "fortinet auth bypass exploit"
```

### 3) Train from a generic CSV

```bash
./vt_train \
  --config configs/generic_csv.ini \
  --set source.csv_path=/path/to/dataset.csv \
  --set output.model_path=model_generic.vtlib
```

Expected CSV columns are configurable through:
- `source.text_column`
- `source.label_column`
- `source.key_column`
- `source.summary_column`

## Core Design

- **Hybrid inference path**:
  - Exact key lookup (`CVE-...`) for deterministic matches
  - Learned sparse linear model fallback for free-text
- **Feature pipeline**:
  - Token hashing
  - Bigram hashing
  - Character-trigram features
  - Length bucket feature
- **Training strategy**:
  - Distillation from weak ensemble teacher
  - Strong student model
  - CPU vs OpenMP-parallel benchmark path

## Extensibility

- New data sources can be added by implementing `vtcore::IDataSource`
- Register custom sources with `register_data_source(...)`
- Select source from config via `source.type`

Built-in source types:
- `kev_nvd`
- `generic_csv`

## Runtime Model

Models are stored as a compact binary `.vtlib` format:
- versioned header (`VTLIB01`)
- linear weights + bias + threshold
- positive and negative exact-lookup maps

## Future Roadmap (Open + Flexible + Advanced)

1. **Stable plugin ABI for data sources**  
   Load external source adapters at runtime (`.so`) without recompiling the core.
2. **Backend abstraction for training/inference**  
   Pluggable CPU, SIMD, GPU, and distributed backends behind one interface.
3. **Schema-versioned model format**  
   Backward-compatible migration tooling and explicit capability negotiation.
4. **First-class language bindings**  
   C API + Python/Rust bindings for broader ecosystem integration.
5. **Feature-pipeline DSL**  
   Configurable tokenization, hashing, normalization, and weighting policies.
6. **Advanced evaluation suite**  
   Calibration metrics, PR/ROC export, temporal split evaluation, drift detection.
7. **Online/continual learning mode**  
   Incremental updates with replay buffers and confidence-aware retraining triggers.
8. **Explainability primitives**  
   Top contributing n-grams/tokens and exact-match provenance in query responses.
9. **Policy-driven inference**  
   Rule hooks that can override model output based on organizational policy.
10. **Multi-tenant model registry**  
    Namespaced model bundles with signature verification and rollout controls.
11. **Reproducibility framework**  
    Dataset manifesting, deterministic seeds, and full training provenance capture.
12. **Remote service mode**  
    gRPC/HTTP serving layer with batching, streaming, and observability hooks.

## Notes

- Legacy Python/Cython training files were intentionally removed to keep this repo focused on the C++ core.
- Generated artifacts are ignored by `.gitignore` and are not part of source control.
