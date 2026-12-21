# PICS · Portable In-Context Sets

Code and experimental results for *Portable In-Context Sets for Tabular Foundation Models via Derivative-Free Evolutionary Prototype Generation*.

[![PICS graphical abstract](figures/PICS_graphical_abstract.png)](figures/PICS_graphical_abstract.pdf)

[Download the graphical abstract (PDF)](figures/PICS_graphical_abstract.pdf)

PICS constructs a compact, labeled synthetic table in the original feature space using differential evolution and a frozen tabular foundation model. The same context can be reused for held-out queries and transferred to other compatible predictors.

## Installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). On Linux:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[pics,benchmarks,transfer,reports]'
```

For CPU PyTorch use `--torch-backend=cpu`. Obtain model weights separately through their providers. See [model setup](docs/pics/README.md) and [the experiment protocol](docs/REPRODUCIBILITY.md).

## Quick example

The lightweight Iris example runs with just the base numerical dependencies and needs no external model.

```bash
uv pip install --python .venv/bin/python -e .
uv run --no-project --python .venv/bin/python python examples/pics/iris.py
```

For real TabPFN construction, see [the API example](examples/pics/tabpfn.py) and [benchmark runner](experiments/pics/README.md).

## Reproduce the paper

```bash
bash reproduce.sh
```

This CPU-only command renders Figures 2–5 and computes Tables 1–6 using the included [results](results/). Figure 1 is provided as a fixed [PDF](figures/PICS_figure_1.pdf), and the graphical abstract as a PDF and PNG preview. The scripts use isolated plotting environments with pinned dependencies; the model installation is unnecessary for this command.

To run experiments from scratch, follow the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Repository contents

| Path | Contents |
|---|---|
| `src/tfm_cc/` | PICS, shared optimizers and model adapters |
| `experiments/pics/` | Experiment entry points and presets |
| `results/` | Consolidated measured AUCs, transfer comparisons, timings and memory |
| `paper/` | Figure and table calculations |
| `figures/` | Graphical abstract and workflow artwork |
| `MANIFEST.json` | Exact source revision, file sizes and SHA-256 digests |

## Citation and licensing

Oroel Ipas, Guillermo Gomez-Trenado, Rocío Romero-Zaliz and Isaac Triguero. *Portable In-Context Sets for Tabular Foundation Models via Derivative-Free Evolutionary Prototype Generation*.

Code is released under the [MIT license](LICENSE). See [third-party notices](NOTICE). External models and datasets retain their respective terms.
