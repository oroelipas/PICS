# PICS

*Portable In-Context Sets for Tabular Foundation Models via Derivative-Free Evolutionary Prototype Generation* is the PICS manuscript. Publication metadata will be added when confirmed.

## Compress a training split

```python
from tfm_cc.pics import GenerationRequest, PICSCompressor

request = GenerationRequest(X_train, y_train, budget=12, seed=4)
compressor = PICSCompressor(cache_directory="artifacts/teacher")
result = compressor.compress(request)
X_context, y_context = result.X_context, result.y_context
```

Supply training rows only. The budget counts rows, must cover all classes and cannot exceed the training size. Use enough observations per class for stratified five-fold training. Inspect the returned preprocessing metadata before using a context with new queries. The example uses the default GPU device. For CPU, set both model dictionaries as in [the real model check](../../examples/pics/tabpfn.py).

## TabPFNv3

Install `.[pics]` with Python 3.12. Obtain the default TabPFNv3 classifier weights using the provider's authorized access flow. Set `TABPFN_MODEL_CACHE_DIR` to the directory containing `tabpfn-v3-classifier-v3_default.ckpt`. The reference file for the check had SHA-256 `d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988`.

```bash
uv run --no-project --python .venv/bin/python python examples/pics/tabpfn.py
```

The check uses six prototypes, a population of six and one iteration. It exercises the real five-fold teacher and search student. The [benchmark](../../experiments/pics/README.md) also evaluates held-out queries with eight estimators. TabPFN 8.0.7 is paired with scikit-learn 1.9.0 because the 1.10 release removed an import used by that backend.

Keep cache receipts with the artifacts. A change to training data, split, labels, teacher or preprocessing requires a fresh identity. Never incorporate held-out labels into construction.
