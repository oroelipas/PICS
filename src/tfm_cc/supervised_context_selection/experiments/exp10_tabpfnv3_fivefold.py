"""Compatibility entry point for the pics benchmark."""

import sys
from tfm_cc.benchmarks.pics import exp10_tabpfnv3_fivefold as benchmark


if __name__ == "__main__":
    benchmark.main()
else:
    sys.modules[__name__] = benchmark
