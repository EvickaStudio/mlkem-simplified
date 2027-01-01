# ML-KEM simplified

<img src="assets/logo.webp" alt="SML-KEM logo" width="600">

**Educational implementation of ML-KEM with additional parameter sets**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

For my bachelor thesis. Based on the official [FIPS 203 standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf) for ML-KEM pseudocode.

This implementation comes with the following additional parameter sets, based on lecture slides:

- SML_KEM_768: ML-KEM-768 without compression of the ciphertext.
- SML_KEM_768_NO_NTT: ML-KEM-768 without compression of the ciphertext and NTT replaced with schoolbook polynomial multiplication.

## Parameters

Parameters for the implemented parameter sets:

| Name | k | eta1 | eta2 | du | dv | use_ntt |
| --- | --- | --- | --- | --- | --- | --- |
| ML_KEM_512 | 2 | 3 | 2 | 10 | 4 | True |
| ML_KEM_768 | 3 | 2 | 2 | 10 | 4 | True |
| ML_KEM_1024 | 4 | 2 | 2 | 11 | 5 | True |
| SML_KEM_768 | 3 | 2 | 2 | 12 | 12 | True |
| SML_KEM_768_NO_NTT | 3 | 2 | 2 | 12 | 12 | False |

## Sizes

Skipping compression makes the ciphertext larger:

| Name | ciphertext (bytes) |
| --- | --- |
| ML_KEM_768 | 1088 |
| SML_KEM_768 | 1536 |
| SML_KEM_768_NO_NTT | 1536 |

The ciphertext for SML_KEM_768 and SML_KEM_768_NO_NTT is about 41% larger than in ML-KEM-768.

## Info

This implementation is for educational purposes only and should not be used in production. No effort apart from the official specifications was made to make this implementation secure against side-channel attacks. Furthermore, no extra effort was made to make this implementation faster or more efficient.

## Usage

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/EvickaStudio/mlkem-simplified
cd mlkem-simplified
uv sync
```

```python
from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.params import SML_KEM_768

kem = MLKEM(SML_KEM_768)

ek, dk = kem.keygen() # Alice: create keypair, ek should be public, keep dk secret
shared_key, c = kem.encaps(ek)  # Bob: create shared key and ciphertext
assert kem.decaps(dk, c) == shared_key  # Alice: decaps gets the same shared key
```

`MLKEM()` without a parameter set uses `SML_KEM_768` by default.

Tests and benchmarks:

```bash
uv run pytest
uv run python -m scripts.profiling --benchmark
```

## AI usage

Small parts of the code were written with the help of an AI, usage is marked with comments in the code:

- `# Created by: Claude Opus 5.5`: copied unchanged from an AI answer and are mostly helper functions for debugging and testing.
- `# Coauthored by: Claude Opus 5.5`: for parts that were hard to get completely right, I asked an AI, compared its answer with the reference pseudocode and then wrote the code myself.
