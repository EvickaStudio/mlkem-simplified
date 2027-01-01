# Coauthored by: Claude Opus 5.5
# Official test for ML-KEM based on FIPS 203
# Values from https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files/ML-KEM-keyGen-FIPS203
# and https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files/ML-KEM-encapDecap-FIPS203
# See license in vectors/NOTICE.md
import json
from pathlib import Path

import pytest

from mlkem_simplified.ml_kem import MLKEM
from mlkem_simplified.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    SML_KEM_768,
    SML_KEM_768_NO_NTT,
    ParameterSet,
)

VECTORS = Path(__file__).parent / "vectors"
KEYGEN = VECTORS / "ML-KEM-keyGen-FIPS203" / "internalProjection.json"
ENCAP_DECAP = VECTORS / "ML-KEM-encapDecap-FIPS203" / "internalProjection.json"
PARAMS_OF = {
    "ML-KEM-512": ML_KEM_512,
    "ML-KEM-768": ML_KEM_768,
    "ML-KEM-1024": ML_KEM_1024,
}


def load_keygen_cases() -> list[dict]:
    data = json.loads(KEYGEN.read_text())
    cases = []

    for group in data["testGroups"]:
        cases.extend(
            {
                "tcId": t["tcId"],
                "params": PARAMS_OF[group["parameterSet"]],
                "d": bytes.fromhex(t["d"]),
                "z": bytes.fromhex(t["z"]),
                "ek": bytes.fromhex(t["ek"]),
                "dk": bytes.fromhex(t["dk"]),
            }
            for t in group["tests"]
        )
    return cases


def load_encap_decap_cases(function: str) -> list[dict]:
    data = json.loads(ENCAP_DECAP.read_text())
    cases = []

    for group in data["testGroups"]:
        # function is encapsulation, decapsulation, encapsulationKeyCheck or decapsulationKeyCheck
        if group["function"] != function:
            continue
        for t in group["tests"]:
            # not every function has every field (m, c, k, testPassed), so only convert the existing ones
            case = {
                k: bytes.fromhex(v)
                for k, v in t.items()
                if k in {"ek", "dk", "m", "c", "k"}
            }
            case["tcId"] = t["tcId"]
            case["params"] = PARAMS_OF[group["parameterSet"]]
            case["testPassed"] = t.get("testPassed")
            cases.append(case)

    return cases


KEYGEN_CASES = load_keygen_cases()
KEYGEN_IDS = [f"tc{c['tcId']}" for c in KEYGEN_CASES]

ENCAPS_CASES = load_encap_decap_cases("encapsulation")
ENCAPS_IDS = [f"tc{c['tcId']}" for c in ENCAPS_CASES]

DECAPS_CASES = load_encap_decap_cases("decapsulation")
DECAPS_IDS = [f"tc{c['tcId']}" for c in DECAPS_CASES]

EK_CHECK_CASES = load_encap_decap_cases("encapsulationKeyCheck")
EK_CHECK_IDS = [f"tc{c['tcId']}" for c in EK_CHECK_CASES]

DK_CHECK_CASES = load_encap_decap_cases("decapsulationKeyCheck")
DK_CHECK_IDS = [f"tc{c['tcId']}" for c in DK_CHECK_CASES]


# KeyGen
@pytest.mark.parametrize("case", KEYGEN_CASES, ids=KEYGEN_IDS)
def test_keygen_internal(case: dict) -> None:
    """Algorithm 16: (ek, dk) = ML-KEM.KeyGen_internal(d, z)"""
    kem = MLKEM(case["params"])
    assert kem.keygen_internal(case["d"], case["z"]) == (case["ek"], case["dk"])


# Encaps
@pytest.mark.parametrize("case", ENCAPS_CASES, ids=ENCAPS_IDS)
def test_encaps_internal(case: dict) -> None:
    """Algorithm 17: (K, c) = ML-KEM.Encaps_internal(ek, m)"""
    kem = MLKEM(case["params"])
    assert kem.encaps_internal(case["ek"], case["m"]) == (case["k"], case["c"])


# Created by: Claude Opus 5.5
# SML-KEM-768 against the ML-KEM-768 vectors, KeyGen uses no compression,
# so ek and dk must match exactly
SML_KEYGEN_CASES = [c for c in KEYGEN_CASES if c["params"] == ML_KEM_768]
SML_ENCAPS_CASES = [c for c in ENCAPS_CASES if c["params"] == ML_KEM_768]


@pytest.mark.parametrize(
    "case", SML_KEYGEN_CASES, ids=[f"tc{c['tcId']}" for c in SML_KEYGEN_CASES]
)
def test_sml_keygen_internal(case: dict) -> None:
    kem = MLKEM(SML_KEM_768)
    assert kem.keygen_internal(case["d"], case["z"]) == (case["ek"], case["dk"])


# K = G(m || H(ek)) does not depend on c, so K must match,
# c is not compared as it is uncompressed and differs from the vector
@pytest.mark.parametrize(
    "case", SML_ENCAPS_CASES, ids=[f"tc{c['tcId']}" for c in SML_ENCAPS_CASES]
)
def test_sml_encaps_internal_shared_key(case: dict) -> None:
    kem = MLKEM(SML_KEM_768)
    shared_key, _ = kem.encaps_internal(case["ek"], case["m"])
    assert shared_key == case["k"]


# Decaps
@pytest.mark.parametrize("case", DECAPS_CASES, ids=DECAPS_IDS)
def test_decaps(case: dict) -> None:
    """Algorithm 21: K' = ML-KEM.Decaps(dk, c), modified ciphertext gives K' = J(z || c)"""
    kem = MLKEM(case["params"])
    assert kem.decaps(case["dk"], case["c"]) == case["k"]


# 7.2 Encapsulation key check
@pytest.mark.parametrize("case", EK_CHECK_CASES, ids=EK_CHECK_IDS)
def test_check_ek(case: dict) -> None:
    kem = MLKEM(case["params"])
    assert kem.check_ek(case["ek"]) == case["testPassed"]


# 7.3 Decapsulation key check
@pytest.mark.parametrize("case", DK_CHECK_CASES, ids=DK_CHECK_IDS)
def test_check_dk(case: dict) -> None:
    kem = MLKEM(case["params"])
    assert kem.check_dk(case["dk"]) == case["testPassed"]


# Roundtrip, not from ACVP, only checks that encaps and decaps fit together
@pytest.mark.parametrize(
    "params",
    [ML_KEM_512, ML_KEM_768, ML_KEM_1024, SML_KEM_768, SML_KEM_768_NO_NTT],
    ids=[
        "ML-KEM-512",
        "ML-KEM-768",
        "ML-KEM-1024",
        "SML-KEM-768",
        "SML-KEM-768-NO-NTT",
    ],
)
def test_roundtrip(params: ParameterSet) -> None:
    kem = MLKEM(params)
    ek, dk = kem.keygen()
    K, c = kem.encaps(ek)
    assert kem.decaps(dk, c) == K
    assert kem.check_keypair(ek, dk)
