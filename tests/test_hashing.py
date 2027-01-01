# Coauthored by: Claude Opus 5.5
# Official test for hashing functions based on ML-KEM FIPS 203
# Values from https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files/ML-KEM-keyGen-FIPS203
# and https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files/ML-KEM-encapDecap-FIPS203
# See license in vectors/NOTICE.md
import json
from hashlib import shake_128
from pathlib import Path

import pytest
from Crypto.Hash import SHAKE256

from mlkem_simplified.hashing import PRF, XOF, G, H, J

VECTORS = Path(__file__).parent / "vectors"
KEYGEN = VECTORS / "ML-KEM-keyGen-FIPS203" / "internalProjection.json"
ENCAP_DECAP = VECTORS / "ML-KEM-encapDecap-FIPS203" / "internalProjection.json"
K_OF = {"ML-KEM-512": 2, "ML-KEM-768": 3, "ML-KEM-1024": 4}


def load_keygen_cases() -> list[dict]:
    data = json.loads(KEYGEN.read_text())
    cases = []

    for group in data["testGroups"]:
        cases.extend(
            {
                "tcId": t["tcId"],
                "k": K_OF[group["parameterSet"]],
                "d": bytes.fromhex(t["d"]),
                "z": bytes.fromhex(t["z"]),
                "ek": bytes.fromhex(t["ek"]),
                "dk": bytes.fromhex(t["dk"]),
            }
            for t in group["tests"]
        )
    return cases


def load_rejection_cases() -> list[dict]:
    data = json.loads(ENCAP_DECAP.read_text())
    cases = []

    for group in data["testGroups"]:
        if group["function"] != "decapsulation":
            continue
        cases.extend(
            {
                "tcId": t["tcId"],
                # dk = dk_pke || ek || H(ek) || z
                "z": bytes.fromhex(t["dk"])[-32:],
                "c": bytes.fromhex(t["c"]),
                "K": bytes.fromhex(t["k"]),
            }
            for t in group["tests"]
            # only a modified ciphertext triggers the implicit rejection K = J(z || c)
            if t["reason"] == "modified ciphertext"
        )
    return cases


CASES = load_keygen_cases()
IDS = [f"tc{c['tcId']}" for c in CASES]

REJECTION_CASES = load_rejection_cases()
REJECTION_IDS = [f"tc{c['tcId']}" for c in REJECTION_CASES]


# G
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_G_rho_matches_ek(case: dict) -> None:
    """G: rho, sigma = G(d || k), rho = last 32 bytes of ek"""
    rho, _ = G(case["d"] + bytes([case["k"]]))
    assert rho == case["ek"][-32:]


def test_G_without_k_is_wrong() -> None:
    case = next(c for c in CASES if c["tcId"] == 26)
    rho, _ = G(case["d"])  # no k submitted
    assert rho != case["ek"][-32:]


# H
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_H_matches_dk(case: dict) -> None:
    # dk = dk_pke || ek || H(ek) || z
    assert H(case["ek"]) == case["dk"][-64:-32]


# J
@pytest.mark.parametrize("case", REJECTION_CASES, ids=REJECTION_IDS)
def test_J_implicit_rejection(case: dict) -> None:
    assert J(case["z"] + case["c"]) == case["K"]


# PRF
def test_PRF_matches_shake256() -> None:
    # PRF_eta(s, b) = SHAKE256(s || b, 64 * eta), checked against pycryptodome
    s = bytes(range(32))
    for eta in (2, 3):
        for b in (0, 1, 255):
            expected = SHAKE256.new(s + bytes([b])).read(64 * eta)
            assert PRF(eta, s, b) == expected


def test_PRF_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        PRF(4, bytes(32), 0)  # eta not 2 or 3
    with pytest.raises(ValueError):
        PRF(2, bytes(31), 0)  # s not 32 bytes


# XOF
def test_XOF_squeeze_is_continuous() -> None:
    # 100 squeezes of 3 bytes (like SampleNTT) must equal one 300-byte output
    seed = bytes(range(34))
    ctx = XOF.Absorb(XOF.Init(), seed)
    out = b""
    for _ in range(100):
        ctx, chunk = XOF.Squeeze(ctx, 3)
        out += chunk
    assert out == shake_128(seed).digest(300)
