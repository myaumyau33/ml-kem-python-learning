import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ml_kem.kem import (
    ml_kem_decaps_internal,
    ml_kem_encaps_internal,
    ml_kem_keygen_internal,
    validate_decapsulation_input,
    validate_encapsulation_key,
)
from ml_kem.params import (
    ML_KEM_512,
    ML_KEM_768,
    ML_KEM_1024,
    ParameterSet,
)

VECTOR_DIR = Path(__file__).parent / "vectors"

PARAMETER_SETS = {
    "ML-KEM-512": ML_KEM_512,
    "ML-KEM-768": ML_KEM_768,
    "ML-KEM-1024": ML_KEM_1024,
}


# ============================================================
# ACVP test vector loader
# ============================================================


@dataclass(frozen=True)
class ACVPTestCase:
    params: ParameterSet
    parameter_set: str
    function: str
    tg_id: int
    tc_id: int
    inputs: dict[str, Any]
    expected: dict[str, Any]

    @property
    def id(self) -> str:
        return f"{self.parameter_set}-{self.function}-tg{self.tg_id}-tc{self.tc_id}"

    def input_bytes(self, name: str) -> bytes:
        return bytes.fromhex(self.inputs[name])

    def expected_bytes(self, name: str) -> bytes:
        return bytes.fromhex(self.expected[name])


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_acvp_vectors(
    mode: str,
) -> list[ACVPTestCase]:
    directory = VECTOR_DIR / f"ML-KEM-{mode}-FIPS203"

    prompt = load_json(directory / "prompt.json")
    results = load_json(directory / "expectedResults.json")

    # Verify that both files belong to the same vector set.
    for field in ("vsId", "algorithm", "mode", "revision"):
        assert prompt[field] == results[field]

    assert prompt["algorithm"] == "ML-KEM"
    assert prompt["revision"] == "FIPS203"
    assert prompt["mode"] == mode

    # Index expected results by test group ID and test case ID.
    expected_cases = {
        (group["tgId"], test["tcId"]): test
        for group in results["testGroups"]
        for test in group["tests"]
    }

    cases: list[ACVPTestCase] = []

    for group in prompt["testGroups"]:
        tg_id = group["tgId"]
        parameter_set = group["parameterSet"]
        params = PARAMETER_SETS[parameter_set]

        function = "keyGen" if mode == "keyGen" else group["function"]

        for test in group["tests"]:
            tc_id = test["tcId"]

            expected = expected_cases.pop((tg_id, tc_id))

            cases.append(
                ACVPTestCase(
                    params=params,
                    parameter_set=parameter_set,
                    function=function,
                    tg_id=tg_id,
                    tc_id=tc_id,
                    inputs=test,
                    expected=expected,
                )
            )

    # Ensure that no expected results were left unmatched.
    assert not expected_cases
    assert cases

    return cases


KEYGEN_CASES = load_acvp_vectors("keyGen")
ENCAP_DECAP_CASES = load_acvp_vectors("encapDecap")

SUPPORTED_FUNCTIONS = {
    "encapsulation",
    "decapsulation",
    "encapsulationKeyCheck",
    "decapsulationKeyCheck",
}

assert all(case.function in SUPPORTED_FUNCTIONS for case in ENCAP_DECAP_CASES)


def select_cases(
    function: str,
) -> list[ACVPTestCase]:
    cases = [case for case in ENCAP_DECAP_CASES if case.function == function]

    assert cases, f"No ACVP test cases for {function}"

    return cases


ENCAPS_CASES = select_cases("encapsulation")
DECAPS_CASES = select_cases("decapsulation")

ENCAPS_KEY_CHECK_CASES = select_cases("encapsulationKeyCheck")

DECAPS_KEY_CHECK_CASES = select_cases("decapsulationKeyCheck")


# ============================================================
# Assertion helper
# ============================================================


def assert_bytes_equal(
    actual: bytes,
    expected: bytes,
    label: str,
) -> None:
    """Report the first differing byte on a KAT failure."""
    assert len(actual) == len(expected), (
        f"{label}: length mismatch: actual={len(actual)}, expected={len(expected)}"
    )

    if actual == expected:
        return

    for offset, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if a != e:
            start = max(0, offset - 8)
            end = offset + 9

            pytest.fail(
                f"{label}: mismatch at byte {offset}\n"
                f"actual byte:   {a:02x}\n"
                f"expected byte: {e:02x}\n"
                f"actual:   {actual[start:end].hex()}\n"
                f"expected: {expected[start:end].hex()}"
            )


# ============================================================
# ACVP: ML-KEM.KeyGen
# ============================================================


@pytest.mark.parametrize(
    "case",
    KEYGEN_CASES,
    ids=[case.id for case in KEYGEN_CASES],
)
def test_acvp_keygen(
    case: ACVPTestCase,
) -> None:
    d = case.input_bytes("d")
    z = case.input_bytes("z")

    expected_ek = case.expected_bytes("ek")
    expected_dk = case.expected_bytes("dk")

    ek, dk = ml_kem_keygen_internal(case.params, d, z)

    assert_bytes_equal(ek, expected_ek, "Encapsulation key")

    assert_bytes_equal(dk, expected_dk, "Decapsulation key")


# ============================================================
# ACVP: ML-KEM.Encaps
# ============================================================


@pytest.mark.parametrize(
    "case",
    ENCAPS_CASES,
    ids=[case.id for case in ENCAPS_CASES],
)
def test_acvp_encapsulation(
    case: ACVPTestCase,
) -> None:
    ek = case.input_bytes("ek")
    m = case.input_bytes("m")

    expected_secret = case.expected_bytes("k")
    expected_ciphertext = case.expected_bytes("c")

    shared_secret, ciphertext = ml_kem_encaps_internal(case.params, ek, m)

    assert_bytes_equal(
        shared_secret,
        expected_secret,
        "Shared secret",
    )

    assert_bytes_equal(
        ciphertext,
        expected_ciphertext,
        "Ciphertext",
    )


# ============================================================
# ACVP: ML-KEM.Decaps
# ============================================================


@pytest.mark.parametrize(
    "case",
    DECAPS_CASES,
    ids=[case.id for case in DECAPS_CASES],
)
def test_acvp_decapsulation(
    case: ACVPTestCase,
) -> None:
    dk = case.input_bytes("dk")
    c = case.input_bytes("c")

    expected_secret = case.expected_bytes("k")

    shared_secret = ml_kem_decaps_internal(case.params, dk, c)

    assert_bytes_equal(
        shared_secret,
        expected_secret,
        "Shared secret",
    )


# ============================================================
# ACVP: Encapsulation key check
# ============================================================


@pytest.mark.parametrize(
    "case",
    ENCAPS_KEY_CHECK_CASES,
    ids=[case.id for case in ENCAPS_KEY_CHECK_CASES],
)
def test_acvp_encapsulation_key_check(
    case: ACVPTestCase,
) -> None:
    ek = case.input_bytes("ek")
    expected_valid: bool = case.expected["testPassed"]

    if expected_valid:
        validate_encapsulation_key(case.params, ek)
    else:
        with pytest.raises(ValueError):
            validate_encapsulation_key(case.params, ek)


# ============================================================
# ACVP: Decapsulation key check
# ============================================================


@pytest.mark.parametrize(
    "case",
    DECAPS_KEY_CHECK_CASES,
    ids=[case.id for case in DECAPS_KEY_CHECK_CASES],
)
def test_acvp_decapsulation_key_check(
    case: ACVPTestCase,
) -> None:
    dk = case.input_bytes("dk")
    expected_valid: bool = case.expected["testPassed"]

    # Supply a structurally valid ciphertext so that
    # only the decapsulation key checks are exercised.
    c = bytes(case.params.ciphertext_size)

    if expected_valid:
        validate_decapsulation_input(case.params, dk, c)
    else:
        with pytest.raises(ValueError):
            validate_decapsulation_input(case.params, dk, c)
