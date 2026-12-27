"""The privacy filter must hide personal data, and must not damage a document that only talks about it."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from app.guardrails import security
from app.guardrails.security import SecurityGuardrails

CORPUS = Path(__file__).resolve().parents[2] / "evals" / "corpus"
rules = SecurityGuardrails()


def clean(text, guard=rules, **options):
    return guard.sanitize_with_details(text, **options)["sanitized_text"]


@pytest.mark.parametrize(
    "text",
    [
        "#### 5.1.1.2 Memorized Secret Verifiers",
        "as described in Sec. 3.1.3.3.",
        "see Section 10.2.1.4 for details",
        "Store secrets safely. | 5.1.2.1, 5.1.7.1, 5.1.9.1 |",
        "What does 5.1.1.2 say about passwords?",
        "Sections 10.1.2.3 and 10.1.2.4 apply",
    ],
)
def test_section_numbers_stay(text):
    assert clean(text, use_ner=False) == text


@pytest.mark.parametrize(
    "text, address",
    [
        ("Anna connected from 84.205.17.3 at noon.", "84.205.17.3"),
        ("The database runs on 10.1.2.3 in Lisbon.", "10.1.2.3"),
        ("# 10.1.2.3 database server", "10.1.2.3"),
        ("Her IP address is 5.6.7.8.", "5.6.7.8"),
        ("The printer has 192.168.1.10.", "192.168.1.10"),
        ("ping 9.9.9.9", "9.9.9.9"),
        ("Open 5.6.7.8:8080 in the browser", "5.6.7.8"),
        ("Allow 12.5.4.0/24", "12.5.4.0"),
        ("Allow 12.5.4.8/29", "12.5.4.8"),
        ("The last login was from 5.6.7.8", "5.6.7.8"),
        ("nameserver 192.168.1.1", "192.168.1.1"),
        ("Section 192.168.1.1", "192.168.1.1"),
    ],
)
def test_addresses_of_computers_are_hidden(text, address):
    assert address not in clean(text, use_ner=False)


def test_no_section_number_of_the_real_documents_is_hidden():
    """The filter hid 98 of them in three NIST documents, and none of them was an address."""
    for file in CORPUS.rglob("*.md"):
        assert "[REDACTED_IP" not in clean(file.read_text(encoding="utf-8"), use_ner=False), file.name


class Detector:
    """Stands in for the language model. It reports the given words, as the real one did in the NIST documents."""

    def __init__(self, **found):
        self.found = found

    def predict_entities(self, text, labels, threshold):
        for label, words in self.found.items():
            for word in words:
                if word in text:
                    start = text.index(word)
                    yield {"start": start, "end": start + len(word), "label": label.replace("_", " "), "score": 0.9}


@pytest.mark.parametrize(
    "label, word",
    [
        ("password", "password"),
        ("password", "Passwords"),
        ("password", "PIN or passcode"),
        ("password", "hashed password"),
        ("password", "out-of-band secret"),
        ("password", "impersonation"),
        ("password", "OTP"),
        ("api_key", "[SP800-73pt2]"),
        ("api_key", "scripts/build_nist_corpus.py"),
        ("email", "email address"),
        ("phone_number", "phone number"),
        ("ip_address", "overseas IP addresses"),
        ("username", "usernames"),
        ("username", "claimant"),
    ],
)
def test_a_word_about_data_is_not_the_data(label, word):
    """The real detector reported all of these in the NIST documents."""
    text = f"The verifier shall store the {word} safely."
    assert clean(text, SecurityGuardrails(ner_model=Detector(**{label: [word]}))) == text


@pytest.mark.parametrize(
    "label, value, text",
    [
        ("password", "sunshine", "Her password is sunshine."),
        ("password", "letmein", "Password for the demo: password=letmein"),
        ("password", "purple monkey dishwasher", "My passphrase is purple monkey dishwasher."),
        ("password", "hunter2", "She typed hunter2 into the wrong window."),
        ("username", "bookworm", "Sign in with the user name bookworm."),
        ("username", "maria.example", "It belongs to maria.example now."),
        ("street_address", "12 Garden Street", "She lives at 12 Garden Street."),
        ("passport_number", "X1234567", "Passport X1234567 was lost."),
        ("phone_number", "912 345 678", "Call 912 345 678 after six."),
        ("ip_address", "fe80::1ff:fe23:4567:890a", "The host fe80::1ff:fe23:4567:890a is down."),
    ],
)
def test_the_data_itself_is_hidden(label, value, text):
    assert value not in clean(text, SecurityGuardrails(ner_model=Detector(**{label: [value]})))


@pytest.mark.parametrize("label, value", [("person", "Maria Example"), ("location", "Lisbon")])
def test_full_anonymization_still_hides_names(label, value):
    guard = SecurityGuardrails(ner_model=Detector(**{label: [value]}))
    assert value not in clean(f"{value} is mentioned here.", guard, pii_policy="full_anonymization")


@pytest.mark.skipif(not importlib.util.find_spec("gliner"), reason="CI does not install the large model packages")
def test_the_detector_works_with_the_installed_packages():
    """It failed at the import with the pinned packages, and the app went on without it and without a word."""
    code = "from app.guardrails.security import _import_detector; print(_import_detector().__name__)"
    folder = Path(security.__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "GLiNER", result.stderr[-500:]


def test_a_detector_that_stops_is_reported(capsys):
    class Broken:
        def predict_entities(self, *args, **options):
            raise RuntimeError("out of memory")

    clean("Anna lives at 12 Garden Street.", SecurityGuardrails(ner_model=Broken()))
    assert "out of memory" in capsys.readouterr().err
