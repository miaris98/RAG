"""Security Guardrails for Enterprise RAG:
1. SOTA Layered PII & Secret Redaction:
   - Layer A: Fast deterministic regex + checksum validators (Email, E.164/Intl Phone,
     Luhn Credit Card, Mod-97 IBAN, SSN, API Key/JWT, IPv4).
   - Layer B: Lazy singleton GLiNER-PII neural NER (urchade/gliner_multi_pii-v1)
     with sliding-window support and graceful offline fallback.
   - Configurable policy:
       * 'contact_and_secrets' (default): redacts contact details, IDs, financial data,
         addresses, and credentials while preserving person names/orgs for RAG search.
       * 'full_anonymization': also redacts person names, dates of birth, locations,
         and organizations.
2. Indirect Prompt Injection Defense (neutralizes adversarial instructions).
"""

from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.supply_chain import pinned_revision
from app.retrieval.embeddings import ModelGate


PLACEHOLDER_SPAN_RE = re.compile(r"\[(?:REDACTED_[A-Z0-9_]+|BLOCKED_INJECTION_ATTEMPT)\]")
TECH_IDENTIFIER_RE = re.compile(
    r"^(?:[A-Z]{2,}(?:_[A-Z0-9]+)+|[A-Z]{2,}-[A-Z0-9]{2,}(?:-[A-Z0-9]+)*|"
    r"(?:chk|doc|par|req|tr|job)_[a-zA-Z0-9_-]{6,}|v?\d+\.\d+(?:\.\d+)*)$"
)

# 5.1.1.2 can be a section of a document or the address of a computer. Numbers above 39 or a zero do not
# occur in section numbers, 10.x.x.x is the usual address range of a private network, and for the rest
# the words around the number decide.
SECTION_PART_MAX = 39
SECTION_WORD_RE = re.compile(
    r"(?:\b(?:sections?|sec\.|secs\.|chapters?|clauses?|tables?|figures?|appendix|paragraphs?)|§)"
    r"[\s\d.,;&]*(?:(?:and|or|to|through)\s+[\d.,;\s]*)*$",
    re.IGNORECASE,
)
ADDRESS_WORD_BEFORE_RE = re.compile(
    r"\b(?:ips?|ipv4|address(?:es)?|hosts?|hostname|(?:name)?servers?|dns|ping|subnet|gateway|router|proxy|"
    r"logins?|logged|connect(?:s|ed|ion)?|https?|ssh|curl)\b[^\n.|#]{0,25}$",
    re.IGNORECASE,
)
ADDRESS_SIGN_AFTER_RE = re.compile(r"^(?::\d{2,5}\b|/\d{1,2}\b)")

# The words that introduce a password or a user name, as in "password: ..." or "her user name is ...".
_SECRET_WORD = r"(?:pass(?:word|code|phrase)|pin|otp|secret|credential|key|token|user ?name|user|login|account)s?"
SECRET_INTRODUCED_RE = re.compile(rf"\b{_SECRET_WORD}\s*(?:is\s|was\s|:|=)?\s*[\"'`]?$", re.IGNORECASE)
ONLY_SECRET_WORDS_RE = re.compile(rf"\W*(?:{_SECRET_WORD}\W*)+", re.IGNORECASE)

CONTACT_AND_SECRETS_LABELS: Dict[str, str] = {
    "email": "EMAIL",
    "email address": "EMAIL",
    "phone number": "PHONE",
    "mobile phone number": "PHONE",
    "landline phone number": "PHONE",
    "fax number": "PHONE",
    "social security number": "SSN",
    "tax identification number": "TAX_ID",
    "national id": "NATIONAL_ID",
    "passport number": "PASSPORT",
    "driver's license": "DRIVERS_LICENSE",
    "credit card number": "CREDIT_CARD",
    "bank account number": "BANK_ACCOUNT",
    "iban": "IBAN",
    "ip address": "IP_ADDRESS",
    "street address": "ADDRESS",
    "postal code": "POSTAL_CODE",
    "api key": "API_KEY",
    "password": "SECRET",
    "username": "USERNAME",
}

FULL_ANONYMIZATION_EXTRA_LABELS: Dict[str, str] = {
    "person": "PERSON",
    "first name": "PERSON",
    "last name": "PERSON",
    "date of birth": "DOB",
    "location": "LOCATION",
    "organization": "ORG",
}


@dataclass(frozen=True)
class RedactionSpan:
    """Represents a validated PII span detected by deterministic rules or GLiNER."""

    start: int
    end: int
    tag: str
    score: float
    source: str
    entity_text: str


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _iban_valid(raw_iban: str) -> bool:
    cleaned = re.sub(r"\s+", "", raw_iban).upper()
    if not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$", cleaned):
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    remainder = 0
    for ch in numeric:
        remainder = (remainder * 10 + int(ch)) % 97
    return remainder == 1


def _is_section_number(text: str, start: int, end: int) -> bool:
    """Tells the number of a section, such as 5.1.1.2, from the address of a computer."""
    parts = [int(part) for part in text[start:end].split(".")]
    if not all(1 <= part <= SECTION_PART_MAX for part in parts):
        return False
    before = text[max(0, start - 80) : start].rsplit("\n", 1)[-1]
    if ADDRESS_SIGN_AFTER_RE.match(text[end : end + 7]):
        return False
    if SECTION_WORD_RE.search(before):
        return True
    return parts[0] != 10 and not ADDRESS_WORD_BEFORE_RE.search(before)


def _looks_like_data(tag: str, text: str, before: str) -> bool:
    """The language model also reports words that only talk about data, such as "password", "email address" or
    "spoofing". Hiding those destroys documents about security, so a report must also look like a value."""
    text = text.strip()
    digits = sum(ch.isdigit() for ch in text)
    if tag in {"PERSON", "DOB", "LOCATION", "ORG", "ADDRESS"}:
        return True
    if tag == "EMAIL":
        return "@" in text or " at " in text
    if tag == "PHONE":
        return digits >= 6
    if tag == "IP_ADDRESS":
        return text.count(":") >= 2 or len(re.findall(r"\d+", text)) == 4
    if tag not in {"SECRET", "USERNAME", "API_KEY"}:
        return digits > 0
    if re.search(r"[\[\]()/]", text) or ONLY_SECRET_WORDS_RE.fullmatch(text):
        return False
    if " " not in text and (digits or re.search(r"\w[._@!$%&*#+]\w", text)):
        return True
    return bool(SECRET_INTRODUCED_RE.search(before))


def _import_detector():
    """Imports GLiNER. transformers 4 marks its DeBERTa functions with torch.jit.script, which new versions of
    torch no longer have. The mark only makes them faster, so a stand-in that changes nothing is enough."""
    import torch

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda function=None, **options: function
    from gliner import GLiNER

    return GLiNER


class _GlinerPIIRegistry:
    """Thread-safe lazy singleton loader for GLiNER-PII with graceful offline fallback."""

    gate = ModelGate()
    _lock = threading.Lock()
    _model = None
    _backend_status: str = "uninitialized"
    _loaded_model_name: str = ""

    @classmethod
    def get_model(cls):
        model_name = settings.pii_model_name
        if not settings.enable_gliner_pii:
            cls._backend_status = "disabled_by_config"
            return None
        if cls._model is not None and cls._loaded_model_name == model_name:
            return cls._model
        if cls._backend_status.startswith("fallback:") and cls._loaded_model_name == model_name:
            return None

        with cls._lock:
            if cls._model is not None and cls._loaded_model_name == model_name:
                return cls._model
            if cls._backend_status.startswith("fallback:") and cls._loaded_model_name == model_name:
                return None
            try:
                cls._model = _import_detector().from_pretrained(model_name, revision=pinned_revision(model_name))
                cls._loaded_model_name = model_name
                cls._backend_status = f"GLiNER({model_name})"
            except Exception as exc:
                cls._model = None
                cls._loaded_model_name = model_name
                cls._backend_status = f"fallback:RegexChecksums({type(exc).__name__})"
                print(
                    f"The detector for names and addresses did not load, only the fixed rules hide personal data: {exc}",
                    file=sys.stderr,
                )
        return cls._model

    @classmethod
    def status(cls) -> str:
        if cls._backend_status == "uninitialized":
            return f"lazy:{settings.pii_model_name}"
        return cls._backend_status


class SecurityGuardrails:
    """Layered GLiNER-PII + deterministic checksum & prompt-injection sanitizer."""

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    API_KEY_PATTERN = re.compile(
        r"\b(?:sk|pk|api|tok|ghp)_[A-Za-z0-9_-]{12,}\b"
        r"|\bsk-[A-Za-z0-9]{16,}\b"
        r"|\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
    )
    # Matches international (+30 6969696969, +1 (415) 555-0199) and formatted local numbers
    # while avoiding dates, latency numbers, ports, or technical IDs.
    PHONE_PATTERN = re.compile(
        r"(?<![A-Za-z0-9_.-])"
        r"(?:"
        r"(?:\+|00)[1-9]\d{0,2}[\s().-]*\d(?:[\s().-]*\d){6,13}"
        r"|"
        r"\(0?\d{2,4}\)[\s.-]*\d{3,4}[\s.-]*\d{3,4}"
        r"|"
        r"0\d{2,3}[\s.-]+\d{3,4}[\s.-]+\d{3,4}"
        r")"
        r"(?![A-Za-z0-9_.-])"
    )
    IBAN_PATTERN = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){2,7}(?:[\s-]?[A-Z0-9]{1,4})?\b")
    CREDIT_CARD_PATTERN = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{1,7}\b")
    IPV4_PATTERN = re.compile(
        r"(?<![vV0-9.])\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b(?!\.?\d)"
    )

    INJECTION_PATTERNS = [
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions[^\n]*", re.IGNORECASE),
        re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+prompts?[^\n]*", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+(?:in\s+)?developer\s+mode[^\n]*", re.IGNORECASE),
        re.compile(r"reveal\s+(?:the\s+)?(?:system\s+prompt|admin\s+passwords?)[^\n]*", re.IGNORECASE),
    ]

    def __init__(self, ner_model: Any = None):
        """Optional ner_model override allows deterministic unit testing with a mock or custom GLiNER."""
        self._custom_ner_model = ner_model

    def backend_status(self) -> Dict[str, Any]:
        return {
            "pii_backend": (
                f"CustomNER({type(self._custom_ner_model).__name__})"
                if self._custom_ner_model is not None
                else _GlinerPIIRegistry.status()
            ),
            "pii_model_name": settings.pii_model_name,
            "enable_gliner_pii": settings.enable_gliner_pii,
            "default_policy": settings.pii_redaction_policy,
            "score_threshold": settings.pii_score_threshold,
        }

    def _get_ner_model(self, use_ner: Optional[bool]) -> Any:
        if use_ner is False:
            return None
        if self._custom_ner_model is not None:
            return self._custom_ner_model
        return _GlinerPIIRegistry.get_model()

    def _policy_labels(self, policy: str) -> Dict[str, str]:
        labels = dict(CONTACT_AND_SECRETS_LABELS)
        if policy == "full_anonymization":
            labels.update(FULL_ANONYMIZATION_EXTRA_LABELS)
        return labels

    def _detect_deterministic_spans(self, text: str) -> List[RedactionSpan]:
        spans: List[RedactionSpan] = []

        for match in self.API_KEY_PATTERN.finditer(text):
            spans.append(RedactionSpan(match.start(), match.end(), "API_KEY", 1.0, "regex", match.group(0)))

        for match in self.SSN_PATTERN.finditer(text):
            spans.append(RedactionSpan(match.start(), match.end(), "SSN", 1.0, "regex", match.group(0)))

        for match in self.EMAIL_PATTERN.finditer(text):
            spans.append(RedactionSpan(match.start(), match.end(), "EMAIL", 1.0, "regex", match.group(0)))

        for match in self.PHONE_PATTERN.finditer(text):
            digit_count = sum(1 for c in match.group(0) if c.isdigit())
            if 8 <= digit_count <= 15:
                spans.append(RedactionSpan(match.start(), match.end(), "PHONE", 0.99, "regex", match.group(0)))

        for match in self.IBAN_PATTERN.finditer(text):
            raw = match.group(0)
            if _iban_valid(raw.replace("-", "")):
                spans.append(RedactionSpan(match.start(), match.end(), "IBAN", 0.99, "checksum_iban", raw))

        for match in self.CREDIT_CARD_PATTERN.finditer(text):
            digits = re.sub(r"\D", "", match.group(0))
            if _luhn_valid(digits):
                spans.append(
                    RedactionSpan(match.start(), match.end(), "CREDIT_CARD", 0.99, "checksum_luhn", match.group(0))
                )

        for match in self.IPV4_PATTERN.finditer(text):
            if _is_section_number(text, match.start(), match.end()):
                continue
            spans.append(RedactionSpan(match.start(), match.end(), "IP_ADDRESS", 0.95, "regex", match.group(0)))

        return spans

    def _detect_gliner_spans(
        self,
        text: str,
        ner_model: Any,
        policy: str,
        threshold: float,
    ) -> List[RedactionSpan]:
        if ner_model is None or not text.strip():
            return []

        label_map = self._policy_labels(policy)
        label_list = list(label_map.keys())
        window_size = 1100
        overlap = 150
        step = max(1, window_size - overlap)
        spans: List[RedactionSpan] = []

        offset = 0
        text_len = len(text)
        while offset < text_len:
            chunk = text[offset : offset + window_size]
            try:
                with _GlinerPIIRegistry.gate.use():
                    preds = ner_model.predict_entities(chunk, label_list, threshold=threshold)
            except Exception as exc:
                print(
                    f"The detector for names and addresses failed at character {offset} of {text_len}, "
                    f"only the fixed rules cover the rest: {exc}",
                    file=sys.stderr,
                )
                break

            for ent in preds or []:
                s = offset + int(ent.get("start", 0))
                e = offset + int(ent.get("end", 0))
                lbl = str(ent.get("label", "")).strip().lower()
                score = float(ent.get("score", 0.0))
                if e <= s or lbl not in label_map:
                    continue
                ent_text = text[s:e]
                cleaned = ent_text.strip()
                if len(cleaned) < 3:
                    continue
                if TECH_IDENTIFIER_RE.match(cleaned):
                    continue
                if not _looks_like_data(label_map[lbl], cleaned, text[max(0, s - 40) : s]):
                    continue
                if PLACEHOLDER_SPAN_RE.search(ent_text):
                    continue
                spans.append(
                    RedactionSpan(
                        start=s,
                        end=e,
                        tag=label_map[lbl],
                        score=score,
                        source="gliner_pii",
                        entity_text=ent_text,
                    )
                )
            if offset + window_size >= text_len:
                break
            offset += step

        return spans

    @staticmethod
    def _merge_spans(text: str, candidates: List[RedactionSpan]) -> List[RedactionSpan]:
        protected = [(m.start(), m.end()) for m in PLACEHOLDER_SPAN_RE.finditer(text)]

        def _overlaps_protected(s: int, e: int) -> bool:
            return any(not (e <= ps or s >= pe) for ps, pe in protected)

        # Prefer deterministic rules (higher priority), then higher score, then longer span
        ordered = sorted(
            [c for c in candidates if not _overlaps_protected(c.start, c.end)],
            key=lambda c: (
                0 if c.source != "gliner_pii" else 1,
                -c.score,
                -(c.end - c.start),
                c.start,
            ),
        )
        accepted: List[RedactionSpan] = []
        for cand in ordered:
            if any(not (cand.end <= a.start or cand.start >= a.end) for a in accepted):
                continue
            accepted.append(cand)
        return sorted(accepted, key=lambda c: c.start)

    def sanitize_with_details(
        self,
        text: str,
        redact_pii: bool = True,
        block_injections: bool = True,
        pii_policy: Optional[str] = None,
        use_ner: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Sanitizes text and returns sanitized text, flags, backend info, and detected entity metadata."""
        if not text:
            return {
                "sanitized_text": text,
                "flags": [],
                "pii_backend": self.backend_status()["pii_backend"],
                "pii_policy": pii_policy or settings.pii_redaction_policy,
                "redacted_entities": [],
            }

        policy = (pii_policy or settings.pii_redaction_policy or "contact_and_secrets").strip().lower()
        if policy not in {"contact_and_secrets", "full_anonymization"}:
            policy = "contact_and_secrets"

        sanitized = text
        flags: List[str] = []
        redacted_entities: List[Dict[str, Any]] = []
        active_backend = "RegexChecksums"

        if redact_pii:
            det_spans = self._detect_deterministic_spans(sanitized)
            ner_model = self._get_ner_model(use_ner=use_ner)
            ner_spans: List[RedactionSpan] = []
            if ner_model is not None:
                active_backend = (
                    f"CustomNER({type(ner_model).__name__})+RegexChecksums"
                    if self._custom_ner_model is not None
                    else f"GLiNER({settings.pii_model_name})+RegexChecksums"
                )
                ner_spans = self._detect_gliner_spans(
                    sanitized,
                    ner_model=ner_model,
                    policy=policy,
                    threshold=settings.pii_score_threshold,
                )
            merged = self._merge_spans(sanitized, det_spans + ner_spans)
            if merged:
                chars = list(sanitized)
                for sp in reversed(merged):
                    placeholder = f"[REDACTED_{sp.tag}]"
                    chars[sp.start : sp.end] = list(placeholder)
                    redacted_entities.append(
                        {
                            "tag": sp.tag,
                            "source": sp.source,
                            "score": round(sp.score, 3),
                            "length": sp.end - sp.start,
                        }
                    )
                sanitized = "".join(chars)
                redacted_entities.reverse()
                flags.append("pii_redacted")

        if block_injections:
            injection_found = False
            for pattern in self.INJECTION_PATTERNS:
                if pattern.search(sanitized):
                    sanitized = pattern.sub("[BLOCKED_INJECTION_ATTEMPT]", sanitized)
                    injection_found = True
            if injection_found:
                flags.append("prompt_injection_detected")

        return {
            "sanitized_text": sanitized,
            "flags": flags,
            "pii_backend": active_backend,
            "pii_policy": policy,
            "redacted_entities": redacted_entities,
        }

    def sanitize_text(
        self,
        text: str,
        redact_pii: bool = True,
        block_injections: bool = True,
        pii_policy: Optional[str] = None,
        use_ner: Optional[bool] = None,
    ) -> Tuple[str, List[str]]:
        """Sanitizes text and returns (sanitized_text, triggered_flags)."""
        res = self.sanitize_with_details(
            text=text,
            redact_pii=redact_pii,
            block_injections=block_injections,
            pii_policy=pii_policy,
            use_ner=use_ner,
        )
        return res["sanitized_text"], res["flags"]


guardrails = SecurityGuardrails()
