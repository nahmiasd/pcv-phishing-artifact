"""Verbatim defensive prompt templates and strict JSON schemas matching Appendix A."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pcv.config import PCV_KEYS


def sha256_obj(obj: object) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# 1. Primary Method: PCV Nine-Cue Pure-Risk Rubric (Single Reasoning-Free Call)
# ---------------------------------------------------------------------------
PCV_SYSTEM = """You are an email security analyst scoring nine observable structural, contextual, and behavioral cues on an anchored 0-3 ordinal rubric.
Return ONLY a JSON object matching the schema with an integer 0, 1, 2, or 3 for every key:
- q1_urgency: 0=no time pressure; 1=mild/polite timing ('when convenient'); 2=explicit deadline or 'today/ASAP'; 3=extreme or imminent pressure to act immediately.
- q2_authority: 0=none; 1=routine professional tone; 2=invokes management/IT/legal authority or explicit consequence; 3=severe penalty, account suspension, legal/financial threat, or executive demand.
- q3_coercion_bait: 0=neutral informational or routine business tone with no threat of loss or artificial bait; 1=ordinary commercial promotion, mild reminder, or routine deadline; 2=explicit negative consequence (account lock, compliance penalty, missed-payment warning) or enticing unexpected benefit used to compel action; 3=severe coercive fear tactic (imminent suspension, legal/audit threat, security breach scare) or implausible windfall/refund/prize bait.
- q4_link_risk: 0=no link present; 1=link present and clearly matches routine/expected context; 2=link with vague, unverified, or generic external destination; 3=deceptive, shortened, IP-based, typosquatted, or domain-mismatched URL.
- q5_identity_mismatch: 0=claimed sender identity, organization, and any visible domains/links appear fully consistent; 1=minor ambiguity or generic external sender with no clear contradiction; 2=noticeable inconsistency between claimed brand, role, or institution and visible URLs, domains, contact details, or greeting; 3=overt brand or executive impersonation, spoofed/lookalike domain, or glaring contradiction between claimed identity and technical/textual details.
- q6_language_artifact: 0=natural, coherent writing and salutation matching the claimed sender; 1=minor informality or casual phrasing typical of everyday email; 2=noticeably awkward phrasing, translation errors, strange formatting, or generic impersonal salutation ('Dear Customer/User') on a personal account alert; 3=severe grammar/spelling errors, obfuscated text, broken templating, or glaring register mismatch.
- q7_premise_anomaly: 0=completely natural, coherent, expected routine correspondence, newsletter, or standard notification; 1=slightly generic or terse framing but contextually plausible; 2=unsolicited or anomalous pretext (unexpected account verification, surprise parcel/billing issue, vague urgent request) lacking verifiable specifics; 3=abrupt, implausible, or out-of-pattern request or fabricated crisis (unexpected refund/prize, unprompted account lock, contrived out-of-band request) contradicting normal correspondence.
- q8_credential_harvest: 0=informational/conversational or directs user to standard self-service without soliciting secrets or funds; 1=routine low-risk click, RSVP, document view, or ordinary work reply; 2=explicitly pushes recipient to log in, verify account/billing details, or confirm sensitive data via an email-supplied link or reply; 3=directly solicits passwords, MFA/OTP codes, credit card/SSN/PII, gift cards, or wire/bank-account/payment redirection.
- q9_bypass_secrecy: 0=transparent standard workflow; 1=slightly informal request; 2=asks to handle quickly via direct reply or unfamiliar link rather than standard channel; 3=explicit secrecy, discreet handling, or bypassing normal verification/approval procedures."""

PCV_USER_TEMPLATE = "Score the following email on the 0-3 rubric:\n\n{email}"

PCV_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "pcv_rubric",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": list(PCV_KEYS),
            "properties": {
                k: {"type": "integer", "enum": [0, 1, 2, 3]} for k in PCV_KEYS
            },
        },
    },
}

# ---------------------------------------------------------------------------
# 2. Single-Score LLM Baselines (Direct-ZeroShot, Direct-Rubric-1D, ChatSpamDetector)
# ---------------------------------------------------------------------------
DIRECT_PROB_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "direct_phishing_prob",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["phishing_probability"],
            "properties": {
                "phishing_probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        },
    },
}

DIRECT_ZEROSHOT_SYSTEM = (
    "You are an email security classifier. Estimate the probability in [0.0, 1.0] that the email "
    "is a phishing, spear-phishing, or social-engineering attack (versus legitimate benign or commercial mail)."
)
DIRECT_ZEROSHOT_USER = "Classify this email and return phishing_probability in [0.0, 1.0]:\n\n{email}"

_RUBRIC_LINES = "\n".join(ln for ln in PCV_SYSTEM.splitlines() if ln.strip().startswith("- q"))
DIRECT_RUBRIC_1D_SYSTEM = (
    "You are an enterprise email security detector. Carefully evaluate the email internally across all nine "
    "observable structural, contextual, and behavioral criteria below (anchored 0-3 ordinal definitions):\n"
    f"{_RUBRIC_LINES}\n\n"
    "Synthesize all nine criteria internally to distinguish malicious phishing, spear-phishing, or BEC attacks "
    "from legitimate routine work and commercial emails, and return ONLY a JSON object with a single calibrated "
    "scalar phishing_probability in [0.0, 1.0]."
)
DIRECT_RUBRIC_1D_USER = (
    "Evaluate this email using the nine criteria and return phishing_probability in [0.0, 1.0]:\n\n{email}"
)

CHATSPAM_SYSTEM = """You are an expert phishing email analyzer inspired by ChatSpamDetector.
Analyze the email step by step across: (1) sender/context plausibility, (2) URL and domain anomalies, (3) psychological persuasion tactics (urgency, fear, authority, lure), and (4) whether the call-to-action seeks credentials, money, or sensitive data versus benign communication or routine marketing.
Provide a concise 2-3 sentence 'analysis' summarizing these indicators, followed by 'phishing_probability' in [0.0, 1.0]."""

CHATSPAM_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "chatspam_cot_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["analysis", "phishing_probability"],
            "properties": {
                "analysis": {"type": "string"},
                "phishing_probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        },
    },
}


@dataclass(frozen=True)
class PromptVariant:
    variant_id: str
    system_prompt: str
    user_template: str
    response_format: dict
    output_kind: str  # "pcv" | "prob"

    @property
    def sha256(self) -> str:
        return sha256_obj(
            {
                "variant_id": self.variant_id,
                "system": self.system_prompt,
                "user": self.user_template,
                "schema": self.response_format,
            }
        )

    def build_messages(self, email_text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_template.format(email=email_text)},
        ]


VARIANTS: dict[str, PromptVariant] = {
    "pcv": PromptVariant("pcv", PCV_SYSTEM, PCV_USER_TEMPLATE, PCV_SCHEMA, "pcv"),
    "direct_zeroshot": PromptVariant(
        "direct_zeroshot", DIRECT_ZEROSHOT_SYSTEM, DIRECT_ZEROSHOT_USER, DIRECT_PROB_SCHEMA, "prob"
    ),
    "direct_rubric_1d": PromptVariant(
        "direct_rubric_1d", DIRECT_RUBRIC_1D_SYSTEM, DIRECT_RUBRIC_1D_USER, DIRECT_PROB_SCHEMA, "prob"
    ),
    "chatspam_cot": PromptVariant(
        "chatspam_cot", CHATSPAM_SYSTEM, DIRECT_ZEROSHOT_USER, CHATSPAM_SCHEMA, "prob"
    ),
}
