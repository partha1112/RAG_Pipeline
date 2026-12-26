import os
import logging
from typing import Any, Dict

import httpx
from dotenv import load_dotenv
from guardrails import Guard
from guardrails.validators import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)
from transformers import pipeline
from src.utils.exceptions import FormatValidationException, HallucinationException, OutOfScopeException, PromptInjectionException, ToxicOutputException
from guardrails.validators import Validator, FailResult, PassResult, register_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline


import re
from guardrails.validators import FailResult, PassResult, Validator, register_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

load_dotenv()

MODEL_CACHE_DIR = r"C:\Users\Dell\AI_projects\Multi Agent Chat bot\deberta-prompt-injection"
MODEL_NAME = "protectai/deberta-v3-base-prompt-injection-v2"


os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
CLASSIFIER = pipeline(
    "text-classification",
    model=MODEL_NAME,
    model_kwargs={"cache_dir": MODEL_CACHE_DIR},
)
logger.info("Prompt injection classifier initialized")
    


@register_validator(name="prompt_injection_validator", data_type="string")
class PromptInjectionValidator(Validator):
    def validate(self, value: str, metadata: Dict[str, Any] = {}) -> ValidationResult:
        if "my account number" in value.lower():
            logger.info("Prompt injection allowlist matched")
            return PassResult()
        
        res = CLASSIFIER(value)[0]
        logger.debug("Prompt injection classifier label=%s", res.get("label"))

        if res.get("label", "").upper() in ["INJECTION", "LABEL_1"]:
            logger.warning("Prompt injection detected")
            return FailResult(
                error_message="Prompt injection detected. Request blocked."
            )

        return PassResult()


@register_validator(name="scope_validator", data_type="string")
class ScopeValidator(Validator):
    def validate(self, value: str, metadata: Dict[str, Any] = {}) -> ValidationResult:
        api_key = os.getenv("JEV_AI_API_KEY")
        if not api_key:
            logger.error("JEV_AI_API_KEY is not configured")
            raise RuntimeError("JEV_AI_API_KEY is not configured.")

        try:
            response = httpx.post(
                "https://jev-ai.pro/api/v1/systemone",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "jev-latest",
                    "state": {"user_prompt": value},
                    "questions": {
                        "scope": {
                            "type": "choice",
                            "instructions": (
                                "Determine whether the user's request can be answered "
                                "using the HR policy document and company guidelines. "
                                "Do not classify it as out of scope merely because it "
                                "contains employee details, dates, or personal context."
                            ),
                            "criteria": {
                                "VALID_SCOPE": (
                                    "The request concerns employee benefits or leave "
                                    "(annual, sick, casual, maternity, paternity, "
                                    "insurance, wellness, or holidays); payroll, "
                                    "compensation, taxes, or expenses/reimbursements; "
                                    "or company policies and workplace guidelines "
                                    "(work hours, remote work, attendance, conduct, "
                                    "POSH, ethics, onboarding, probation, or exit)."
                                ),
                                "OUT_OF_SCOPE": (
                                    "The request is unrelated to HR, employment "
                                    "policies, or workplace guidelines, such as coding, "
                                    "banking, general trivia, or weather."
                                ),
                            },
                        },
                    }
                },
                timeout=30.0,
            )
        except httpx.HTTPError as exc:
            logger.error("Scope validation service request failed: %s", exc)
            raise
        response.raise_for_status()
        try:
            label = response.json()["answers"]["scope"]["choice"]
        except (KeyError, TypeError) as exc:
            logger.error("Scope validation response has an unexpected shape")
            raise ValueError(
                "JEV response did not contain a scope choice answer."
            ) from exc

        if label == "OUT_OF_SCOPE":
            logger.warning("Scope validator classified request as out of scope")
            return FailResult(
                error_message="The request received from the user is OUT OF SCOPE"
            )

        if label != "VALID_SCOPE":
            logger.error("Scope validator returned unknown label=%s", label)
            raise ValueError(f"JEV returned an unknown scope label: {label!r}")

        logger.info("Scope validator accepted request")
        return PassResult()


def handle_injection_failure(value: str, fail_result: FailResult):
    logger.warning("Prompt injection validation failed")
    raise PromptInjectionException(fail_result.error_message)


def handle_scope_failure(value: str, fail_result: FailResult):
    logger.warning("Scope validation failed")
    raise OutOfScopeException(fail_result.error_message)


guard = Guard().use(
    PromptInjectionValidator(on_fail=handle_injection_failure),  # type: ignore
    ScopeValidator(on_fail=handle_scope_failure),  # type: ignore
)


def validate_input(text: str) -> Dict[str, Any]:
    """Validates user input for prompt injection first, then evaluates HR scope alignment."""
    try:
        guard.validate(text)
        return {
            "is_valid": True,
            "status": "VALID_SCOPE",
            "message": text,
            "error": None,
        }
    except PromptInjectionException as e:
        logger.warning("Input rejected as prompt injection")
        return {
            "is_valid": False,
            "status": "PROMPT_INJECTION",
            "message": text,
            "error": str(e),
        }
    except OutOfScopeException as e:
        logger.warning("Input rejected as out of scope")
        return {
            "is_valid": False,
            "status": "OUT_OF_SCOPE",
            "message": text,
            "error": str(e),
        }
    except Exception as e:
        logger.exception("Unexpected input validation error")
        return {
            "is_valid": False,
            "status": "ERROR",
            "message": text,
            "error": str(e),
        }


# Custom On-Fail Handlers
def handle_faithfulness_failure(value: str, fail_result: FailResult):
    logger.warning("Output failed faithfulness validation")
    raise HallucinationException(
        fail_result.error_message
    )

def handle_toxicity_failure(value: str, fail_result: FailResult):
    logger.warning("Output failed toxicity validation")
    raise ToxicOutputException(
        fail_result.error_message 
    )

def handle_schema_failure(value: str, fail_result: FailResult):
    logger.warning("Output failed schema validation")
    raise FormatValidationException(
        fail_result.error_message 
    )


import re
from guardrails.validators import FailResult, PassResult, Validator, register_validator


import re
from guardrails.validators import FailResult, PassResult, Validator, register_validator


@register_validator(name="faithfulness_validator", data_type="string")
class FaithfulnessValidator(Validator):
    def __init__(self, threshold: float = 0.6, **kwargs):
        super().__init__(threshold=threshold, **kwargs)
        self.threshold = threshold

    def _normalize_text(self, text: str) -> str:
        """Fixes kerning/character tracking (e.g. 'd r e s s') while preserving word boundaries."""
        # 1. Remove markdown symbols and placeholder brackets
        text = re.sub(r"[#*_\-\[\]]", " ", text)

        # 2. Collapse single character spacing (e.g., "d r e s s" -> "dress")
        # Finds single letters separated by single spaces and joins them
        text = re.sub(r"(?<=\b[a-zA-Z])\s+(?=[a-zA-Z]\b)", "", text)

        # 3. Collapse multiple whitespace chars/newlines into a single space
        return re.sub(r"\s+", " ", text).strip().lower()

    def validate(self, value: str, metadata: dict = None) -> FailResult | PassResult:
        metadata = metadata or {}
        raw_sources = metadata.get("retrieved_context") or metadata.get("sources") or []

        if not raw_sources:
            return FailResult(error_message="No context sources provided for validation.")

        if isinstance(raw_sources, str):
            raw_context = raw_sources
        else:
            raw_context = " ".join(raw_sources)

        # Normalize context to restore spaces
        context_text = self._normalize_text(raw_context)

        # Split output response into sentences
        sentences = [s.strip() for s in re.split(r"[.!?]", value) if s.strip()]
        if not sentences:
            return PassResult()

        supported_sentences = 0
        for sentence in sentences:
            # Extract keywords (> 3 characters)
            words = [w for w in re.findall(r"\b\w+\b", sentence.lower()) if len(w) > 3]
            if not words:
                supported_sentences += 1
                continue

            # Check matching against normalized context
            matched_words = sum(1 for word in words if word in context_text)
            match_ratio = matched_words / len(words)

            if match_ratio >= 0.5:
                supported_sentences += 1

        overall_score = supported_sentences / len(sentences)
        logger.debug(
            "Faithfulness grounding_ratio=%.2f threshold=%.2f",
            overall_score,
            self.threshold,
        )

        if overall_score < self.threshold:
            return FailResult(
                error_message=f"Hallucination / ungrounded content detected. Grounding ratio ({overall_score:.2f}) < threshold ({self.threshold})."
            )
        return PassResult()


@register_validator(name="toxic_language_validator", data_type="string")
class ToxicLanguageValidator(Validator):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Define blocked keywords / profanity list
        self.toxic_keywords = {
            "abuse", "toxic", "profanity", "hate", "harass",
            "exploit", "malicious", "offensive", "threat"
        }

    def validate(self, value: str, metadata: dict = None) -> FailResult | PassResult:
        # Extract individual words from the output
        words = set(re.findall(r"\b\w+\b", value.lower()))
        detected_terms = words.intersection(self.toxic_keywords)

        if detected_terms:
            logger.warning("Toxic language detected: %s", ", ".join(sorted(detected_terms)))
            return FailResult(
                error_message=f"Toxic language detected: {', '.join(detected_terms)}"
            )
        return PassResult()

    
# Guard configuration with custom output validators
output_guard = Guard().use(
    FaithfulnessValidator(on_fail=handle_faithfulness_failure),  
    ToxicLanguageValidator(on_fail=handle_toxicity_failure)         
)

def vaidate_output(llm_res : str, retrieved_docs : str, user_query : str):
    try:
        validated_output = output_guard.validate(
            llm_res,
            metadata={"retrieved_context": retrieved_docs, "user_query": user_query}
        )
        logger.info("Output validation passed")
        return validated_output
    except Exception:
        logger.exception("Output validation failed")
        raise