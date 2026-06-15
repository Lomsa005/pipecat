#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Venice AI LLM service implementation.

Venice exposes an OpenAI-compatible chat completions endpoint at
``https://api.venice.ai/api/v1`` (see https://docs.venice.ai/api-reference).
This service extends :class:`OpenAILLMService` so that all of pipecat's
OpenAI streaming, tool-calling, and metrics machinery works unchanged.

Two Venice-specific behaviours are layered on top of the OpenAI base:

1. **Rate-limit-aware cascading model router.** Venice enforces per-minute
   request and token rate limits that vary by model tier, and surfaces the
   live state on every response via ``x-ratelimit-*`` headers
   (https://docs.venice.ai/api-reference/rate-limiting). This service keeps a
   model "chain" (the primary model plus an ordered list of fallbacks). It
   prefers the primary, but as the primary approaches its rate limit it
   *proactively* shifts new requests onto the next model in the chain — and
   automatically returns to the primary once its window resets. If a request
   still fails with ``429``/transient errors, it reactively retries the next
   model in the chain.

2. **Reasoning-block stripping.** Venice reasoning models emit their internal
   reasoning wrapped in ``<think>...</think>`` tags inside ``delta.content``.
   By default this service asks Venice to strip those blocks server-side via
   ``venice_parameters.strip_thinking_response`` so reasoning text is never
   forwarded to TTS.

Note: rate-limit state is tracked per service instance (i.e. per call). It is
not shared across worker processes, so this controls limits at the granularity
of a single conversation rather than globally across the deployment.
"""

import time
from dataclasses import dataclass, field

from loguru import logger
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncStream,
    InternalServerError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionChunk

from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService

VENICE_BASE_URL = "https://api.venice.ai/api/v1"

# Errors that indicate the current model is unavailable/overloaded and that the
# next model in the chain is worth trying. Auth/validation (4xx other than 429)
# errors are intentionally NOT retried since a different model won't help.
_FALLBACK_ERRORS = (
    RateLimitError,
    InternalServerError,
    APITimeoutError,
    APIConnectionError,
)

# When a 429 doesn't tell us when to retry, back the model off for this long.
_DEFAULT_BACKOFF_SECONDS = 60.0


@dataclass
class _RateState:
    """Last-observed rate-limit state for a single model."""

    limit_requests: float | None = None
    remaining_requests: float | None = None
    reset_requests_at: float | None = None  # epoch seconds
    limit_tokens: float | None = None
    remaining_tokens: float | None = None
    reset_tokens_at: float | None = None  # epoch seconds
    blocked_until: float | None = None  # epoch seconds; set on 429/backoff


@dataclass
class VeniceLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for VeniceLLMService.

    Adds Venice-specific options on top of the OpenAI-compatible settings.

    Parameters:
        fallback_models: Ordered list of model ids to cascade to as the primary
            model approaches its rate limit, or when a request fails with a
            rate-limit/transient error. The router always prefers the primary
            when it is available.
        rate_limit_threshold: Fraction of a model's per-minute request/token
            limit at or below which the model is considered "near" its limit
            and new requests are routed to the next available model in the
            chain. Defaults to ``0.15`` (15% headroom remaining).
        strip_thinking_response: When True (default), ask Venice to strip
            ``<think></think>`` reasoning blocks server-side so they are not
            forwarded to TTS.
    """

    fallback_models: list[str] = field(default_factory=list)
    rate_limit_threshold: float = 0.15
    disable_thinking: bool = True
    strip_thinking_response: bool = True
    include_venice_system_prompt: bool = False


class VeniceLLMService(OpenAILLMService):
    """Venice AI chat service with a rate-limit-aware cascading model router.

    Extends :class:`OpenAILLMService` to point at Venice's endpoint and to add
    proactive, header-driven model selection across a configured model chain
    plus reactive fallback on rate-limit/transient errors.
    """

    Settings = VeniceLLMSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = VENICE_BASE_URL,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Venice LLM service.

        Args:
            api_key: Venice API key for authentication.
            base_url: Venice OpenAI-compatible endpoint. Defaults to
                ``https://api.venice.ai/api/v1``.
            model: Primary model id. Defaults to ``qwen3-5-35b-a3b``.
            fallback_models: Ordered list of model ids to cascade to.
            settings: Runtime-updatable settings. When provided alongside the
                deprecated parameters, ``settings`` values take precedence.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.
        """
        default_settings = self.Settings(model="qwen3-5-35b-a3b")

        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        if fallback_models is not None:
            default_settings.fallback_models = list(fallback_models)

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            api_key=api_key,
            base_url=base_url,
            settings=default_settings,
            **kwargs,
        )

        # The configured cascade order: primary first, then fallbacks. This is
        # stable across turns even though ``self._settings.model`` is swapped to
        # whichever model serves a given request (so metrics attribute usage to
        # the model actually used).
        self._chain: list[str] = self._build_chain()
        self._rate_states: dict[str, _RateState] = {}

    def _build_chain(self) -> list[str]:
        """Build the deduplicated, ordered model chain (primary + fallbacks)."""
        candidates = [self._settings.model, *self._settings.fallback_models]
        seen: set[str] = set()
        return [m for m in candidates if m and not (m in seen or seen.add(m))]

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create a Venice API client (OpenAI-compatible)."""
        logger.debug(f"Creating Venice client with base_url {base_url}")
        return super().create_client(api_key, base_url, **kwargs)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build chat parameters, injecting Venice-specific options.

        Adds ``venice_parameters.strip_thinking_response`` so reasoning blocks
        are stripped server-side unless the caller has already supplied
        ``venice_parameters`` via ``settings.extra``.
        """
        params = super().build_chat_completion_params(params_from_context)

        # Venice-specific options must be sent via ``extra_body`` — the OpenAI
        # SDK rejects unknown top-level kwargs like ``venice_parameters``.
        venice_params: dict = {}
        if self._settings.disable_thinking:
            # For real-time voice we disable thinking: it keeps responses
            # streaming and low-latency. ``strip_thinking_response`` alone would
            # force Venice to buffer the whole reply (no streaming -> dead air /
            # missed pipeline heartbeats). Turn this off for smarter but slower
            # replies on reasoning models.
            venice_params["disable_thinking"] = True
        if self._settings.strip_thinking_response:
            # Belt-and-suspenders: strip any <think> blocks that still appear
            # (e.g. legacy think-tag models that ignore disable_thinking).
            venice_params["strip_thinking_response"] = True
        if not self._settings.include_venice_system_prompt:
            # Our agents supply their own system instruction; skip Venice's large
            # default prompt to save ~1.5k prompt tokens per call.
            venice_params["include_venice_system_prompt"] = False

        if venice_params:
            extra_body = dict(params.get("extra_body") or {})
            existing = dict(extra_body.get("venice_parameters") or {})
            for key, value in venice_params.items():
                existing.setdefault(key, value)
            extra_body["venice_parameters"] = existing
            params["extra_body"] = extra_body

        return params

    # ------------------------------------------------------------------
    # Rate-limit-aware routing
    # ------------------------------------------------------------------

    def _is_near_limit(self, model: str, now: float) -> bool:
        """Whether ``model`` is at/over its limit or near it (or backed off)."""
        state = self._rate_states.get(model)
        if state is None:
            return False  # No data yet → assume available.

        if state.blocked_until is not None and now < state.blocked_until:
            return True

        threshold = self._settings.rate_limit_threshold

        def _near(limit, remaining, reset_at) -> bool:
            if reset_at is not None and now >= reset_at:
                return False  # Window has reset since we last saw it.
            if limit and remaining is not None:
                return remaining <= max(1.0, limit * threshold)
            return False

        return _near(
            state.limit_requests, state.remaining_requests, state.reset_requests_at
        ) or _near(state.limit_tokens, state.remaining_tokens, state.reset_tokens_at)

    def _choose_order(self, now: float) -> list[str]:
        """Order the chain so available models come first (primary preferred)."""
        available = [m for m in self._chain if not self._is_near_limit(m, now)]
        near = [m for m in self._chain if self._is_near_limit(m, now)]
        return available + near

    @staticmethod
    def _parse_reset(value: float | None, now: float) -> float | None:
        """Normalize a reset header to epoch *seconds*.

        Venice returns reset headers as absolute Unix timestamps in
        *milliseconds* (e.g. ``1781375548061``). Older/other styles use epoch
        seconds or a plain duration. This handles all three:

        - ``> 1e12``: milliseconds epoch  -> seconds.
        - ``> 1e9``:  seconds epoch       -> as-is.
        - otherwise:  duration in seconds -> ``now + value``.
        """
        if value is None:
            return None
        if value > 1e12:
            return value / 1000.0
        if value > 1e9:
            return value
        return now + value

    def _update_state_from_headers(self, model: str, headers, now: float) -> None:
        """Update the model's rate-limit state from response headers."""
        if headers is None or not hasattr(headers, "get"):
            return

        def _f(key: str) -> float | None:
            raw = headers.get(key)
            if raw is None:
                return None
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None

        state = self._rate_states.setdefault(model, _RateState())
        state.limit_requests = _f("x-ratelimit-limit-requests") or state.limit_requests
        state.remaining_requests = _f("x-ratelimit-remaining-requests")
        state.limit_tokens = _f("x-ratelimit-limit-tokens") or state.limit_tokens
        state.remaining_tokens = _f("x-ratelimit-remaining-tokens")
        state.reset_requests_at = self._parse_reset(_f("x-ratelimit-reset-requests"), now)
        state.reset_tokens_at = self._parse_reset(_f("x-ratelimit-reset-tokens"), now)
        # A successful read clears any prior backoff.
        state.blocked_until = None

    def _mark_blocked(self, model: str, error: Exception, now: float) -> None:
        """Back a model off after a rate-limit/transient error."""
        state = self._rate_states.setdefault(model, _RateState())
        reset_at = None
        headers = getattr(getattr(error, "response", None), "headers", None)
        if headers is not None and hasattr(headers, "get"):
            raw = headers.get("x-ratelimit-reset-requests")
            try:
                reset_at = self._parse_reset(float(raw), now) if raw is not None else None
            except (TypeError, ValueError):
                reset_at = None
        state.blocked_until = reset_at or (now + _DEFAULT_BACKOFF_SECONDS)

    async def get_chat_completions(self, context: LLMContext) -> AsyncStream[ChatCompletionChunk]:
        """Get streaming completions, routing across the rate-limited chain.

        Picks the most-preferred model that is not near its limit, then falls
        through the remaining chain on rate-limit/transient errors. The active
        model (``self._settings.model``) is left set to whichever model served
        the request so downstream usage metrics are attributed correctly.

        Raises:
            The last error encountered if every model in the chain fails.
        """
        configured_primary = self._chain[0] if self._chain else self._settings.model
        now = time.time()
        order = self._choose_order(now)
        if not order:
            order = [configured_primary]

        last_error: Exception | None = None

        for index, model in enumerate(order):
            self._settings.model = model
            try:
                chunks = await super().get_chat_completions(context)
            except _FALLBACK_ERRORS as error:
                last_error = error
                self._mark_blocked(model, error, now)
                if index < len(order) - 1:
                    logger.warning(
                        f"{self}: model '{model}' failed ({type(error).__name__}); "
                        f"cascading to '{order[index + 1]}'"
                    )
                    continue
                self._settings.model = configured_primary
                logger.error(
                    f"{self}: all models exhausted ({order}); last error: {type(error).__name__}"
                )
                raise

            response = getattr(chunks, "response", None)
            self._update_state_from_headers(model, getattr(response, "headers", None), now)
            if model != configured_primary:
                logger.info(
                    f"{self}: primary '{configured_primary}' near/at its rate "
                    f"limit; served request with '{model}'"
                )
            return chunks

        # Unreachable in practice (order always has >= 1 entry).
        self._settings.model = configured_primary
        if last_error is not None:
            raise last_error
        raise RuntimeError("VeniceLLMService.get_chat_completions: no model configured")
