#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for the Venice LLM service.

Focused on the automatic model-fallback behaviour: when the primary model is
rate-limited or hits a transient server error, the request is retried against
the configured fallback models in order, and the active model is restored to
the primary on full exhaustion.
"""

import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import RateLimitError

from pipecat.services.venice.llm import VeniceLLMService


def _build_service(**kwargs) -> VeniceLLMService:
    """Construct a VeniceLLMService with the OpenAI client patched out."""
    with patch.object(VeniceLLMService, "create_client"):
        return VeniceLLMService(api_key="test-key", **kwargs)


def _rate_limit_error() -> RateLimitError:
    request = httpx.Request("POST", "https://api.venice.ai/api/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("rate limited", response=response, body=None)


class TestVeniceLLMServiceInit:
    def test_default_model(self):
        service = _build_service()
        assert service._settings.model == "qwen3-5-35b-a3b"
        assert service._settings.fallback_models == []
        assert service._chain == ["qwen3-5-35b-a3b"]

    def test_fallback_models_init_arg(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                model="qwen3-next-80b",
                fallback_models=["google-gemma-4-31b-it", "qwen3-5-35b-a3b"],
            )
        )
        assert service._settings.model == "qwen3-next-80b"
        assert service._chain == [
            "qwen3-next-80b",
            "google-gemma-4-31b-it",
            "qwen3-5-35b-a3b",
        ]


class TestVeniceFallback:
    @pytest.mark.asyncio
    async def test_primary_success_no_fallback(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                model="qwen3-235b", fallback_models=["llama-3.3-70b"]
            )
        )
        sentinel = object()
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.get_chat_completions",
            new=AsyncMock(return_value=sentinel),
        ) as mock_super:
            result = await service.get_chat_completions(MagicMock())

        assert result is sentinel
        assert mock_super.await_count == 1
        # Active model unchanged because the primary succeeded.
        assert service._settings.model == "qwen3-235b"

    @pytest.mark.asyncio
    async def test_falls_back_on_rate_limit(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                model="qwen3-235b", fallback_models=["llama-3.3-70b"]
            )
        )
        sentinel = object()
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.get_chat_completions",
            new=AsyncMock(side_effect=[_rate_limit_error(), sentinel]),
        ) as mock_super:
            result = await service.get_chat_completions(MagicMock())

        assert result is sentinel
        assert mock_super.await_count == 2
        # Active model switched to the fallback that served the request.
        assert service._settings.model == "llama-3.3-70b"

    @pytest.mark.asyncio
    async def test_raises_and_restores_primary_when_all_fail(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                model="qwen3-235b", fallback_models=["llama-3.3-70b"]
            )
        )
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.get_chat_completions",
            new=AsyncMock(side_effect=[_rate_limit_error(), _rate_limit_error()]),
        ) as mock_super:
            with pytest.raises(RateLimitError):
                await service.get_chat_completions(MagicMock())

        assert mock_super.await_count == 2
        # Primary restored after exhausting all candidates.
        assert service._settings.model == "qwen3-235b"

    @pytest.mark.asyncio
    async def test_duplicate_fallback_models_are_deduped(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                model="qwen3-235b",
                fallback_models=["qwen3-235b", "llama-3.3-70b", "llama-3.3-70b"],
            )
        )
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.get_chat_completions",
            new=AsyncMock(side_effect=[_rate_limit_error(), _rate_limit_error()]),
        ) as mock_super:
            with pytest.raises(RateLimitError):
                await service.get_chat_completions(MagicMock())

        # Only two distinct models attempted (primary + one unique fallback).
        assert mock_super.await_count == 2
        assert service._settings.model == "qwen3-235b"


class TestVeniceParameters:
    def test_strip_thinking_injected_by_default(self):
        service = _build_service()
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.build_chat_completion_params",
            return_value={"model": "venice-uncensored"},
        ):
            params = service.build_chat_completion_params(MagicMock())
        # Venice options must travel inside extra_body (not a top-level kwarg).
        assert "venice_parameters" not in params
        assert params["extra_body"]["venice_parameters"] == {
            "disable_thinking": True,
            "strip_thinking_response": True,
            "include_venice_system_prompt": False,
        }

    def test_strip_thinking_disabled(self):
        service = _build_service(
            settings=VeniceLLMService.Settings(
                disable_thinking=False,
                strip_thinking_response=False,
                include_venice_system_prompt=True,
            )
        )
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.build_chat_completion_params",
            return_value={"model": "venice-uncensored"},
        ):
            params = service.build_chat_completion_params(MagicMock())
        assert "extra_body" not in params


class TestProactiveRateLimitRouting:
    def _service(self):
        return _build_service(
            settings=VeniceLLMService.Settings(model="primary", fallback_models=["secondary"])
        )

    def test_near_request_limit_routes_to_fallback(self):
        service = self._service()
        now = time.time()
        # Primary is down to 1 request of 100 and its window hasn't reset yet.
        service._update_state_from_headers(
            "primary",
            {
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "1",
                "x-ratelimit-reset-requests": str(now + 30),
            },
            now,
        )
        assert service._is_near_limit("primary", now) is True
        # Fallback preferred while the primary is near its limit.
        assert service._choose_order(now) == ["secondary", "primary"]

    def test_returns_to_primary_after_window_resets(self):
        service = self._service()
        now = time.time()
        # Near limit, but the reset time is already in the past → window reset.
        service._update_state_from_headers(
            "primary",
            {
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": str(now - 5),
            },
            now,
        )
        assert service._is_near_limit("primary", now) is False
        assert service._choose_order(now) == ["primary", "secondary"]

    def test_healthy_primary_stays_primary(self):
        service = self._service()
        now = time.time()
        service._update_state_from_headers(
            "primary",
            {
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "80",
                "x-ratelimit-reset-requests": str(now + 30),
            },
            now,
        )
        assert service._is_near_limit("primary", now) is False
        assert service._choose_order(now) == ["primary", "secondary"]

    def test_near_token_limit_routes_to_fallback(self):
        service = self._service()
        now = time.time()
        service._update_state_from_headers(
            "primary",
            {
                "x-ratelimit-limit-tokens": "1000000",
                "x-ratelimit-remaining-tokens": "1000",
                "x-ratelimit-reset-tokens": "20",  # duration form
            },
            now,
        )
        assert service._is_near_limit("primary", now) is True
        assert service._choose_order(now) == ["secondary", "primary"]

    def test_reset_parsing_epoch_vs_duration(self):
        now = 1_700_000_000.0
        # Milliseconds epoch (Venice's actual format) → converted to seconds.
        assert VeniceLLMService._parse_reset(1781375635801.0, now) == 1781375635.801
        # Large value → treated as absolute epoch (seconds) timestamp.
        assert VeniceLLMService._parse_reset(now + 60, now) == now + 60
        # Small value → treated as a duration from now.
        assert VeniceLLMService._parse_reset(45.0, now) == now + 45

    @pytest.mark.asyncio
    async def test_get_chat_completions_reads_headers(self):
        service = self._service()
        fake_stream = MagicMock()
        fake_stream.response = MagicMock()
        fake_stream.response.headers = {
            "x-ratelimit-limit-requests": "100",
            "x-ratelimit-remaining-requests": "5",
            "x-ratelimit-reset-requests": str(time.time() + 60),
        }
        with patch(
            "pipecat.services.openai.base_llm.BaseOpenAILLMService.get_chat_completions",
            new=AsyncMock(return_value=fake_stream),
        ):
            result = await service.get_chat_completions(MagicMock())

        assert result is fake_stream
        state = service._rate_states["primary"]
        assert state.limit_requests == 100
        assert state.remaining_requests == 5
