import tempfile
from pathlib import Path

import httpx
import pytest
import respx

from dendrophis.llm.calibration import (
    ModelCapabilities,
    ModelOverrideStore,
    calibrate_model,
    check_parameter_support,
    detect_provider,
    extract_capabilities_from_metadata,
    is_param_rejected,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_ui,
]


def test_model_capabilities_to_from_dict():
    capabilities = ModelCapabilities(
        model_id="test-model",
        provider="test-provider",
        context_window=4096,
        max_tokens=2048,
        supports_streaming=True,
        supports_tools=False,
        supports_reasoning_effort=True,
        supports_caching=True,
        supports_prompt_cache=True,
        supports_prompt_cache_key=True,
        rejected_params=["param1"],
        requires_params=["param2"],
        test_results={"test": True},
        test_errors={"test_err": "some error"},
        raw_metadata={"raw_key": "raw_val"},
    )

    capabilities_dict = capabilities.to_dict()
    assert capabilities_dict["model_id"] == "test-model"
    assert capabilities_dict["context_window"] == 4096

    loaded_capabilities = ModelCapabilities.from_dict(capabilities_dict)
    assert loaded_capabilities.model_id == "test-model"
    assert loaded_capabilities.provider == "test-provider"
    assert loaded_capabilities.context_window == 4096
    assert loaded_capabilities.max_tokens == 2048
    assert loaded_capabilities.supports_streaming is True
    assert loaded_capabilities.supports_tools is False
    assert loaded_capabilities.supports_reasoning_effort is True
    assert loaded_capabilities.supports_caching is True
    assert loaded_capabilities.supports_prompt_cache is True
    assert loaded_capabilities.supports_prompt_cache_key is True
    assert loaded_capabilities.rejected_params == ["param1"]
    assert loaded_capabilities.requires_params == ["param2"]
    assert loaded_capabilities.test_results == {"test": True}
    assert loaded_capabilities.test_errors == {"test_err": "some error"}
    assert loaded_capabilities.raw_metadata == {"raw_key": "raw_val"}


def test_model_override_store_load_save():
    with tempfile.TemporaryDirectory() as temporary_directory:
        override_file_path = Path(temporary_directory) / "model_overrides.yaml"
        override_store = ModelOverrideStore(path=override_file_path)

        # Store should initially be empty
        assert len(override_store.list_models()) == 0

        # Save some capabilities
        capabilities = ModelCapabilities(model_id="test-model-1", provider="provider-1")
        override_store.set(capabilities)
        override_store.save()

        # Load back
        new_store = ModelOverrideStore(path=override_file_path)
        assert len(new_store.list_models()) == 1
        loaded_capabilities = new_store.get("test-model-1")
        assert loaded_capabilities is not None
        assert loaded_capabilities.model_id == "test-model-1"
        assert loaded_capabilities.provider == "provider-1"

        # Remove
        new_store.remove("test-model-1")
        new_store.save()

        fresh_store = ModelOverrideStore(path=override_file_path)
        assert len(fresh_store.list_models()) == 0


def test_detect_provider():
    assert detect_provider("https://api.deepinfra.com/v1/openai") == "deepinfra"
    assert detect_provider("https://openrouter.ai/api/v1") == "openrouter"
    assert detect_provider("https://api.mistral.ai/v1") == "mistral"
    assert detect_provider("https://api.anthropic.com/v1") == "anthropic"
    assert detect_provider("http://localhost:8000/v1") == "local"
    assert detect_provider("http://127.0.0.1:8080/v1") == "local"
    assert detect_provider("https://api.openai.com/v1") == "unknown"


def test_extract_capabilities_from_metadata():
    test_model_metadata = {
        "id": "model-1",
        "context_length": 8192,
        "max_tokens": 1024,
    }
    capabilities = extract_capabilities_from_metadata(test_model_metadata)
    assert capabilities.model_id == "model-1"
    assert capabilities.context_window == 8192
    assert capabilities.max_tokens == 1024

    # Test with nested metadata
    test_nested_metadata = {
        "id": "model-2",
        "metadata": {
            "context_length": 16384,
            "max_tokens": 4096,
        },
    }
    capabilities_nested = extract_capabilities_from_metadata(test_nested_metadata)
    assert capabilities_nested.model_id == "model-2"
    assert capabilities_nested.context_window == 16384
    assert capabilities_nested.max_tokens == 4096


@respx.mock
@pytest.mark.anyio
async def test_check_parameter_support():
    # Mock a successful post request
    respx.post("https://api.openai.com/v1/chat/completions").respond(status_code=200, json={"success": True})

    async with httpx.AsyncClient() as mock_client:
        is_supported, error_message = await check_parameter_support(
            client=mock_client,
            base_url="https://api.openai.com/v1",
            model_id="test-model",
            param_name="test_param",
            param_value="test_value",
            api_key="test_key",
        )
        assert is_supported is True
        assert error_message is None

    # Mock a failing post request
    respx.post("https://api.openai.com/v1/chat/completions").respond(
        status_code=400, json={"error": {"message": "Parameter not supported"}}
    )

    async with httpx.AsyncClient() as mock_client:
        is_supported, error_message = await check_parameter_support(
            client=mock_client,
            base_url="https://api.openai.com/v1",
            model_id="test-model",
            param_name="test_param",
            param_value="test_value",
            api_key="test_key",
        )
        assert is_supported is False
        assert error_message == "Parameter not supported"


@respx.mock
@pytest.mark.anyio
async def test_calibrate_model():
    with tempfile.TemporaryDirectory() as temporary_directory:
        override_file_path = Path(temporary_directory) / "model_overrides.yaml"
        override_store = ModelOverrideStore(path=override_file_path)

        # Mock the models endpoint
        respx.get("https://api.openai.com/v1/models").respond(
            status_code=200,
            json={
                "data": [
                    {
                        "id": "gpt-4",
                        "context_length": 8192,
                    }
                ]
            },
        )

        # Mock parameter checks (e.g. reasoning_effort supported, cache_control/prompt_cache_key not supported)
        respx.post("https://api.openai.com/v1/chat/completions").respond(
            status_code=400, json={"error": {"message": "Invalid parameter"}}
        )

        capabilities = await calibrate_model(
            model_id="gpt-4",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            force=True,
            store=override_store,
        )

        assert capabilities.model_id == "gpt-4"
        assert capabilities.context_window == 8192
        assert capabilities.supports_reasoning_effort is False  # mocked post returned 400
        assert "reasoning_effort" in capabilities.rejected_params

        # Test is_param_rejected function
        assert is_param_rejected("gpt-4", "reasoning_effort", store=override_store) is True
        assert is_param_rejected("gpt-4", "non-existent-param", store=override_store) is False


def test_calibration_prompt_screen():
    from dendrophis.ui.screens.calibration_prompt import CalibrationPromptScreen

    screen = CalibrationPromptScreen(model_id="test-model")
    assert screen._model_id == "test-model"


def test_app_check_and_prompt_calibration():
    from unittest.mock import MagicMock

    from dendrophis.llm.calibration import ModelOverrideStore
    from dendrophis.ui.app import DendrophisApp
    from dendrophis.ui.screens.calibration_prompt import CalibrationPromptScreen

    original_get = ModelOverrideStore.get
    ModelOverrideStore.get = MagicMock(return_value=None)

    try:
        app = MagicMock()
        DendrophisApp._check_and_prompt_calibration(app, "uncalibrated-model")

        app.push_screen.assert_called_once()
        args, _unused_kwargs = app.push_screen.call_args
        assert isinstance(args[0], CalibrationPromptScreen)
        assert args[0]._model_id == "uncalibrated-model"
    finally:
        ModelOverrideStore.get = original_get


def test_extract_capabilities_reads_max_model_len_and_vlm_metadata():
    caps = extract_capabilities_from_metadata(
        {"id": "Qwen4-35B-A3B-oQ6e-mtp", "model_type": "vlm", "max_model_len": 524288}
    )
    assert caps.context_window == 524288
    assert caps.supports_vlm is True


def test_extract_capabilities_vlm_from_input_modalities_and_context_length():
    caps = extract_capabilities_from_metadata({"id": "m", "input_modalities": ["text", "image"]})
    assert caps.supports_vlm is True
    caps2 = extract_capabilities_from_metadata({"id": "m", "context_length": 8192})
    assert caps2.context_window == 8192
    assert caps2.supports_vlm is False


@respx.mock
async def test_calibrate_model_probes_vlm_with_image():
    with tempfile.TemporaryDirectory() as temporary_directory:
        store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("https://api.openai.com/v1/models").respond(status_code=200, json={"data": [{"id": "some-model"}]})
        # All probes succeed, including the 1x1-PNG vision probe.
        respx.post("https://api.openai.com/v1/chat/completions").respond(status_code=200, json={"choices": []})
        caps = await calibrate_model(
            model_id="some-model",
            base_url="https://api.openai.com/v1",
            api_key="k",
            force=True,
            store=store,
        )
        assert caps.supports_vlm is True
        assert caps.supports_reasoning_effort is True


@respx.mock
async def test_calibrate_model_server_errors_are_inconclusive_not_negatives():
    with tempfile.TemporaryDirectory() as temporary_directory:
        store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("https://api.openai.com/v1/models").respond(status_code=200, json={"data": [{"id": "some-model"}]})
        # Every probe fails with a 500 (e.g. model failed to load).
        respx.post("https://api.openai.com/v1/chat/completions").respond(
            status_code=500, json={"error": {"message": "model failed to load"}}
        )
        caps = await calibrate_model(
            model_id="some-model",
            base_url="https://api.openai.com/v1",
            api_key="k",
            force=True,
            store=store,
        )
        assert caps.supports_reasoning_effort is True  # not poisoned by a server error
        assert caps.rejected_params == []
        assert "inconclusive (HTTP 500)" in caps.test_errors["reasoning_effort"]
        assert "inconclusive (HTTP 500)" in caps.test_errors["vlm"]


def test_extract_capabilities_prompt_cache_tag():
    caps = extract_capabilities_from_metadata({"id": "m", "tags": ["vision", "prompt_cache"]})
    assert caps.supports_prompt_cache is True
    caps2 = extract_capabilities_from_metadata({"id": "m", "tags": ["vision"]})
    assert caps2.supports_prompt_cache is False


@respx.mock
async def test_calibrate_model_cache_control_success_marks_caching_supported():
    with tempfile.TemporaryDirectory() as temporary_directory:
        store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("https://api.openai.com/v1/models").respond(status_code=200, json={"data": [{"id": "some-model"}]})
        respx.post("https://api.openai.com/v1/chat/completions").respond(status_code=200, json={"choices": []})
        caps = await calibrate_model(
            model_id="some-model",
            base_url="https://api.openai.com/v1",
            api_key="k",
            force=True,
            store=store,
        )
        assert caps.supports_caching is True  # cache_control probe got a 200
        assert caps.rejected_params == []


def test_extract_capabilities_handles_null_numeric_fields() -> None:
    """Null context_length/max_tokens at top level must not crash and should fall back to nested metadata."""
    caps = extract_capabilities_from_metadata(
        {
            "id": "null-fields-model",
            "context_length": None,
            "max_tokens": None,
            "metadata": {
                "context_length": 65536,
                "max_tokens": 8192,
            },
        }
    )
    assert caps.context_window == 65536
    assert caps.max_tokens == 8192


def test_override_store_handles_null_entries_and_collections() -> None:
    """Null YAML collections or corrupt single entries must not crash load() or is_param_rejected()."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        override_file_path = Path(temporary_directory) / "model_overrides.yaml"
        override_file_path.write_text(
            "models:\n"
            "  broken-model: null\n"
            "  valid-model:\n"
            "    model_id: valid-model\n"
            "    rejected_params: null\n"
            "    test_errors: null\n",
            encoding="utf-8",
        )
        override_store = ModelOverrideStore(path=override_file_path)
        loaded_valid = override_store.get("valid-model")
        assert loaded_valid is not None
        assert loaded_valid.rejected_params == []
        assert loaded_valid.test_errors == {}
        assert override_store.get("broken-model") is None
        assert is_param_rejected("valid-model", "reasoning_effort", store=override_store) is False


def test_detect_thinking_start_mode_cases() -> None:
    from dendrophis.llm.calibration import detect_thinking_start_mode

    assert detect_thinking_start_mode("4", "Let me think: 2+2=4") == "text"
    assert detect_thinking_start_mode("Let me add 2+2.</think>\n4", "") == "thinking"
    assert detect_thinking_start_mode("step 1<channel|>4", "") == "thinking"
    assert detect_thinking_start_mode("<think>2+2=4</think>4", "") == "text"
    assert detect_thinking_start_mode("4", "") == "text"
    assert detect_thinking_start_mode("", "") is None


def test_extract_leaked_stop_tokens() -> None:
    from dendrophis.llm.calibration import extract_leaked_stop_tokens

    assert extract_leaked_stop_tokens("The answer is 4.<|im_end|>") == ["<|im_end|>"]
    assert extract_leaked_stop_tokens("done<end_of_turn></s>") == ["<end_of_turn>", "</s>"]
    assert extract_leaked_stop_tokens("plain response") == []


@respx.mock
@pytest.mark.anyio
async def test_calibrate_model_detects_thinking_native_tools_and_leaked_stop() -> None:
    import json

    with tempfile.TemporaryDirectory() as temporary_directory:
        override_store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("http://localhost:8000/v1/models").respond(
            status_code=200,
            json={"data": [{"id": "local-thinker", "context_length": 65536}]},
        )

        def handle_completion(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "tools" in body:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "ping", "arguments": '{"value": "ok"}'},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                )
            messages = body.get("messages", [])
            if any(isinstance(msg, dict) and "reasoning_content" in msg for msg in messages):
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
            if body.get("max_tokens") == 96:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "2+2 is 4.</think>\n4<|im_end|>",
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        respx.post("http://localhost:8000/v1/chat/completions").mock(side_effect=handle_completion)

        capabilities = await calibrate_model(
            model_id="local-thinker",
            base_url="http://localhost:8000/v1",
            api_key="local-key",
            force=True,
            store=override_store,
        )

        assert capabilities.thinking_start_mode == "thinking"
        assert capabilities.supports_tools is True
        assert capabilities.tool_mode == "native"
        assert capabilities.preserve_reasoning == "always"
        assert capabilities.supports_stop is True
        assert capabilities.recommended_stop == ["<|im_end|>"]
        recommended = capabilities.get_applicable_llm_settings()
        assert recommended["thinking_start_mode"] == "thinking"
        assert recommended["tool_mode"] == "native"
        assert recommended["preserve_reasoning"] == "always"
        assert recommended["stop"] == ["<|im_end|>"]
        assert recommended["context_limit"] == 65536


@respx.mock
@pytest.mark.anyio
async def test_calibrate_model_xml_fallback_rejected_reasoning_stop_and_openrouter_responses() -> None:
    import json

    with tempfile.TemporaryDirectory() as temporary_directory:
        override_store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("https://openrouter.ai/api/v1/models").respond(
            status_code=200,
            json={"data": [{"id": "vendor/xml-model", "context_length": 32768}]},
        )

        def handle_completion(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "tools" in body:
                return httpx.Response(400, json={"error": {"message": "tools not supported"}})
            if "stop" in body:
                return httpx.Response(400, json={"error": {"message": "stop not supported"}})
            messages = body.get("messages", [])
            if any(isinstance(msg, dict) and "reasoning_content" in msg for msg in messages):
                return httpx.Response(400, json={"error": {"message": "unknown field reasoning_content"}})
            if any(isinstance(msg, dict) and "<tools>" in str(msg.get("content", "")) for msg in messages):
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '<tool_call>{"name": "ping", "arguments": {"value": "ok"}}</tool_call>',
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "4"}}]})

        respx.post("https://openrouter.ai/api/v1/chat/completions").mock(side_effect=handle_completion)
        respx.post("https://openrouter.ai/api/v1/responses").respond(
            status_code=404,
            json={"error": {"message": "responses endpoint unavailable"}},
        )

        capabilities = await calibrate_model(
            model_id="vendor/xml-model",
            base_url="https://openrouter.ai/api/v1",
            api_key="or-key",
            force=True,
            store=override_store,
        )

        assert capabilities.supports_tools is True
        assert capabilities.tool_mode == "xml"
        assert "tools" in capabilities.rejected_params
        assert capabilities.preserve_reasoning == "never"
        assert "reasoning_content" in capabilities.rejected_params
        assert capabilities.supports_stop is False
        assert "stop" in capabilities.rejected_params
        assert capabilities.use_responses_api is False
        assert capabilities.thinking_start_mode == "text"
        applicable = capabilities.get_applicable_llm_settings()
        assert applicable["tool_mode"] == "xml"
        assert applicable["preserve_reasoning"] == "never"
        assert applicable["use_responses_api"] is False
        assert applicable["stop"] is None


def test_apply_recommended_config_targets_active_yaml(tmp_path: Path) -> None:
    from dendrophis.config.loader import ConfigLoader
    from dendrophis.llm.calibration import apply_recommended_config_to_loader

    active_yaml = tmp_path / "omlx.yaml"
    active_yaml.write_text(
        "llm:\n"
        "  base_url: http://localhost:8000/v1\n"
        "  api_key: dummy\n"
        "  model: local-thinker\n"
        "  thinking_start_mode: null\n"
        "  tool_mode: auto\n"
        "  preserve_reasoning: always\n"
        "ui:\n"
        "  mode: tui\n",
        encoding="utf-8",
    )

    loader = ConfigLoader.load(config_path=str(active_yaml)).loader
    capabilities = ModelCapabilities(
        model_id="local-thinker",
        provider="local",
        context_window=65536,
        supports_reasoning_effort=False,
        thinking_start_mode="thinking",
        tool_mode="xml",
        preserve_reasoning="never",
        supports_stop=True,
        recommended_stop=["<|im_end|>"],
    )

    applied = apply_recommended_config_to_loader(capabilities, loader)
    assert applied["thinking_start_mode"] == "thinking"
    assert applied["tool_mode"] == "xml"
    assert applied["preserve_reasoning"] == "never"
    assert applied["stop"] == ["<|im_end|>"]
    assert applied["context_limit"] == 65536
    assert applied["reasoning_effort"] is None

    reloaded = ConfigLoader.load(config_path=str(active_yaml)).loader
    assert reloaded.path == active_yaml
    assert reloaded.config.llm.thinking_start_mode == "thinking"
    assert reloaded.config.llm.tool_mode == "xml"
    assert reloaded.config.llm.preserve_reasoning == "never"
    assert reloaded.config.llm.stop == ["<|im_end|>"]
    assert reloaded.config.llm.context_limit == 65536
    assert reloaded.config.ui.mode == "tui"


def test_llm_client_uses_calibrated_defaults_when_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dendrophis.config.schema import LLMConfig
    from dendrophis.llm import calibration as calibration_module
    from dendrophis.llm.client import LLMClient

    override_path = tmp_path / "model_overrides.yaml"
    monkeypatch.setattr(calibration_module, "OVERRIDE_FILE", override_path)
    monkeypatch.setattr(calibration_module, "_OVERRIDE_FILE_CACHE", None)

    store = ModelOverrideStore(path=override_path)
    store.set(
        ModelCapabilities(
            model_id="custom-local-model",
            provider="local",
            thinking_start_mode="thinking",
            tool_mode="native",
            preserve_reasoning="never",
            supports_stop=True,
            recommended_stop=["<|im_end|>"],
            rejected_params=["reasoning_content"],
        )
    )
    store.save()

    client = LLMClient(
        LLMConfig(
            base_url="http://localhost:8000/v1",
            api_key="dummy",
            model="custom-local-model",
            thinking_start_mode=None,
            tool_mode="auto",
            preserve_reasoning="always",
            stop=None,
        )
    )
    provider_context = client._make_provider_context()
    assert provider_context.sse_start_mode == "thinking"
    assert provider_context.use_xml_tools is False

    payload = client._build_payload(
        provider_context,
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "reasoning_content": "secret thought"},
            {"role": "user", "content": "next"},
        ],
        tools=None,
        enable_cache_control=False,
        tool_choice="auto",
    )
    assert payload["stop"] == ["<|im_end|>"]
    assistant_messages = [msg for msg in payload["messages"] if msg.get("role") == "assistant"]
    assert len(assistant_messages) == 1
    assert "reasoning_content" not in assistant_messages[0]


@respx.mock
@pytest.mark.anyio
async def test_calibrate_model_preserves_status_code_on_plain_text_400() -> None:
    """A non-JSON HTTP 400 error body must still be recorded as a 400 rejection, not inconclusive."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        override_store = ModelOverrideStore(path=Path(temporary_directory) / "model_overrides.yaml")
        respx.get("https://api.openai.com/v1/models").respond(
            status_code=200, json={"data": [{"id": "plain-err-model"}]}
        )
        respx.post("https://api.openai.com/v1/chat/completions").respond(
            status_code=400,
            content=b"Bad Request: unsupported parameter",
        )
        caps = await calibrate_model(
            model_id="plain-err-model",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            force=True,
            store=override_store,
        )
        assert "reasoning_effort" in caps.rejected_params
        assert "Bad Request: unsupported parameter" in caps.test_errors["reasoning_effort"]


def test_diff_and_format_calibration_changes() -> None:
    from dendrophis.llm.calibration import diff_calibration_changes, format_calibration_changes

    capabilities = ModelCapabilities(
        model_id="local-thinker",
        provider="local",
        context_window=262144,
        thinking_start_mode="thinking",
        tool_mode="native",
        preserve_reasoning="always",
        supports_stop=True,
    )
    current_yaml_llm = {
        "context_limit": 131072,
        "thinking_start_mode": None,
        "tool_mode": "auto",
        "preserve_reasoning": "always",
    }
    changes = diff_calibration_changes(capabilities, current_yaml_llm)
    assert set(changes.keys()) == {"context_limit", "thinking_start_mode", "tool_mode"}
    assert changes["context_limit"] == (131072, 262144)
    assert changes["thinking_start_mode"] == (None, "thinking")
    assert changes["tool_mode"] == ("auto", "native")
    formatted = format_calibration_changes(changes)
    assert "thinking_start_mode: null → thinking" in formatted
    assert "tool_mode: auto → native" in formatted
    assert "context_limit: 131072 → 262144" in formatted
    assert "preserve_reasoning" not in formatted


def test_local_payload_sets_chat_template_kwargs_enable_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local servers (oMLX/mlx-lm/vLLM) receive chat_template_kwargs.enable_thinking from reasoning_effort."""
    from dendrophis.config.schema import LLMConfig
    from dendrophis.llm import calibration as calibration_module
    from dendrophis.llm.client import LLMClient

    override_path = tmp_path / "model_overrides.yaml"
    monkeypatch.setattr(calibration_module, "OVERRIDE_FILE", override_path)
    monkeypatch.setattr(calibration_module, "_OVERRIDE_FILE_CACHE", None)

    gemma_on = LLMClient(
        LLMConfig(
            base_url="http://127.0.0.1:8000/v1",
            api_key="dummy",
            model="gemma-4-31B-it-qat-6bit",
            reasoning_effort="high",
        )
    )
    payload_on = gemma_on._build_payload(
        gemma_on._make_provider_context(),
        [{"role": "user", "content": "hi"}],
        tools=None,
        enable_cache_control=False,
        tool_choice="auto",
    )
    assert payload_on["reasoning_effort"] == "high"
    assert payload_on["chat_template_kwargs"] == {"enable_thinking": True}

    gemma_off = LLMClient(
        LLMConfig(
            base_url="http://127.0.0.1:8000/v1",
            api_key="dummy",
            model="gemma-4-31B-it-qat-6bit",
            reasoning_effort="none",
        )
    )
    payload_off = gemma_off._build_payload(
        gemma_off._make_provider_context(),
        [{"role": "user", "content": "hi"}],
        tools=None,
        enable_cache_control=False,
        tool_choice="auto",
    )
    assert payload_off["chat_template_kwargs"] == {"enable_thinking": False}

    # Remote provider must NOT receive local-only chat_template_kwargs.
    remote_client = LLMClient(
        LLMConfig(
            base_url="https://openrouter.ai/api/v1",
            api_key="dummy",
            model="google/gemma-4-31b-it",
            reasoning_effort="high",
        )
    )
    payload_remote = remote_client._build_payload(
        remote_client._make_provider_context(),
        [{"role": "user", "content": "hi"}],
        tools=None,
        enable_cache_control=False,
        tool_choice="auto",
    )
    assert "chat_template_kwargs" not in payload_remote

    # Rejected chat_template_kwargs in override store suppresses it.
    store = ModelOverrideStore(path=override_path)
    store.set(ModelCapabilities(model_id="gemma-4-31B-it-qat-6bit", rejected_params=["chat_template_kwargs"]))
    store.save()
    payload_rejected = gemma_on._build_payload(
        gemma_on._make_provider_context(),
        [{"role": "user", "content": "hi"}],
        tools=None,
        enable_cache_control=False,
        tool_choice="auto",
    )
    assert "chat_template_kwargs" not in payload_rejected


def test_gemma_sanitize_messages_folds_mid_system_and_drops_empty_assistant() -> None:
    """Gemma sanitization folds mid-conversation system turns to user and drops empty assistant stubs."""
    from dendrophis.config.schema import LLMConfig
    from dendrophis.llm.client import LLMClient

    messages = [
        {"role": "system", "content": "You are Dendrophis."},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": ""},
        {"role": "system", "content": "[Memory surfaced: use ruff]"},
        {"role": "user", "content": "second"},
    ]

    gemma_client = LLMClient(
        LLMConfig(base_url="http://127.0.0.1:8000/v1", api_key="dummy", model="gemma-4-31B-it-qat-6bit")
    )
    sanitized_gemma = gemma_client._sanitize_messages(messages, is_local=True)
    assert sanitized_gemma[0]["role"] == "system"
    assert all(msg["role"] != "system" for msg in sanitized_gemma[1:])
    assert not any(msg["role"] == "assistant" and not msg.get("content") for msg in sanitized_gemma)

    qwen_client = LLMClient(
        LLMConfig(base_url="http://127.0.0.1:8000/v1", api_key="dummy", model="Qwen4-35B-A3B-oQ6h-mtp")
    )
    sanitized_qwen = qwen_client._sanitize_messages(messages, is_local=True)
    assert any(msg["role"] == "system" for msg in sanitized_qwen[1:])
