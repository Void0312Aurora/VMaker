from keyframe_studio.app.vlm_chat import (
    ResolvedVLMConfig,
    StreamEventType,
    VLMChatMessage,
    _sanitize_messages,
    run_vlm_chat,
    run_vlm_chat_stream,
)
from keyframe_studio.workspace import create_sample_project


def test_run_vlm_chat_executes_tool_loop(monkeypatch):
    bundle = create_sample_project()
    updated_bundle = bundle.model_copy(deep=True)
    updated_bundle.keyframe.camera.focal_length = 65.0
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tool_1",
                                "type": "function",
                                "function": {
                                    "name": "update_entity",
                                    "arguments": '{"entity_id": "camera_main", "patch": {"focal_length": 65.0}}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Camera focal length updated.",
                    }
                }
            ]
        },
    ]
    posted_messages = []

    def fake_post(messages, config, *, tools=None):
        posted_messages.append(messages)
        return responses[len(posted_messages) - 1]

    def fake_execute(tool_name, current_bundle, arguments):
        assert tool_name == "update_entity"
        assert arguments["entity_id"] == "camera_main"
        assert current_bundle.keyframe.actor.actor_id == "actor_main"
        return updated_bundle, {
            "entity_id": "camera_main",
            "type": "camera",
            "data": updated_bundle.keyframe.camera.model_dump(mode="json"),
        }

    monkeypatch.setattr("keyframe_studio.app.vlm_chat._post_openai_compatible_chat", fake_post)
    monkeypatch.setattr("keyframe_studio.app.vlm_chat.execute_agent_tool", fake_execute)

    reply, _, next_bundle, traces = run_vlm_chat(
        [VLMChatMessage(role="user", content="Tighten the shot.")],
        bundle,
        config=ResolvedVLMConfig(
            config_path="configs/runtime/vlm_chat.yaml",
            source_section="vlm",
            backend="openai",
            model="gpt-test",
            temperature=0.0,
            max_retries=0,
            base_url="https://example.test/v1",
            api_key="sk-test",
        ),
    )

    assert reply.content == "Camera focal length updated."
    assert next_bundle.keyframe.camera.focal_length == 65.0
    assert traces[0].tool_name == "update_entity"
    assert len(posted_messages) == 2
    assert posted_messages[0][0]["role"] == "system"
    assert posted_messages[1][-1]["role"] == "tool"


def test_sanitize_messages_preserves_server_tool_instructions():
    bundle = create_sample_project()
    sanitized = _sanitize_messages(
        [
            VLMChatMessage(role="system", content="Client-level note."),
            VLMChatMessage(role="user", content="Describe the current pose."),
        ],
        bundle,
    )
    assert sanitized[0].role == "system"
    assert "Use tools whenever state inspection or modification is needed." in sanitized[0].content
    assert "Client-level note." in sanitized[0].content


def test_run_vlm_chat_uses_anthropic_tool_protocol_for_claude(monkeypatch):
    bundle = create_sample_project()
    updated_bundle = bundle.model_copy(deep=True)
    updated_bundle.keyframe.camera.focal_length = 58.0
    calls = []

    responses = [
        {
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "update_entity",
                    "input": {"entity_id": "camera_main", "patch": {"focal_length": 58.0}},
                }
            ]
        },
        {
            "content": [
                {"type": "text", "text": "Camera focal length updated."}
            ]
        },
    ]

    def fake_post(system_prompt, messages, config, *, tools=None):
        calls.append((system_prompt, messages, tools))
        return responses[len(calls) - 1]

    def fake_execute(tool_name, current_bundle, arguments):
        assert tool_name == "update_entity"
        assert arguments["entity_id"] == "camera_main"
        return updated_bundle, {
            "entity_id": "camera_main",
            "type": "camera",
            "data": updated_bundle.keyframe.camera.model_dump(mode="json"),
        }

    monkeypatch.setattr("keyframe_studio.app.vlm_chat._post_anthropic_messages", fake_post)
    monkeypatch.setattr("keyframe_studio.app.vlm_chat.execute_agent_tool", fake_execute)

    reply, _, next_bundle, traces = run_vlm_chat(
        [VLMChatMessage(role="user", content="Tighten the shot.")],
        bundle,
        config=ResolvedVLMConfig(
            config_path="configs/runtime/vlm_chat.yaml",
            source_section="vlm",
            backend="openai",
            model="claude-opus-4-6-thinking",
            temperature=0.0,
            max_retries=0,
            base_url="https://example.test/v1",
            api_key="sk-test",
        ),
    )

    assert reply.content == "Camera focal length updated."
    assert next_bundle.keyframe.camera.focal_length == 58.0
    assert traces[0].tool_name == "update_entity"
    assert any(tool["name"] == "update_entity" for tool in calls[0][2])
    assert all("type" not in tool for tool in calls[0][2])
    assert calls[1][1][-1]["role"] == "user"
    assert calls[1][1][-1]["content"][0]["type"] == "tool_result"


def test_sanitize_messages_mentions_supported_pose_tools():
    bundle = create_sample_project()
    sanitized = _sanitize_messages([VLMChatMessage(role="user", content="Wave.")], bundle)
    assert "set_actor_pose_preset" in sanitized[0].content
    assert "unipose_generate_pose" in sanitized[0].content


def test_run_vlm_chat_stream_uses_anthropic_protocol(monkeypatch):
    bundle = create_sample_project()
    calls = {"count": 0}

    def fake_stream(system_prompt, messages, config, *, tools=None):
        calls["count"] += 1
        assert "Use tools whenever state inspection or modification is needed." in system_prompt
        assert messages[0]["role"] == "user"
        assert all("type" not in tool for tool in tools)
        if calls["count"] == 1:
            yield {"type": "tool_call_start", "index": 0, "id": "toolu_1", "name": "list_entities"}
            yield {"type": "tool_call_args", "index": 0, "args": "{}"}
            yield {"type": "done"}
            return
        yield {"type": "text_delta", "text": "Done."}
        yield {"type": "done"}

    def fake_execute(tool_name, current_bundle, arguments):
        assert tool_name == "list_entities"
        assert arguments == {}
        return current_bundle, {"entities": [{"id": "actor_main", "type": "actor"}]}

    monkeypatch.setattr("keyframe_studio.app.vlm_chat._stream_anthropic_messages", fake_stream)
    monkeypatch.setattr("keyframe_studio.app.vlm_chat.execute_agent_tool", fake_execute)

    streamed = list(
        run_vlm_chat_stream(
            [VLMChatMessage(role="user", content="List entities.")],
            bundle,
            config=ResolvedVLMConfig(
                config_path="configs/runtime/vlm_chat.yaml",
                source_section="vlm",
                backend="openai",
                model="claude-opus-4-6-thinking",
                temperature=0.0,
                max_retries=0,
                base_url="https://example.test/v1",
                api_key="sk-test",
            ),
        )
    )

    assert streamed[0].event_type == StreamEventType.TOOL_CALL_START
    assert any(event.event_type == StreamEventType.TOOL_RESULT for event in streamed)
    assert streamed[-1].event_type == StreamEventType.DONE
