"""DeepSeek handles the actor. Speculative calls never inherit its credentials."""

DEEPSEEK = "https://api.deepseek.com"
QWEN = "Qwen/Qwen3.6-35B-A3B-FP8"
LOCAL = "http://127.0.0.1:18118/v1"


def check_endpoint(url, key):
    if url != (DEEPSEEK if key else LOCAL):
        raise ValueError("Only the official DeepSeek API and local Qwen are supported")


def worker_provider(actor):
    from specrua.ora.agent.providers import OpenAICompatibleProvider

    return OpenAICompatibleProvider(
        base_url=LOCAL,
        api_key="",
        timeout_seconds=actor.timeout_seconds,
        max_retries=actor.max_retries,
        reasoning_field="reasoning",
    )


def local_messages(messages):
    from specrua.ora.agent.providers.continuation import strip_provider_continuation

    messages = [strip_provider_continuation(m) for m in messages]
    for message in messages:
        message.pop("reasoning_content", None)
        message.pop("reasoning", None)
    return messages
