import os
import sys
import time
from types import SimpleNamespace

from openai import OpenAI
from anthropic import Anthropic


def prompt_for_api_key(provider):
    import getpass
    
    if provider == "openai":
        env_var = "OPENAI_API_KEY"
        prompt_msg = "Enter your OpenAI API key: "
    elif provider == "anthropic":
        env_var = "ANTHROPIC_API_KEY"
        prompt_msg = "Enter your Anthropic API key: "
    else:
        raise ValueError(f"Unknown provider: {provider}")
    
    if os.getenv(env_var):
        return os.getenv(env_var)
    
    try:
        api_key = getpass.getpass(prompt_msg)
        if not api_key.strip():
            raise ValueError("API key cannot be empty")
        api_key = api_key.strip()
        os.environ[env_var] = api_key
        return api_key
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        sys.exit(1)


class ClaudeResponsesAdapter:
    def __init__(self, api_key=None):
        self.client = Anthropic(api_key=api_key)

    def responses_create(self, model, instructions, input):
        assert len(input) == 1
        user_msg = input[0]
        claude_content = []

        for item in user_msg["content"]:
            if item["type"] == "input_text":
                claude_content.append({
                    "type": "text",
                    "text": item["text"],
                })

            elif item["type"] == "input_image":
                image_url = item["image_url"]

                if image_url.startswith("data:image/png;base64,"):
                    media_type = "image/png"
                    b64_data = image_url.replace("data:image/png;base64,", "")
                elif image_url.startswith("data:image/jpeg;base64,"):
                    media_type = "image/jpeg"
                    b64_data = image_url.replace("data:image/jpeg;base64,", "")
                else:
                    media_type = "image/jpeg"
                    b64_data = image_url.split("base64,")[-1]

                claude_content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": b64_data,
                    },
                })

        message = self.client.messages.create(
            model=model,
            max_tokens=8192,
            system=instructions,
            messages=[{
                "role": "user",
                "content": claude_content,
            }],
        )

        output_text = "".join(
            block.text for block in message.content
            if getattr(block, "type", None) == "text"
        )

        input_tokens = getattr(message.usage, "input_tokens", None)
        output_tokens = getattr(message.usage, "output_tokens", None)

        return SimpleNamespace(
            id=message.id,
            model=message.model,
            created_at=int(time.time()),
            output_text=output_text,
            usage=SimpleNamespace(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=(
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                ),
            ),
        )


class UnifiedLLMClient:
    def __init__(self, provider):
        self.provider = provider
        if provider == "openai":
            api_key = prompt_for_api_key(provider)
            self.client = OpenAI(api_key=api_key)
        elif provider == "anthropic":
            api_key = prompt_for_api_key(provider)
            self.client = ClaudeResponsesAdapter(api_key=api_key)
        else:
            raise ValueError(f"Unknown provider: {provider}")

        self.responses = self

    def create(self, model, instructions, input):
        if self.provider == "openai":
            return self.client.responses.create(
                model=model,
                instructions=instructions,
                input=input,
            )
        elif self.provider == "anthropic":
            return self.client.responses_create(
                model=model,
                instructions=instructions,
                input=input,
            )