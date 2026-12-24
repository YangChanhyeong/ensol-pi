"""Reuse the Orchestrator's loopback-only HTTP transport and Bubblewrap runner."""
import asyncio
import json
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Python 3.11 이상이 필요합니다.")

base = Path(__file__).resolve().parent
sys.path.insert(0, str((base if (base / "src").is_dir() else base.parent) / "src"))
from research_orchestrator.coding import check_copy, provider_config, source_name
from research_orchestrator.files import canonical, decode
from research_orchestrator.vllm import post


async def main(data):
    if data["op"] == "check":
        files, test, limit = data["files"], data["test"], data["nproc"]
        if not 32 <= limit <= 4096 or len(files) > 1500:
            raise ValueError("nproc 또는 파일 수 제한 초과")
        for name in files:
            source_name(name)
        return check_copy(files, test, limit)

    config = provider_config(Path(data["config"]))
    if data["op"] == "config":
        return {"model": config.model_name, "url": config.base_url,
                "prompt": config.max_prompt_tokens, "timeout": config.timeout}
    if data["op"] != "chat":
        raise ValueError("unknown request")
    body = {"model": config.model_name, "messages": data["messages"],
            "max_tokens": config.max_tokens, "temperature": config.temperature,
            "truncate_prompt_tokens": config.max_prompt_tokens}
    if config.json_mode:
        body["response_format"] = {"type": "json_object"}
    if config.enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}
    if config.reasoning_effort:
        body["reasoning_effort"] = config.reasoning_effort
    async with asyncio.timeout(config.timeout):
        response = decode(await post(config, canonical(body)))
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("출력 토큰 한도 초과: 변경을 작은 단위로 나누세요.")
    return {"content": choice["message"]["content"], "usage": response.get("usage")}


if __name__ == "__main__":
    try:
        print(json.dumps(asyncio.run(main(decode(sys.stdin.buffer.read())))))
    except TimeoutError:
        sys.exit("vLLM 응답 시간 초과")
    except Exception as exc:
        sys.exit(str(exc) or type(exc).__name__)
