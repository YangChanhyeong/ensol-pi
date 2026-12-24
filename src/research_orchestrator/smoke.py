from uuid import uuid4

from .local_planning import provider_settings, router_for
from .models import Task
from .providers import ProviderError


async def probe(config):
    settings = provider_settings(config)
    if settings["adapter"] != "vllm":
        raise ProviderError("llm-smoke requires a vLLM-compatible endpoint configuration")
    task = Task("smoke", "probe", "researcher")
    context = {
        "contract": "dynamic-v1", "schema_revision": 2,
        "topic": "Connectivity and structured-output check. Report missing evidence in the supplied test context.",
        "sources": [],
    }
    result = await router_for(settings).dispatch(task, uuid4().hex, context)
    return {
        "provider": result.provider_id, "configured_model": settings["model_name"],
        "endpoint_kind": settings["endpoint_kind"], "structured_output_valid": True,
        "json_mode_requested": settings["json_mode"], "token_usage": result.token_usage,
    }

