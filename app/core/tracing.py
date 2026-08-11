"""
Phoenix/OpenTelemetry tracing setup. Must be imported before any module
that constructs an OpenAI client (specifically: before client.py's
module-level `_client_instance = LLMClient()` runs), otherwise the
OpenAI SDK gets instantiated unpatched and calls won't be traced.
"""

from phoenix.otel import register
from openinference.instrumentation.openai import OpenAIInstrumentor

tracer_provider = register(
    project_name="ragbench",
    endpoint="http://localhost:4317",
)

result = OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
print(f"OpenAI instrumentation active: {result}")