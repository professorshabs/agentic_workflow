"""Atlas's inner coding engine (ADR 0002).

Plain async Python and Pydantic (ADR 0001): no agent framework. The modules here are
shared by the local OpenAI-compatible build harness (`harnesses/local_openai.py`) and the
chat drivers (`tui/drivers.py`, `tui/tools.py`), which stay thin adapters over them.
"""
