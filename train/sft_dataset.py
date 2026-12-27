"""Keep SFT tool definitions and arguments consistent with the rollout chat template."""

import json

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

from envs.toolfactory import ToolFactory


def _strip_arrow_nulls(value):
    """Arrow unifies nested struct fields across tools, padding unrelated parameters with null."""
    if isinstance(value, list):
        return [_strip_arrow_nulls(item) for item in value]
    if isinstance(value, dict):
        return {k: _strip_arrow_nulls(v) for k, v in value.items() if v is not None}
    return value


class ClaworksSFTDataset(MultiTurnSFTDataset):
    def _read_files_and_process(self):
        super()._read_files_and_process()
        schema = ToolFactory().tool_schemas()
        if self.tools is None or any(_strip_arrow_nulls(tools) != schema for tools in self.tools):
            raise ValueError("SFT tool schema differs from rollout. Rebuild the v2 data with current tools.")
        # Use the registry's key order too. The chat template serializes the schema into prompt tokens.
        self.tools = [schema] * len(self.tools)
        if self.enable_thinking is not None and any(self.enable_thinking):
            raise ValueError("Expected enable_thinking=False for every SFT example")

    def _build_messages(self, example):
        messages = super()._build_messages(example)
        for message in messages:
            for call in message.get("tool_calls") or []:
                function = call["function"]
                # The builder stores JSON text to avoid Arrow unifying heterogeneous argument objects.
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
                if not isinstance(function["arguments"], dict):
                    raise ValueError("SFT function arguments must decode to an object")
        return messages
