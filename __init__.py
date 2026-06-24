"""
1825 Toolkit
============

Personal custom node suite. Aggregates the node mappings from each module
and re-exports the two dictionaries ComfyUI looks for at load time:
`NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS`.
"""

from .lora_nodes import (
    NODE_CLASS_MAPPINGS as LORA_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as LORA_DISPLAY_NAME_MAPPINGS,
)

# Master mappings discovered by ComfyUI.
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# Merge each module's mappings into the master dictionaries.
NODE_CLASS_MAPPINGS.update(LORA_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(LORA_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
