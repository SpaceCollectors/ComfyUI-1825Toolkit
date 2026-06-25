"""
1825 Toolkit - LoRA nodes
==========================

Provides `LocalPathLoraLoader`, a node that loads a LoRA from an arbitrary
absolute path on disk (instead of relying on ComfyUI's managed
`models/loras` folder). This is convenient when LoRAs live on a different
drive or in a shared library outside the ComfyUI tree.

The implementation follows current ComfyUI conventions:
  * weights are read with `comfy.utils.load_torch_file`
  * the LoRA is applied with `comfy.sd.load_lora_for_models`
No deprecated / internal helpers are used.

Behaviour highlights:
  * In-memory weight caching keyed on (path, mtime): the file is only
    re-read from disk when the path changes or the file is overwritten,
    mirroring the native ComfyUI `LoraLoader`.
  * `IS_CHANGED` reports the file's mtime so retraining/overwriting the
    LoRA on disk correctly invalidates the cache.
  * `clip` is optional, so UNet-only pipelines (no CLIP) are supported by
    the same node.
  * The sanitized, resolved path is returned as an output for debugging.
  * LoRA files are read into RAM with buffered I/O (never memory-mapped), so
    a stalled network share raises a descriptive Python error with transfer
    stats instead of triggering an uncatchable OS page-fault crash.
"""

import os
import io
import time
import logging

import comfy.utils
import comfy.sd

logger = logging.getLogger("1825Toolkit.LoRA")


class LocalPathLoraLoader:
    """Load and apply a LoRA from a raw, user-supplied filesystem path."""

    def __init__(self):
        # Cache of the most recently loaded LoRA so repeated executions that
        # do not change the file avoid a disk re-read (and, crucially, avoid
        # re-reading from a network share on every run).
        #   self._cache = (resolved_path, mtime, size, weights_dict)
        self._cache = None

    # Shown in the node's info panel and on hover in the ComfyUI frontend.
    DESCRIPTION = (
        "Load a LoRA from any absolute path on disk, outside ComfyUI's managed "
        "models/loras folder - handy for LoRAs on another drive or in a shared "
        "library.\n\n"
        "The path field is paste-tolerant: surrounding single/double quotes are "
        "stripped and mixed back/forward slashes are normalized for your OS, so "
        "pasting straight from Windows Explorer's 'Copy as path' just works. "
        "A missing file raises a clear error naming the exact path instead of "
        "silently failing.\n\n"
        "Weights are cached in RAM and only re-read when the path changes or the "
        "file is overwritten (e.g. after retraining). Files are read into memory "
        "with normal buffered I/O (no memory-mapping), so a network-share stall "
        "surfaces as a clear, catchable error instead of crashing the backend. "
        "CLIP is optional, so the node also works in UNet-only pipelines."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "Diffusion model to patch with the LoRA."},
                ),
                "lora_path": (
                    "STRING",
                    {
                        "default": "C:/path/to/your/lora.safetensors",
                        "multiline": False,
                        "tooltip": (
                            "Absolute path to the LoRA file (.safetensors/.pt/.ckpt). "
                            "Paste straight from Explorer's 'Copy as path' - "
                            "surrounding quotes are stripped and slashes are "
                            "normalized automatically. Forward or back slashes both "
                            "work. The cleaned path is shown on the 'resolved_path' "
                            "output."
                        ),
                    },
                ),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -20.0,
                        "max": 20.0,
                        "step": 0.01,
                        "tooltip": (
                            "How strongly the LoRA modifies the MODEL (UNet). "
                            "1.0 = full strength, 0.0 = no effect, negative inverts. "
                            "If both strengths are 0.0 the file is not loaded at all."
                        ),
                    },
                ),
                "strength_clip": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -20.0,
                        "max": 20.0,
                        "step": 0.01,
                        "tooltip": (
                            "How strongly the LoRA modifies the CLIP text encoder. "
                            "1.0 = full strength, 0.0 = no effect, negative inverts. "
                            "Ignored when no CLIP is connected."
                        ),
                    },
                ),
            },
            "optional": {
                # Optional so the node also works in UNet-only pipelines that
                # carry no CLIP. When omitted, the clip patch is skipped.
                "clip": (
                    "CLIP",
                    {
                        "tooltip": (
                            "CLIP text encoder to patch. Optional - leave it "
                            "unconnected for UNet-only pipelines; the clip patch is "
                            "then skipped and the CLIP output passes through as None."
                        )
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("MODEL", "CLIP", "resolved_path")
    OUTPUT_TOOLTIPS = (
        "The input MODEL patched with the LoRA (unchanged if both strengths are 0).",
        "The input CLIP patched with the LoRA (passes through unchanged, or None "
        "if no CLIP was connected).",
        "The sanitized, OS-normalized path that was actually loaded - wire to a "
        "Show Text node to verify the quote/slash cleanup.",
    )
    FUNCTION = "load_lora"
    CATEGORY = "1825 Toolkit/Loaders"

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sanitize_path(raw_path):
        """Clean a path string pasted from Windows Explorer / shells.

        Strips surrounding single or double quotes that copy-paste tends to
        add, trims whitespace, and normalizes slashes for the host OS via
        `os.path.normpath`.
        """
        if raw_path is None:
            raw_path = ""

        cleaned = raw_path.strip()

        # Remove a single matching pair of surrounding quotes (' or ").
        while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()

        # Strip any stray leading/trailing quote characters that remain
        # (handles unbalanced quotes from a partial paste).
        cleaned = cleaned.strip("'\"").strip()

        if not cleaned:
            return cleaned

        # Normalize mixed back/forward slashes to the OS convention.
        return os.path.normpath(cleaned)

    @classmethod
    def IS_CHANGED(cls, lora_path, strength_model, strength_clip, **kwargs):
        """Re-run when the path, strengths, or the file on disk change.

        Returning the file mtime means overwriting the LoRA (e.g. after
        retraining) invalidates the cached result even though the path
        string is identical.
        """
        clean_path = cls._sanitize_path(lora_path)
        mtime = ""
        if clean_path and os.path.exists(clean_path):
            try:
                mtime = os.path.getmtime(clean_path)
            except OSError:
                mtime = ""
        return f"{clean_path}|{mtime}|{strength_model}|{strength_clip}"

    # Read in 8 MB chunks so a mid-transfer failure (e.g. a network share
    # dropping) surfaces as a catchable Python error rather than the
    # uncatchable OS-level page fault you'd get from memory-mapping.
    _CHUNK = 8 * 1024 * 1024

    @classmethod
    def _read_file_bytes(cls, path):
        """Read the whole file into RAM with buffered I/O (never mmap).

        Returns the raw bytes, or raises RuntimeError with a descriptive
        message (including how far the transfer got) if the read fails.
        """
        size = os.path.getsize(path)
        if size == 0:
            raise ValueError(
                f"[1825Toolkit] LoRA file is empty (0 bytes): {path}"
            )

        chunks = []
        read = 0
        start = time.time()
        try:
            with open(path, "rb") as handle:
                while True:
                    chunk = handle.read(cls._CHUNK)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    read += len(chunk)
        except OSError as exc:
            pct = (read / size * 100.0) if size else 0.0
            raise RuntimeError(
                "[1825Toolkit] LocalPathLoraLoader: I/O error while reading the "
                f"LoRA file - got {read / 1e6:.1f} MB of {size / 1e6:.1f} MB "
                f"({pct:.0f}%) before failing.\n"
                f"  Path  : {path}\n"
                f"  Error : {exc}\n"
                "  If this file lives on a network share (UNC path / mapped "
                "drive), the connection most likely stalled or dropped mid-read. "
                "Copy the LoRA to a local disk, or check the network/SMB link."
            ) from exc

        data = b"".join(chunks)
        elapsed = max(time.time() - start, 1e-6)
        mbps = (read / 1e6) / elapsed
        msg = (
            f"[1825Toolkit] LoRA read OK: {read / 1e6:.1f} MB in {elapsed:.2f}s "
            f"({mbps:.0f} MB/s) - {os.path.basename(path)}"
        )
        logger.info(msg)
        print(msg)
        return data

    @staticmethod
    def _deserialize(path, data):
        """Turn raw file bytes into a state dict, without memory-mapping."""
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".safetensors":
                # safetensors.torch.load() parses an in-memory buffer (no mmap).
                from safetensors.torch import load as safetensors_load
                return safetensors_load(data)

            import torch
            state = torch.load(
                io.BytesIO(data), map_location="cpu", weights_only=True
            )
            # Mirror load_torch_file's unwrap of checkpoint-style dicts.
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            return state
        except Exception as exc:
            raise RuntimeError(
                "[1825Toolkit] LocalPathLoraLoader: failed to parse the LoRA "
                f"file - it may be corrupt, incomplete, or not a valid '{ext}' "
                f"tensor file.\n  Path  : {path}\n  Error : {exc}"
            ) from exc

    def _get_weights(self, clean_path):
        """Return LoRA weights for `clean_path`, using the cache when valid.

        The cache key is (path, mtime, size); on a hit we skip disk entirely,
        so the file is NOT re-read from a network share on repeated runs.
        """
        try:
            mtime = os.path.getmtime(clean_path)
            size = os.path.getsize(clean_path)
        except OSError:
            mtime, size = None, None

        if self._cache is not None:
            c_path, c_mtime, c_size, c_weights = self._cache
            if c_path == clean_path and c_mtime == mtime and c_size == size:
                print(f"[1825Toolkit] Using cached LoRA weights: {clean_path}")
                return c_weights

        data = self._read_file_bytes(clean_path)
        weights = self._deserialize(clean_path, data)
        self._cache = (clean_path, mtime, size, weights)
        return weights

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def load_lora(self, model, lora_path, strength_model, strength_clip, clip=None):
        clean_path = self._sanitize_path(lora_path)

        if not clean_path:
            raise FileNotFoundError(
                "[1825Toolkit] LocalPathLoraLoader: no LoRA path was provided. "
                "Please paste an absolute path to a .safetensors LoRA file."
            )

        if not os.path.exists(clean_path):
            raise FileNotFoundError(
                "[1825Toolkit] LocalPathLoraLoader: the LoRA file could not be "
                f"found.\n  Provided : {lora_path!r}\n  Resolved : {clean_path!r}\n"
                "Check that the path is correct, the drive is mounted, and the "
                "file actually exists at that location."
            )

        # Soft warning (not fatal): flag files that don't look like a LoRA so
        # an accidental path to the wrong file is caught early.
        ext = os.path.splitext(clean_path)[1].lower()
        if ext not in (".safetensors", ".pt", ".ckpt", ".bin"):
            print(
                "[1825Toolkit] LocalPathLoraLoader: warning - "
                f"'{clean_path}' has an unusual extension ('{ext}'). "
                "Expected a .safetensors/.pt/.ckpt LoRA file."
            )

        # If neither strength has any effect, skip loading entirely and pass
        # the pipes through unchanged.
        if strength_model == 0.0 and strength_clip == 0.0:
            return (model, clip, clean_path)

        # Read the LoRA weights (cached on (path, mtime)).
        lora_weights = self._get_weights(clean_path)

        # Apply to copies of the model/clip; ComfyUI returns new patched pipes.
        # `load_lora_for_models` tolerates clip=None and returns clip unchanged.
        model_lora, clip_lora = comfy.sd.load_lora_for_models(
            model, clip, lora_weights, strength_model, strength_clip
        )

        return (model_lora, clip_lora, clean_path)


# ---------------------------------------------------------------------------
# Node registration
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "LocalPathLoraLoader": LocalPathLoraLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LocalPathLoraLoader": "🔑 1825 - Load LoRA From Local Path",
}
