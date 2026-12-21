"""Portable In-Context Sets (PICS)."""

__all__ = ["CompressionResult", "GenerationRequest", "PICSCompressor"]


def __getattr__(name):
    if name in {"CompressionResult", "GenerationRequest"}:
        from tfm_cc.context_compression import api

        return getattr(api, name)
    if name == "PICSCompressor":
        from .compressor import PICSCompressor

        return PICSCompressor
    raise AttributeError(name)
