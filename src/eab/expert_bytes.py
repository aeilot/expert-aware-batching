"""Bytes Paged Experts copies host-to-device for one routed expert.

A routed expert is three projections: gate and up (hidden -> moe_intermediate) and down
(moe_intermediate -> hidden). Paged Experts copies every per-expert tensor of the layer,
weights and scales alike, so a page-in moves the weights plus their scales.

DeepSeek-V4-Flash (``deepseek-ai/DeepSeek-V4-Flash`` config.json): hidden_size 4096,
moe_intermediate_size 2048, expert_dtype fp4. Check: 43 layers x 256 experts x the MXFP4 size
below is 137.1 GiB, the expert total the SGLang Paged Experts docs give for this model.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertShape:
    hidden: int
    intermediate: int

    @property
    def params(self) -> int:
        return 3 * self.hidden * self.intermediate

    @property
    def output_channels(self) -> int:
        return 2 * self.intermediate + self.hidden


DEEPSEEK_V4_FLASH = ExpertShape(hidden=4096, intermediate=2048)


def expert_bytes(shape: ExpertShape, fmt: str) -> int:
    """Bytes of one expert's weights and scales in ``fmt``.

    - ``bf16``: 2 bytes per parameter, no scales.
    - ``mxfp4``: 4-bit values plus one 1-byte (E8M0) scale per 32 values; the official
      DeepSeek-V4-Flash routed experts.
    - ``int8_per_channel``: 1 byte per parameter plus a float32 scale and a float32 offset per
      output channel. Assumed layout of the msModelSlim W8A8 checkpoint the ECB traces were
      recorded with (``DeepSeek-V4-Flash-w8a8-mtp``); the scales are under 0.3% of the total
      whatever their exact layout.
    - ``fp8_block128``: 1 byte per parameter plus a float32 scale per 128x128 block.
    """
    p = shape.params
    if fmt == "bf16":
        return 2 * p
    if fmt == "mxfp4":
        return p // 2 + p // 32
    if fmt == "int8_per_channel":
        return p + 8 * shape.output_channels
    if fmt == "fp8_block128":
        h, i = shape.hidden // 128, shape.intermediate // 128
        return p + 4 * 3 * h * i
    raise ValueError(f"unknown format {fmt}")


FORMATS = ("mxfp4", "int8_per_channel", "fp8_block128", "bf16")
