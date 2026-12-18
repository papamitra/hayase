# DeepSeek V4.1 Flash expert ranking

`expert-profile.bin` is an unmodified copy of [Strata-DS ds41/data/expert-profile.bin](https://github.com/Jackwwg83/Strata-DS/blob/94130fa9f04a97f0851b659676d78071eadb0ed4/ds41/data/expert-profile.bin), distributed under the [MIT license](LICENSE). Copyright (c) 2026 Niko1221 and the Strata contributors.

SHA-256 `2594111663ec836627386da5fd51955897105b519e8e6a78e1e454b9f12d0dcc`

The [upstream profile description](https://github.com/Jackwwg83/Strata-DS/commit/90b82e417) reports 101,454 traced tokens, mostly document prefill. The table predates the 1214 release. Its STRP v1 data covers 40 layers with 384 experts each. It contains a permutation of all 15,360 pairs and the inverse permutation. It contains no hit counts or model weights.

Hayase uses the [VRAM prefix](https://github.com/Jackwwg83/Strata-DS/blob/94130fa9f04a97f0851b659676d78071eadb0ed4/src/ds41/vram_experts.cu#L155-L185) and [remaining RAM ranking](https://github.com/Jackwwg83/Strata-DS/blob/94130fa9f04a97f0851b659676d78071eadb0ed4/src/ds41/host_experts.cpp#L61-L75) at startup. Hayase manages cache replacement during inference.
