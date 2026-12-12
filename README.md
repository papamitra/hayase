# Hayase

[日本語](README_ja.md)

Hayase is an experimental LLM inference engine written in Rust for Linux on amd64 (x86_64) and aarch64.

Hayase draws heavily on the [Abyss](https://github.com/zephel01/Abyss) implementation for inference design and performance optimizations.

## Build

With Rust, Cargo, and the GPU toolkit installed, run the command for your GPU from the repository root.

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

## Refusal suppression

Set `first_shard` to the first DeepSeek V4.1 Flash 1017 GGUF shard and `tokenizer_json` to the official tokenizer file. Run the command from the repository root. [Official tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

The bundled vector is mrfakename’s published `abliteration-edit.npz` converted to Abyss ABL1 format. `--uncensor` enables it for that run. [Source and checksums](assets/abl/README.md) · [MIT license (Copyright (c) 2023 DeepSeek)](assets/abl/LICENSE)

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE)

[Usage](gpu/README.md)
