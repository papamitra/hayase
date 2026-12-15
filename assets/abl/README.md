# DeepSeek V4.1 Flash refusal suppression vectors

Pass `--uncensor assets/abl/v41-1214-mrfakename.abl` for Flash 1214 or `--uncensor assets/abl/v41-mrfakename.abl` for Flash 1017. Match the vector to the model revision.

Each file contains the rank-2 basis and per-layer strengths from mrfakename’s published `abliteration-edit.npz`. The conversion serializes the basis and strengths as little-endian float32 in Abyss ABL1 format. The adjacent [MIT license](LICENSE) is the full license from the vector’s source repository and applies to this asset.

## Flash 1214

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [Source `abliteration-edit.npz`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated/blob/3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7/abliteration-edit.npz) | 43,436 | `a9260cd27c35e3a363bac0b279e8f56557155ae85b5ed17de37d3bd33b8e76f4` |
| Bundled `v41-1214-mrfakename.abl` | 41,296 | `df3d064652dbfdee1b031e067a26143807be1eacd278138840c83700d94a39fa` |

[Upstream license](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated/blob/3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7/LICENSE)

## Flash 1017

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [Source `abliteration-edit.npz`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-abliterated/blob/cf5ca279b39307ec8aede44180ae4348919c5759/abliteration-edit.npz) | 43,334 | `83273cdbe06e65ad2852dd09e8d976a0e8ce3209788938add325989c20b63b02` |
| Bundled `v41-mrfakename.abl` | 41,296 | `832a0d8a352fb811a70b9d7253e1b716030df816d55a842db0f698ffbe8cd880` |

[Upstream license](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-abliterated/blob/cf5ca279b39307ec8aede44180ae4348919c5759/LICENSE) · [Abyss ABL1 exporter](https://github.com/zephel01/Abyss/blob/main/tools/abl_export.py)
