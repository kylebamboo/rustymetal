# Third-party notices

Third-party material distributed with this repository and its licence terms.

## Kimi-Linear chat template (MIT)

- What: the chat template `chat_template.jinja` of Kimi-Linear-48B-A3B-Instruct, kept byte for byte.
- Source: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct (model card: `license: mit`; the
  repository carries no licence file of its own, so the notice below is the `LICENSE` of the same
  authors' code repository, https://github.com/MoonshotAI/Kimi-Linear, fetched from
  https://raw.githubusercontent.com/MoonshotAI/Kimi-Linear/master/LICENSE).
- Where: `crates/rustymetal/tests/fixtures/kimi_linear_chat_template.jinja`; the renderings of it in
  `crates/rustymetal/tests/fixtures/kimi_linear_template_cases.json` are derived from it.

```
MIT License

Copyright (c) 2025 Moonshot AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Engram Unicode tables (Unicode-3.0)

The Engram normalization tables in `crates/reference/src/unicode_nfkc_tables.rs` derive from
the [Unicode 15.1.0 Character Database](https://www.unicode.org/Public/15.1.0/ucd/).

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## Sushi STQ codebooks and CPU decoder (MIT)

- What: STQ codebook tables (`spec1-w15`, `spec1-w16`, `pair1-w16-v1`, `pair1-w18-v3`, `pair1-v2`),
  bit-ring unpack & codeword decode rules, `Pack`/`PairMajor` tile layouts, and ordered F32 `H128`
  CPU reconstruction equations (attributed separately from EXL3).
- Source: https://github.com/beamivalice/sushi at commit
  `0a692570748786dbfa4b176230b47bda1916ab97` (upstream paths: `LICENSE`, `NOTICE`,
  `src/trellis_spec.zig`, `src/trellis/sources/expert_trellis.zig`, `src/trellis/linear.zig`,
  `src/trellis/layout.zig`, `src/bento/codecs/stq_tensor.zig`).
- Where: `crates/reference/src/transcode/stq.rs`, `crates/reference/src/transcode/stq/tables.rs`,
  `crates/reference/src/transcode/stq/tables/data.rs`, `crates/reference/src/transcode/stq/unpack.rs`,
  `crates/reference/src/transcode/stq/unpack/names.rs`, `crates/reference/src/transcode/stq/tests.rs`,
  `crates/reference/src/transcode/stq/tests/**`, and `crates/reference/tests/fixtures/transcode/stq/**`.

```
MIT License

Copyright (c) 2026 Theinruj Toranavikrai
Copyright (c) 2026 David Dalcu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
