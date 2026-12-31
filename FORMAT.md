# The weights file

One file holds a whole model: sizes, tokens and all weights. It comes with one of two contents, and the first one also in a small form for sending (below):

- **portable**: whole numbers and scales in plain row order, the same for every CPU. `tools/quantize/convert.py` writes it.
- **packed**: the same numbers in the order one CPU family wants. `quill --model portable.quill --pack packed.quill` writes it, once per machine.

Only a packed file is run. It is mapped into memory and used in place, so its pages are shared between processes and can be dropped by
the system. Packing at every start would put all weights into private memory instead. Packing only moves
numbers. The one exception: `Q8` codes that break the rule below are rounded again on AVX2.

## Container

All numbers are little-endian. Offsets count from the start of the file. Every tensor starts at a multiple of 64; gaps are zero.

```
0..8     "QUILL\0\0\x01"        the last byte is the version
8..16    length of the header in bytes, u64
16..     header, JSON in UTF-8
...      tensors
```

```json
{"layout": "portable",
 "config": {},
 "special": 255,
 "source": {"model": "CohereLabs/cohere-transcribe-2.0-nano", "sha256": "...", "mix": "name of the mix"},
 "tensors": {
   "enc.0.ff1.in":      {"type": "Q4", "rows": 4608, "cols": 768, "group": 64, "offset": 0, "length": 0,
                         "scales": {"type": "f16", "offset": 0, "length": 0}},
   "enc.0.ff1.in.bias": {"type": "f32", "offset": 0, "length": 0},
   "vocab.text":        {"type": "bytes", "offset": 0, "length": 0},
   "vocab.ends":        {"type": "u32", "offset": 0, "length": 0}}}
```

- `layout` is `portable`, or what `Packed::layout()` returns on the CPU the file was packed for. A CPU that has several sets of kernels takes the one that reads the file, and says so if another would be faster. A reader refuses a layout that none of its kernels can read. ARM has two layouts, one for CPUs with `smmla` (the `i8mm` feature) that are not Apple's and one for all others; x86-64 has one for AVX2 and one for VNNI. So a file packed on one server may have to be packed again on another.
- `config` is the model's published `config.json`, unchanged.
- `special`: tokens below this number are never printed.
- `vocab.text` is every token's piece, one after the other, in UTF-8. `vocab.ends` holds the end of each piece in it.
- The timestamp heads are left out. A reader must ignore tensors it does not know, so they can be added later.

## The small file

`quill --model portable.quill --shrink small.quill` writes a portable file in as few bytes as it can, without changing one number. It is for keeping and for sending: `--pack` and `--model` take it as they take the portable one, and `--restore` gives the portable one back, byte for byte. A packed file made from it is the same as one made from the portable file, so nothing is slower or larger afterwards. Only unpacking takes time, once.

```
0..8     "QUILL\0\0\x02"
8..16    length of the portable file, u64
16..20   length of the directory, u32
20..24   CRC-32 of bytes 0..20 and the directory
24..     directory, then the parts, one after the other without gaps
```

The directory is a row of whole numbers, 7 bits a byte, the lowest first, the top bit says that more follow: the number of parts, then for each part its kind, its number of pieces, for every piece the gap since the piece before it (from the start of the portable file for the first one) and its length, then the length of the part here, and last its CRC-32 as 4 plain bytes. What no piece covers is zero. The file ends with the last part. A file that is cut short, too long or damaged is refused.

| Kind | Holds |
|---|---|
| 0 | text and anything unknown; part 0 is the front of the portable file with its header |
| 1 | f32 values |
| 2 | u32 values that mostly grow |
| 3 | one `Q4` matrix: its codes and its `f16` scales |
| 4 | the codes of one `Q8` matrix |

Every part is one stream of a range coder and needs no other part, except that a matrix may refer to up to four matrices before it. `src/shrink.rs` is the exact description. In short, for 4-bit codes: a *unit* is a row or a column. Units may name vectors of other units (`Likeness`): the vector with which a hidden unit writes looks like those with which it reads, and each unit says how much of them to expect. The expected code, in quarters, and its expected distance, from what the column and the unit had so far, choose one of 2,665 tables of 16 counts. These start as normal distributions and learn. All of that is done in f32 with sums, products, quotients and square roots only, one after the other, so that every CPU gets the same.

## Matrices, portable

A matrix is `rows` (outputs) x `cols` (inputs), row by row. `weight[r][c] = code[r][c] * scale[r][c / group]`.

| Type | Codes | Bytes |
|---|---|---|
| `Q8` | i8, -127 to 127 | `rows * cols` |
| `Q4` | -8 to 7, two's complement, two per byte: the even column in the low half, the next one in the high half | `rows * cols / 2` |
| `F32` | the weights themselves, no `scales` and no `group` | `rows * cols * 4` |

- `group` inputs share one scale. It is 32, 64 or 128, or equal to `cols` (one scale per row). If it does not divide `cols`, the last
  group of every row is shorter.
- `scales` holds `rows * ceil(cols / group)` values, row by row, as `f32` or `f16`. **Scales can be negative**: the largest weight of a group
  may then sit on -8. A kernel must not assume a sign.
- There are no zero points.
- `Q8` for AVX2: cut each row into pieces of 8 inputs. Among the codes at 0, 1, 4 and 5 of a piece, the positive ones sum to at most 128 and
  the negative ones to at least -128. The same holds for those at 2, 3, 6 and 7. The converter's `window` mode (`group` 32) keeps this rule,
  so that one file gives the same numbers on every CPU. A file without it is valid, but AVX2 has to round those groups a second time.

## Which tensors

They are the engine's matrices, not the checkpoint's: see the table at the top of `src/weights.rs`. In short, matrices that read the same input
are stacked, the half of the feed-forward step is folded into its output matrix, the bridge is folded into `dec.N.cross.memory`, the BatchNorm
into `enc.N.conv.depth`, and the columns of `sub.out` are in (frequency, channel) order.

`dec.output` is also the token embedding. The file holds it once: the embedding of token `t` is row `t` of `dec.output`, times its scales.

`sub.conv` (9 inputs) is `F32`. All vectors are `f32`.

## The file for sounds

`--sounds` reads a safetensors file of its own. All tensors are `F32`. `__metadata__.sounds` is JSON in a string:

```json
{"layers": [3, 6], "inputs": 768, "width": 96,
 "convolutions": [{"taps": 5, "dilation": 1}],
 "kinds": [{"name": "laugh", "tag": "laughs", "on": 0.93, "off": 0.837, "least": 5, "gap": 6}]}
```

- `layers`: the network reads what comes out after so many encoder layers, in rising order, each with `inputs` values per frame of 80 ms.
- `first` has `layers * inputs` rows of `width` values, `conv.N` has `taps * width` rows of `width`, the oldest frame first, and `last` has `width` rows with one value per kind. Each has a `.bias`.
- A sound begins once a kind reaches `on`, reaches back and lasts as long as it stays above `off`, goes on over pauses of up to `gap` frames, and counts from `least` frames on.
