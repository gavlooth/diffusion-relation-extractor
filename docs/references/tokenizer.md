# Tokenizer and source offsets — reference note (gate G2; milestones M1, M2)

Current implementation: `dre/data/tokenizer.py`. Rust paths, build commands and test names in this source note are historical at their recorded commits (or `78e1624` when unpinned); they are not current build instructions. The source mathematics, pinned references and requirements remain applicable unless a later adaptation is recorded.

Crate: `rust/crates/dre-text` (no Burn dependency). Spec: §0.1, §1.1, §6.1, §6.6, §9, §15.1 items 1–2, §15.2.

## Sources read

| Source | Version / commit |
|---|---|
| SentencePiece C++ runtime and trainer (vendored by `sentencepiece-sys` 0.14.0) | `VERSION.txt` = 0.2.1; upstream tag `v0.2.1` = commit `31646a467d2051eb904e0b45de3a73e91fe1c1e3` (https://github.com/google/sentencepiece) |
| SentencePiece docs [1,2,16]: options, special symbols, normalization | https://google.github.io/sentencepiece/doc/ — read 2026-10-13; repo `master` at `ab49d75a87c17affa43a158c3396eb237d2422ed` |
| SentencePiece Python README [15] (offset / byte-fallback convention) | `python/README.md` on `master` at `ab49d75a…` |
| Rust binding `sentencepiece` 0.14.0 + `sentencepiece-sys` 0.14.0 | https://github.com/danieldk/sentencepiece, commit `804ca8453c6d0f0799943e10a3aa07bd70807af2` ("Set version to 0.14.0"; no git tag exists for 0.14.0) |
| Unicode normalization: `unicode-normalization` 0.1.25 | crates.io |

Files checked in the vendored 0.2.1 sources: `src/sentencepiece_processor.cc` (`PopulateSentencePieceText`,
`Decode`), `src/sentencepiece_model.proto` (field numbers used by the contract check).

## Gate G2 answers

1. **Binding.** `sentencepiece` 0.14.0 with feature `static` builds the vendored SentencePiece 0.2.1 C++ library
   with cmake (no system `libsentencepiece` is installed here). `encode` returns `PieceWithId { piece, id, span }`
   where `span` is the byte range `[begin, end)` of the piece in the string passed in; byte-fallback pieces come
   back as their own pieces (`<0xF0>` …). The binding does not expose `ModelProto`; the crate reads the needed
   fields itself with `prost` 0.14.4 structs declaring only those fields (others are skipped). The binding has no
   training API.
2. **`spm_train`.** The same cmake build installs `spm_train` (0.2.1) into
   `rust/target/release/build/sentencepiece-sys-*/out/bin/`; it links `libsentencepiece_train.so` from `out/lib`, so
   it runs with `LD_LIBRARY_PATH=<out>/lib`. All §1.1 flags are accepted by this version.
3. **Byte-fallback offset convention** (0.2.1 `PopulateSentencePieceText`, matches the Python README): for an
   unknown character encoded as `n` byte pieces, pieces `1..n-1` get the empty span `[start, start)` at the
   character start, the last byte piece gets the whole character `[start, start + byte_len)`. Kept unchanged;
   test `tokenizer_contract` checks it on `𐀀` (4 byte pieces).

## Exact training flags (spec §1.1)

`dre_text::tokenizer_sentencepiece::train_flags(V)`:

```text
--model_type=unigram --byte_fallback=true --normalization_rule_name=identity
--remove_extra_whitespaces=false --add_dummy_prefix=false
--vocab_size=V --character_coverage=0.9995
--unk_id=0 --bos_id=1 --eos_id=2 --pad_id=3
--unk_piece=<unk> --bos_piece=<bos> --eos_piece=<eos> --pad_piece=<pad> --control_symbols=<doc>
```

The first five are the spec's literal flags. The special tokens are the §1.1 list in id order 0–4. `<doc>` is a
**control** symbol (not user-defined): per the SentencePiece special-symbols doc, control symbols are never
matched in input text, which keeps "special tokens never come from the source" true; the test encodes the literal
text `<doc> <bos> <pad>` and checks no special id appears.

Training binary (`rust/crates/dre-text/src/bin/train_tokenizer.rs`): streams NFC normalization into a temporary
file, so the 10-million-line production corpus is not copied into memory. In addition to the flags above,
it sets `hard_vocab_limit=true`, `allow_whitespace_only_pieces=true`, `split_by_unicode_script=true`,
`split_by_whitespace=true`, `input_sentence_size=0`, `shuffle_input_sentence=false`,
`seed_sentencepiece_size=4000000`, and `max_sentence_length=16384`. `--threads` defaults to 12 and
accepts only 1–12. It removes the temporary corpus, retains the `.vocab` listing, loads the model through
the runtime contract check, checks the requested piece count, and writes `<name>.json`
(`TokenizerConfig`: model file, vocab size, model sha256, vocab sha256, special tokens, flags used).

`check_tokenizer <config.json> <heldout.jsonl> <report.json>` checks a production 131,072-ID artifact
through that same loader, checks all 256 byte pieces, checks whitespace/special/Unicode edge cases and
raw-offset coverage, and reports bytes/token, characters/token, and byte-fallback share by language and
script. It requires at least 200 real held-out lines for every §1.1 regression language.

```sh
cd rust/crates/dre-text
OUT=../../target/release/build/sentencepiece-sys-<hash>/out
LD_LIBRARY_PATH=$OUT/lib ../../target/release/train_tokenizer --spm-train $OUT/bin/spm_train \
  --input tests/fixtures/tokenizer_corpus.txt --output-dir tests/fixtures --name fixture_unigram_4099 --vocab-size 4099
```

**Vocab checksum** (`vocab_sha256`): sha256 over the pieces in id order, each as `u32` little-endian byte length,
UTF-8 bytes, one type byte (proto `Type` value). `model_sha256` is the sha256 of the exact `.model` file. Loading
through a config refuses a mismatch of either, of the vocab size, or of the special-token ids.

## Load-time contract (spec §1.1, §15.2)

`SentencePieceTokenizer::from_model_bytes` reads `ModelProto` and refuses the model, listing every violation, unless:
`trainer_spec.model_type == UNIGRAM`, `trainer_spec.byte_fallback == true`, `normalizer_spec.name == "identity"`
with an empty `precompiled_charsmap`, `remove_extra_whitespaces == false`, `add_dummy_prefix == false`, no
denormalizer character map, and exactly 256 `BYTE` pieces. Proto2 defaults are applied for absent fields
(`model_type` UNIGRAM, `add_dummy_prefix` true, `remove_extra_whitespaces` true, `byte_fallback` false).
`tokenizer_contract_refusals` patches each property into the fixture model (protobuf merge of an appended message)
and checks each is refused with exactly one violation.

## Offsets: raw ↔ NFC ↔ tokens (M1 map)

Pipeline (spec §9): `SourceText` (owned bytes + sha256) → `normalize_nfc` → `SentencePieceTokenizer::encode`.
SentencePiece runs with the identity rule on the NFC text, so its piece spans are NFC byte offsets; each is mapped
to raw bytes through the alignment map (`TokenOffsets { normalized, raw, raw_widened }`).

Alignment map (`normalization_offsets.rs`), as PLAN M1 specifies:

- The raw text is cut before every character with canonical combining class 0 and `NFC_Quick_Check=Yes`; each
  segment is normalized on its own. `nfc_alignment` checks on 3000 random strings (combining marks, ZWJ, emoji
  and skin tones, Hangul L/V/T jamo, Arabic harakat, Hebrew points and presentation forms, Devanagari, Tibetan
  vowel signs, CJK compatibility singletons, any scalar) that the concatenation equals whole-text NFC.
- Segments NFC leaves unchanged are merged into runs; inside a run every character boundary maps exactly.
- A segment NFC changes is many-to-one (`e◌́` → `é`), one-to-many (`U+FB2A` → `U+05E9 U+05C1`), or reordered
  (`a◌̂◌̣` → `ậ`). An offset strictly inside it maps outward (start to segment start, end to segment end) and the
  span is flagged `widened`; at segment limits the map is exact both ways.
- Supplied entity spans keep their raw endpoints; output (§9 JSON) slices the raw source with them.
- Byte offsets are logical (storage) order; RTL text needs no special case.

## Whitespace serialization (spec §1.1: "test it explicitly")

With `escape_whitespaces=true` (SentencePiece default, not changed by the spec flags) a space is stored as `▁`
(U+2581) inside pieces and decoded back to a space. Consequences, tested in `tokenizer_contract`:

- Leading, trailing, repeated spaces, tabs, `\n`, `\r\n`, U+3000 and the empty string round-trip exactly
  (no collapse, no dummy prefix; the decoder strips a leading `▁` only when `add_dummy_prefix` or
  `remove_extra_whitespaces` is set — 0.2.1 `Decode`).
- A literal U+2581 in the source decodes to a space (`"a▁b"` → `"a b"`). Decode is therefore not a source
  recovery path; slicing the raw source with the token offsets rebuilds `"a▁b"` exactly. The RE model never
  decodes (spec §6.1), so this does not affect extraction.
- `spm_train` reads one sentence per line, so `\n`/`\r` never become pieces; they are encoded by byte fallback.

## Fixture model and measurements

`tests/fixtures/tokenizer_corpus.txt`: 436 lines written for this test (English, Greek, Basque, Arabic, Hebrew,
Farsi, Urdu, Hindi, Bengali, Tamil, Thai, Lao, Khmer, Chinese, Japanese, Korean, Vietnamese, Turkish, Finnish,
Hungarian, Swahili, Amharic, Armenian, Georgian, Russian, a few Spanish/German/French lines, mixed-language,
emoji/ZWJ). Model `fixture_unigram_4099.model` (V=4099; the corpus supports at most a few thousand pieces), model
sha256 `675207a1…6a46b11a`, vocab sha256 `6bda6490…fa441e9` (full values in `fixture_unigram_4099.json`).

`tokenizer_contract` on `tests/fixtures/regression_samples.tsv` (one unseen sentence per §1.1 regression language
plus Russian, mixed scripts, emoji/ZWJ/flags, combining marks, and Cherokee/Tifinagh/Mongolian/Linear B absent from
the corpus): `decode(encode(NFC(text))) == NFC(text)` for every line, zero `<unk>`. Per-script bytes/token,
chars/token and byte-fallback share are printed (`-- --nocapture`); e.g. Latin 1.91 bytes/token and 0.045 byte
share, Han 0.618, the rare-script line 0.811. These numbers describe the tiny fixture model only.

## Adaptations and discrepancies

- **Fixture vs production vocabulary.** Spec vocab 131072 waits for the D3 corpus; the fixture uses V=4099 with
  the same flags (PLAN D3).
- **Special tokens** are implemented as unknown (`<unk>`) and control symbols (`<bos> <eos> <pad> <doc>`), never
  user-defined symbols (see above). The spec lists names only.
- **Decode of literal U+2581** is lossy (SentencePiece whitespace escaping); handled by never using decode for
  source recovery, as spec §1.1 already requires.
- **Unicode code-point / grapheme offsets** (spec §1.1 "if useful") are not exposed; all offsets are UTF-8 bytes.
- **Unicode version.** NFC tables are those of `unicode-normalization` 0.1.25; the alignment test compares
  piecewise and whole-text NFC from the same tables.
- Retraining reproducibility (same bytes from the same corpus) was not measured; the fixture model is stored and
  pinned by sha256.
