# The 30-block encoder warm start

`grown_config` in `dre.encoder.encoder` takes the 12400 model config and returns a config with `encoder.backbone.native_schedule = "GWNKFKFGWFKFGWNKFKGGWNKFKGFGWF"`. Save that config with native weights. The Rust `schedule` and `block_configs` remain the map to the original snapshot, not the native order.

| Original block (1-based) | Native block (1-based) | What starts there |
|---|---|---|
| 1–5 | 1–5 | Original blocks; read the early bank after 5 |
| — | 6–12 | New: KronHola, SwiGlu, Grassmann, Wavelet, SwiGlu, KronHola, SwiGlu |
| 6–19 | 13–26 | Original blocks in order (add 7 to the original index) |
| — | 27–29 | New: SwiGlu, Grassmann, Wavelet |
| 20 | 30 | Original double-width SwiGlu; then read the final bank |

Every original block keeps its trained source stream mixer. At native blocks 1, 13, 19, 20 and 26, Grassmann replaces retired attention and its output gate starts at zero. The other original operators keep their trained weights.

Each inserted block starts as the identity on the four streams. Only the rotation rows of its mixer projection and the rotation bias need to be zero: the read and write gates still operate. The operator adds zero through the Grassmann `output_gate`, the Wavelet `output.weight`, the bidirectional KronHola `output.weight` (after joining directions), or the SwiGlu `output.weight` (the down projection). These parameters are trainable from the first update.
