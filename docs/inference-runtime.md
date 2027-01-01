# Should inference run in Blood?

Checked 2027-01-01. Answer: not now. Blood owns the text layer (numbers and G2P), and ONNX Runtime keeps running the acoustic model.

## What we know

The release graphs (ca and gl have the same operator set) use 50 ONNX operator types over 4429 nodes, including Conv, ConvTranspose, LSTM, LayerNormalization, Softmax, Resize, RandomNormalLike and blockwise int4 DequantizeLinear. A Blood runtime needs a kernel for each one that survives graph simplification, plus a model loader, and every model change could add another.

Blood 0.0.24 has what CPU kernels need: f32 and int8 SIMD, fused multiply-add, and the usual transcendental functions. `engine/src/net.blood` already runs a small int8 GRU. Two limits matter. Blood's WASM target is single-threaded, and its standard library has no GPU compute.

ONNX Runtime is fast enough today. On an Apple Silicon Mac the int4 Kitten model measured a real-time factor of 0.053 native, 0.135 in Chrome on one thread and 0.079 on four (measured 2026-12-22, one machine, no x86 or low-end phone).

Its weak point is size. In the browser the stock ONNX Runtime WASM binary is 14.8 MB raw (3.9 MB with brotli), out of 19.4 MB total.

## When to revisit

Try a reduced-operator ONNX Runtime build first. It keeps the kernels we already trust and has not been attempted.

If raw size still fails the budget, run a Blood spike on the heaviest operators only. Continue if all three hold: the spike is no more than twice as slow as single-threaded ONNX Runtime WASM, its audio passes the existing mel parity check, and the projected full runtime is under 1 MB.

## Not checked

Rust, Zig and pyscriptc were not benchmarked for inference, and the transcriber runtime was not assessed.
