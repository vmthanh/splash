# Comparing Splash on two 16 GB Macs

Start with Qwen3.6-35B-A3B for coding. It's a mixture-of-experts model.
Only a subset of experts runs for each token, and Splash streams the ones
that don't fit from SSD. The quantized file can exceed the GPU budget.
Splash supports specific [model families](../README.md#models) and their
DFlash2 drafts. An arbitrary 3B or 7B GGUF won't work.

| Text-only choice | Target download | Draft download | Published M4 mini decode |
| --- | ---: | ---: | ---: |
| [Qwen3.6-35B-A3B UD-Q2_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | 12.3 GB | [1.05 GB](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2/tree/main) | 47–48 tok/s |
| [Inkling-2-Mini UD-Q2_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | 9.14 GB | [0.99 GB](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/main) | 24–32 tok/s |

Sizes are approximate, excluding metadata, build files and caches. The
[upstream measurements](performance.md#smaller-ggufs-on-16-gb-macs) used
a 16 GB M4 mini with a 10-core GPU, four lanes and vision, with other apps
closed. They are reference points for model selection. Measure the M1 Pro
separately. Check generated code for correctness before choosing a 2-bit
model for daily use.

## Run on each Mac

Use the same checkout of `codex/m1-m2-support` on both machines. If you
received a Git bundle, clone it once with
`git clone -b codex/m1-m2-support splash-16gb.bundle splash-16gb`
and enter that directory. The Homebrew release targets M3 and later.

1. Use macOS 26.4+, Python 3.12–3.14 and [full Xcode with a recent Metal
   toolchain](README.md). The standalone Command Line Tools lack the Metal
   compiler. Open Xcode once, complete setup and select it under Xcode →
   Settings → Locations → Command Line Tools. If Metal is missing, install
   the [Metal Toolchain](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components)
   in Xcode's Components settings.
2. Plug in the MacBook, use the internal SSD for the model cache and close
   memory-heavy applications. From the repository root run:

   ```sh
   make platform-check
   make serve-16gb
   ```

   The launcher builds this checkout, checks the device and downloads Qwen
   and its draft on first use. Wait for Ready, then try a short prompt at
   <http://127.0.0.1:8000>. To use the smaller download instead, run:

   ```sh
   make serve-16gb MODEL=unsloth/Inkling-2-Mini-GGUF:UD-Q2_K_XL
   ```

3. In a second terminal in the same directory, run the matching command.
   Stop other requests while measuring. The benchmark uses port 8000.

   ```sh
   # MacBook Pro
   make bench-16gb MAC16_LABEL=m1pro-qwen-8k
   # Mac mini
   make bench-16gb MAC16_LABEL=m4-qwen-8k
   ```

   Use a different label for each model and context. The [benchmark](validate.md#speed-against-other-engines)
   warms up the server, sends 16 short coding prompts and two pairs of
   approximately 2K-token prompts with a cached replay. Outputs are capped
   at 128 tokens. Compare the time to first token, decode rate and cold vs
   replay latency. Check Activity Monitor → Memory for sustained yellow or
   red pressure and growth in swap during the run. Stop the server with Ctrl+C.
4. Copy the two JSON files from `build/` into one directory and pass their
   paths to `python3 dev/benchmarks/speed.py --report FILE1.json FILE2.json`.

## Tune one setting per run

The preset uses text only, one concurrent request and 8K context. This
leaves room for more experts on the GPU and limits state for competing
requests. It keeps the default int8 KV cache, automatic memory budget,
automatic expert streaming and DFlash2. Normal server defaults are unchanged.

- If memory pressure grows, try `make serve-16gb MAC16_CONTEXT=4K`. If other
  apps must stay open, try the following lower Metal budget. It can slow
  decoding by increasing SSD reads. It does not cap total process memory.

  ```sh
  ./splash serve --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL \
    --language-only --max-concurrent-requests 1 --max-context 8K --max-memory 9G
  ```

- If 8K is stable, try `make serve-16gb MAC16_CONTEXT=16K` before using a
  coding agent with a long system prompt. Repeat the same benchmark. A larger
  context can reduce the memory left for experts. See [memory planning](server.md#memory-and-context).
- Compare with the same model, draft revisions and power settings. For a
  fair comparison of repeated runs, restart the server each time and avoid
  reusing prompts before the benchmark. The short runs test speed. Run your
  own coding task and its tests separately to evaluate answer quality.
