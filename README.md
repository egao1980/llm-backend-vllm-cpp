# llm-backend-vllm-cpp

[`llm-protocol`](https://github.com/egao1980/llm-protocol) backend over native [`vllm-cpp`](https://github.com/egao1980/vllm-cpp) (`localai-org/vllm.cpp` C ABI). Not HTTP.

Renamed from `llm-protocol-vllm-cpp` — product backends use `*-backend-*`.

`generate` / `stream-generate` → `vllm_chat` / `vllm_chat_stream`. Stream accumulates `delta.tool_calls` (OpenAI chunks) into `llm-tool-call-part`s; finish is `:tool-use` when any call is present. When the turn ends with finish `length`, a call whose arguments are not JSON (cut off) is dropped, in `generate` and `stream-generate`; with none left the finish is `:length` (0.4.2, #12). `respond` falls back to `items->turns` then `generate` (no `/responses` wire). `embed` → `vllm_embed` (pooling checkpoint; text engines refuse).

The published **linux/amd64** `vllm-cpp` overlay **is CUDA**. `make-vllm-cpp-backend` defaults `:device` to `vllm-cpp:default-device` (`:cuda` on linux/amd64, `:auto` elsewhere). Override with `:device` or `VLLM_DEVICE`. CPU linux and MLX are local `vllm-cpp` flavors, not extra OCI platforms.

```lisp
(asdf:load-system "llm-backend-vllm-cpp")
(let ((b (stack-llm-vllm-cpp:make-vllm-cpp-backend
          :model-path (uiop:getenv "VLLM_MODEL_PATH"))))
  (stack-llm:llm-response-text
   (stack-llm:generate b "ping" :settings '(:temperature 0 :max-tokens 32))))
```

`VLLM_MODEL_PATH` fills an omitted `:model-path`. Live: `VLLM_CPP_LIVE=1`. CI needs published `llm-protocol` + `vllm-cpp` on GHCR (`vllm-cpp` without an overlay still loads; generate skips).

## Agent loops (0.4.0)

- **Load options.** `make-vllm-cpp-backend` passes `:max-model-len :max-num-seqs :num-blocks :block-size :kv-cache-memory-bytes :kv-cache-dtype :enable-prefix-caching :max-num-batched-tokens :tool-parser :reasoning-parser :tokenizer-config-path :gpu-memory-utilization` to `vllm-cpp:load-engine` (vllm-cpp 0.2.3). Without `:num-blocks` or `:kv-cache-memory-bytes` the KV pool is 256 blocks (about 8k tokens for Qwen3, 4k for Qwen3.5).
- **Context window.** `llm:context-window` returns `:max-model-len` when given. Without it the engine sizes the length from its KV pool and vllm.cpp has no getter yet, so it falls back to the catalog / model info, else NIL (0.4.2, #11).
- **Extras.** `llm-settings-extra` keys are read as keywords or wire names (`:top-k` / `"top_k"`, `"max_tokens"`); any other wire-name key (`"chat_template_kwargs"`, `"presence_penalty"`, `"seed"`, ...) goes into the request body as written.
- **Tool calls.** vllm.cpp streams several calls in one reply; each becomes an `llm-tool-call-part` (an id is made when the engine sends none). A `:tool` turn with several results sends one `tool` message per result.
- **Usage.** Streams ask for `stream_options.include_usage`.
- **Tool turns end (0.4.1).** Needs vllm-cpp 0.2.4: before it, Qwen's eos resolved to -1, so the tool-call grammar could not stop and a turn repeated its call until `max_tokens`.
- **One call at a time.** A backend holds a lock around loading, chat, embedding and closing, so threads may share one.

Part of [cl-stack](https://github.com/egao1980/cl-stack) ([#195](https://github.com/egao1980/cl-stack/issues/195)).

## License

MIT — see [LICENSE](LICENSE).
