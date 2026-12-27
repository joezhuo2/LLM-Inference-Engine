add_library(engine_core
  bench/chat_prompts.cpp
  bench/csv.cpp
  bench/metrics.cpp
  bench/trace.cpp
  bench/workload.cpp
  core/tensor.cpp
  core/version.cpp
  kv/cache_size.cpp
  kv/block_manager.cpp
  loader/checksum.cpp
  loader/gguf.cpp
  loader/gguf_weights.cpp
  loader/mapped_file.cpp
  loader/safetensors.cpp
  loader/tensor_parallel.cpp
  loader/weight_layout.cpp
  model/config.cpp
  model/deepseek_config.cpp
  model/expert_plan.cpp
  model/expert_passes.cpp
  model/engram.cpp
  model/weights.cpp
  sampling/params.cpp
  sched/graph_buckets.cpp
  sched/paged_batch.cpp
  sched/request.cpp
  sched/scheduler.cpp
  sched/speculative.cpp
  tokenizer/bpe.cpp
  tokenizer/chat.cpp
  tokenizer/text_stream.cpp
  tokenizer/tokenizer.cpp
)
target_include_directories(engine_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(engine_core PUBLIC nlohmann_json::nlohmann_json PRIVATE engine_sentencepiece utf8proc)

add_library(engine_server
  server/broadcaster.cpp
  server/chat_api.cpp
  server/cors.cpp
  server/host_check.cpp
  server/http_server.cpp
  server/metrics_window.cpp
  server/prometheus.cpp
  server/serving_loop.cpp
  server/stop_matcher.cpp
)
target_link_libraries(engine_server PUBLIC engine_core PRIVATE httplib::httplib)

add_executable(engine app/main.cpp app/bench_command.cpp app/checksum_command.cpp
  app/generate_command.cpp app/serve_command.cpp)
target_compile_definitions(engine PRIVATE ENGINE_HAS_CUDA=$<BOOL:${ENGINE_CUDA}>
  ENGINE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
target_link_libraries(engine PRIVATE engine_core engine_server CLI11::CLI11)

if(ENGINE_CUDA)
  add_library(engine_kernels
    kernels/add.cu
    kernels/add_rmsnorm.cu
    kernels/all_reduce.cu
    kernels/attention.cu
    kernels/broadcast.cu
    kernels/embedding.cu
    kernels/embedding_fast.cu
    kernels/experts.cu
    kernels/flash_prefill.cu
    kernels/fp8_kv.cu
    kernels/gemm.cpp
    kernels/gemm_fp8.cu
    kernels/gemm_quant.cu
    kernels/paged_attention.cu
    kernels/paged_attention_grouped.cu
    kernels/paged_attention_v2.cu
    kernels/paged_attention_split.cu
    kernels/patch_token_ids.cu
    kernels/sparse_attention.cu
    kernels/rmsnorm.cu
    kernels/rope.cu
    kernels/rope_fast.cu
    kernels/swiglu.cu
    kernels/swiglu_fast.cu
    kernels/write_kv.cu
    kernels/smoke.cu
    sampling/greedy.cu
    sampling/sample.cu
  )
  target_include_directories(engine_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(engine_kernels PUBLIC engine_core CUDA::cudart CUDA::cublas)

  add_library(engine_runtime
    runtime/bench.cpp
    runtime/checksum.cpp
    runtime/decode_graphs.cpp
    runtime/device_buffer.cpp
    runtime/draft_model.cpp
    runtime/expert_mlp.cpp
    runtime/generate.cpp
    runtime/kv_cache.cpp
    runtime/model_runner.cpp
    runtime/op_timer.cpp
    runtime/paged_runner.cpp
    runtime/pinned_buffer.cpp
    runtime/qk_norm.cpp
    runtime/quantize.cpp
    runtime/sampler.cpp
    runtime/serve.cpp
    runtime/sharded_layer.cpp
    runtime/sharded_runner.cpp
    runtime/weights.cpp
  )
  set_source_files_properties(runtime/quantize.cpp PROPERTIES COMPILE_OPTIONS -O3)
  target_include_directories(engine_runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(engine_runtime PUBLIC engine_kernels)
  target_link_libraries(engine PRIVATE engine_runtime)

  add_library(engine_server_gpu server/gpu_backend.cpp)
  target_link_libraries(engine_server_gpu PUBLIC engine_server engine_runtime)
  target_link_libraries(engine PRIVATE engine_server_gpu)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/practice/CMakeLists.txt")
  add_subdirectory(practice)
endif()