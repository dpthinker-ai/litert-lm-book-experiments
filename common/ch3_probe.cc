// Chapter 3 probe client for LiteRT-LM v0.20.0 (unmodified runtime, C API 1.0/1.1 via dlopen).
// Build: aarch64-linux-android31-clang++ -std=c++17 -O2 -static-libstdc++ -I<v0.20.0 source> \
//   experiments/ch3_probe.cc -ldl -o ch3_probe
#include "c/conversation.h"
#include "c/error_reporter.h"

#include <dlfcn.h>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>

static void* g_lib = nullptr;

#define DECL_SYM(name) static decltype(&::name) p_##name = nullptr;
#define BIND_SYM(name)                                                         \
  do {                                                                         \
    p_##name = reinterpret_cast<decltype(&::name)>(dlsym(g_lib, #name));       \
    if (!p_##name) {                                                           \
      std::cerr << "missing symbol: " #name "\n";                              \
      std::exit(6);                                                            \
    }                                                                          \
  } while (0)

DECL_SYM(litert_lm_stream_chunk_get_text)
DECL_SYM(litert_lm_stream_chunk_is_final)
DECL_SYM(litert_lm_stream_chunk_get_error)
DECL_SYM(litert_lm_session_get_benchmark_info)
DECL_SYM(litert_lm_benchmark_info_delete)
DECL_SYM(litert_lm_benchmark_info_get_num_decode_turns)
DECL_SYM(litert_lm_benchmark_info_get_num_prefill_turns)
DECL_SYM(litert_lm_benchmark_info_get_decode_token_count_at)
DECL_SYM(litert_lm_benchmark_info_get_prefill_token_count_at)
DECL_SYM(litert_lm_benchmark_info_get_decode_tokens_per_sec_at)
DECL_SYM(litert_lm_benchmark_info_get_prefill_tokens_per_sec_at)
DECL_SYM(litert_lm_session_config_create)
DECL_SYM(litert_lm_session_config_delete)
DECL_SYM(litert_lm_session_config_set_apply_prompt_template)
DECL_SYM(litert_lm_session_config_set_max_output_tokens)
DECL_SYM(litert_lm_session_config_set_sampler_params)
DECL_SYM(litert_lm_sampler_params_create)
DECL_SYM(litert_lm_sampler_params_delete)
DECL_SYM(litert_lm_sampler_params_set_top_k)
DECL_SYM(litert_lm_sampler_params_set_top_p)
DECL_SYM(litert_lm_sampler_params_set_temperature)
DECL_SYM(litert_lm_sampler_params_set_seed)
DECL_SYM(litert_lm_engine_settings_create)
DECL_SYM(litert_lm_engine_settings_delete)
DECL_SYM(litert_lm_engine_settings_set_max_num_tokens)
DECL_SYM(litert_lm_engine_settings_set_cache_dir)
DECL_SYM(litert_lm_engine_settings_set_enable_speculative_decoding)
DECL_SYM(litert_lm_engine_settings_enable_benchmark)
DECL_SYM(litert_lm_engine_settings_set_num_prefill_tokens)
DECL_SYM(litert_lm_engine_settings_set_num_decode_tokens)
DECL_SYM(litert_lm_engine_create)
DECL_SYM(litert_lm_engine_delete)
DECL_SYM(litert_lm_engine_create_session)
DECL_SYM(litert_lm_session_delete)
DECL_SYM(litert_lm_conversation_create)
DECL_SYM(litert_lm_conversation_render_message_to_string)
DECL_SYM(litert_lm_conversation_delete)
DECL_SYM(litert_lm_input_data_create)
DECL_SYM(litert_lm_input_data_delete)
DECL_SYM(litert_lm_session_run_prefill)
DECL_SYM(litert_lm_session_run_decode_async)
DECL_SYM(litert_lm_session_cancel_process)

static void InitSymbols() {
  g_lib = dlopen("liblitert-lm.so", RTLD_NOW);
  if (!g_lib) {
    std::cerr << "dlopen liblitert-lm.so failed: " << dlerror() << "\n";
    std::exit(2);
  }
  BIND_SYM(litert_lm_stream_chunk_get_text);
  BIND_SYM(litert_lm_stream_chunk_is_final);
  BIND_SYM(litert_lm_stream_chunk_get_error);
  BIND_SYM(litert_lm_session_get_benchmark_info);
  BIND_SYM(litert_lm_benchmark_info_delete);
  BIND_SYM(litert_lm_benchmark_info_get_num_decode_turns);
  BIND_SYM(litert_lm_benchmark_info_get_num_prefill_turns);
  BIND_SYM(litert_lm_benchmark_info_get_decode_token_count_at);
  BIND_SYM(litert_lm_benchmark_info_get_prefill_token_count_at);
  BIND_SYM(litert_lm_benchmark_info_get_decode_tokens_per_sec_at);
  BIND_SYM(litert_lm_benchmark_info_get_prefill_tokens_per_sec_at);
  BIND_SYM(litert_lm_session_config_create);
  BIND_SYM(litert_lm_session_config_delete);
  BIND_SYM(litert_lm_session_config_set_apply_prompt_template);
  BIND_SYM(litert_lm_session_config_set_max_output_tokens);
  BIND_SYM(litert_lm_session_config_set_sampler_params);
  BIND_SYM(litert_lm_sampler_params_create);
  BIND_SYM(litert_lm_sampler_params_delete);
  BIND_SYM(litert_lm_sampler_params_set_top_k);
  BIND_SYM(litert_lm_sampler_params_set_top_p);
  BIND_SYM(litert_lm_sampler_params_set_temperature);
  BIND_SYM(litert_lm_sampler_params_set_seed);
  BIND_SYM(litert_lm_engine_settings_create);
  BIND_SYM(litert_lm_engine_settings_delete);
  BIND_SYM(litert_lm_engine_settings_set_max_num_tokens);
  BIND_SYM(litert_lm_engine_settings_set_cache_dir);
  BIND_SYM(litert_lm_engine_settings_set_enable_speculative_decoding);
  BIND_SYM(litert_lm_engine_settings_enable_benchmark);
  BIND_SYM(litert_lm_engine_settings_set_num_prefill_tokens);
  BIND_SYM(litert_lm_engine_settings_set_num_decode_tokens);
  BIND_SYM(litert_lm_engine_create);
  BIND_SYM(litert_lm_engine_delete);
  BIND_SYM(litert_lm_engine_create_session);
  BIND_SYM(litert_lm_session_delete);
  BIND_SYM(litert_lm_conversation_create);
  BIND_SYM(litert_lm_conversation_render_message_to_string);
  BIND_SYM(litert_lm_conversation_delete);
  BIND_SYM(litert_lm_input_data_create);
  BIND_SYM(litert_lm_input_data_delete);
  BIND_SYM(litert_lm_session_run_prefill);
  BIND_SYM(litert_lm_session_run_decode_async);
  BIND_SYM(litert_lm_session_cancel_process);
}

static volatile std::sig_atomic_t interrupted = 0;
static void Interrupt(int) { interrupted = 1; }

static int64_t Now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return int64_t(t.tv_sec) * 1000000000LL + t.tv_nsec;
}

static std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else out += c;
  }
  return out + "\"";
}

static std::string Read(const std::string& path) {
  std::ifstream in(path);
  if (!in) return "";
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

class Log {
 public:
  explicit Log(const char* path) : out_(path) {
    if (!out_) { std::cerr << "Cannot open event log\n"; std::exit(2); }
  }
  void Write(const std::string& event, int request = -1,
             const std::string& fields = "", int64_t ns = 0) {
    if (!ns) ns = Now();
    std::lock_guard<std::mutex> guard(lock_);
    out_ << "{\"event\":" << Quote(event) << ",\"ns\":" << ns
         << ",\"request\":" << request << fields << "}\n";
  }
  void Flush() { std::lock_guard<std::mutex> guard(lock_); out_.flush(); }
 private:
  std::mutex lock_;
  std::ofstream out_;
};

struct CallbackState {
  Log* log;
  int request;
  std::mutex lock;
  std::condition_variable cv;
  bool done = false;
  bool had_text = false;
  std::string error;
};

static void Callback(void* opaque, const LiteRtLmStreamChunk* c) {
  const int64_t entered = Now();
  const char* chunk = nullptr;
  bool final = false;
  const char* error = nullptr;
  p_litert_lm_stream_chunk_get_text(c, &chunk);
  p_litert_lm_stream_chunk_is_final(c, &final);
  p_litert_lm_stream_chunk_get_error(c, &error);
  auto& s = *static_cast<CallbackState*>(opaque);
  std::lock_guard<std::mutex> guard(s.lock);
  const std::string text = chunk ? chunk : "";
  s.log->Write("callback", s.request,
               ",\"final\":" + std::string(final ? "true" : "false") +
               ",\"text\":" + Quote(text) +
               ",\"error\":" + (error ? Quote(error) : "null"), entered);
  if (!text.empty()) {
    if (!s.had_text) s.log->Write("first_text", s.request, "", entered);
    s.had_text = true;
  }
  if (final) {
    s.done = true;
    s.error = error ? error : "";
    s.cv.notify_one();
  }
}

static void LastTurns(Log& log, LiteRtLmSession* session, int request) {
  LiteRtLmBenchmarkInfo* info = nullptr;
  if (p_litert_lm_session_get_benchmark_info(session, &info) != kLiteRtLmStatusOk || !info) {
    log.Write("metrics_missing", request);
    return;
  }
  for (int decode = 0; decode <= 1; ++decode) {
    size_t turns = 0;
    if (decode) p_litert_lm_benchmark_info_get_num_decode_turns(info, &turns);
    else p_litert_lm_benchmark_info_get_num_prefill_turns(info, &turns);
    if (turns == 0) continue;
    const size_t i = turns - 1;
    size_t count = 0;
    double rate = 0.0;
    if (decode) {
      p_litert_lm_benchmark_info_get_decode_token_count_at(info, i, &count);
      p_litert_lm_benchmark_info_get_decode_tokens_per_sec_at(info, i, &rate);
    } else {
      p_litert_lm_benchmark_info_get_prefill_token_count_at(info, i, &count);
      p_litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(info, i, &rate);
    }
    std::ostringstream fields;
    fields.precision(17);
    fields << ",\"kind\":" << Quote(decode ? "decode" : "prefill") << ",\"turn\":" << i
           << ",\"tokens\":" << count << ",\"tokens_per_second\":" << rate;
    log.Write("benchmark_turn", request, fields.str());
  }
  p_litert_lm_benchmark_info_delete(info);
}

static void Memory(Log& log, int request, const std::string& at) {
  const int64_t started = Now();
  const std::string raw = Read("/proc/self/smaps_rollup");
  log.Write("smaps_rollup", request, ",\"at\":" + Quote(at) + ",\"raw\":" + Quote(raw) +
            ",\"read_end_ns\":" + std::to_string(Now()), started);
}

static LiteRtLmSession* NewSession(LiteRtLmEngine* engine, int max_output_tokens) {
  LiteRtLmSessionConfig* config = nullptr;
  if (p_litert_lm_session_config_create(&config) != kLiteRtLmStatusOk || !config) return nullptr;
  p_litert_lm_session_config_set_apply_prompt_template(config, false);
  p_litert_lm_session_config_set_max_output_tokens(config, max_output_tokens);
  LiteRtLmSamplerParams* sampler = nullptr;
  if (p_litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, &sampler) != kLiteRtLmStatusOk || !sampler) {
    p_litert_lm_session_config_delete(config);
    return nullptr;
  }
  p_litert_lm_sampler_params_set_top_k(sampler, 1);
  p_litert_lm_sampler_params_set_top_p(sampler, 1.0f);
  p_litert_lm_sampler_params_set_temperature(sampler, 1.0f);
  p_litert_lm_sampler_params_set_seed(sampler, 42);
  p_litert_lm_session_config_set_sampler_params(config, sampler);
  p_litert_lm_sampler_params_delete(sampler);
  LiteRtLmSession* session = nullptr;
  p_litert_lm_engine_create_session(engine, config, &session);
  p_litert_lm_session_config_delete(config);
  return session;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--clock") {
    std::cout << Now() << "\n"; return 0;
  }
  InitSymbols();
  std::signal(SIGTERM, Interrupt);
  std::signal(SIGINT, Interrupt);
  if (argc != 10 && argc != 11) {
    std::cerr << "Usage: ch3_probe MODEL BACKEND CACHE_DIR PROMPT_FILE EVENTS_FILE REQUESTS "
                 "SESSION_MODE(new|same) PAUSE_AFTER_LOAD_MS PAUSE_BETWEEN_MS [MAX_OUTPUT_TOKENS]\n";
    return 2;
  }
  const std::string cache_dir = argv[3];
  const int requests = std::stoi(argv[6]);
  const std::string mode = argv[7];
  const int pause_after_load_ms = std::stoi(argv[8]);
  const int pause_between_ms = std::stoi(argv[9]);
  const int max_output_tokens = argc == 11 ? std::stoi(argv[10]) : 512;
  if (requests < 1 || max_output_tokens < 1 || (mode != "new" && mode != "same")) return 2;
  Log log(argv[5]);
  log.Write("process_start", -1, ",\"pid\":" + std::to_string(getpid()) +
            ",\"backend\":" + Quote(argv[2]) + ",\"cache_dir\":" + Quote(cache_dir) +
            ",\"mode\":" + Quote(mode) + ",\"max_output_tokens\":" + std::to_string(max_output_tokens));
  log.Flush();
  auto finish = [&](int code) {
    log.Write("process_end", -1, ",\"exit_code\":" + std::to_string(code));
    log.Flush();
    return code;
  };
  log.Write("load_start");
  LiteRtLmEngineSettings* settings = nullptr;
  if (p_litert_lm_engine_settings_create(argv[1], argv[2], nullptr, nullptr, &settings) != kLiteRtLmStatusOk || !settings) {
    return finish(3);
  }
  p_litert_lm_engine_settings_set_max_num_tokens(settings, 4096);
  p_litert_lm_engine_settings_set_cache_dir(settings, cache_dir.c_str());
  p_litert_lm_engine_settings_set_enable_speculative_decoding(settings, false);
  p_litert_lm_engine_settings_enable_benchmark(settings);
  p_litert_lm_engine_settings_set_num_prefill_tokens(settings, 0);
  p_litert_lm_engine_settings_set_num_decode_tokens(settings, 0);
  LiteRtLmEngine* engine = nullptr;
  auto st = p_litert_lm_engine_create(settings, &engine);
  p_litert_lm_engine_settings_delete(settings);
  if (st != kLiteRtLmStatusOk || !engine) return finish(3);
  log.Write("load_end");
  Memory(log, -1, "load_end");
  log.Flush();
  if (pause_after_load_ms > 0) {
    log.Write("pause_start", -1, ",\"ms\":" + std::to_string(pause_after_load_ms));
    std::this_thread::sleep_for(std::chrono::milliseconds(pause_after_load_ms));
    log.Write("pause_end");
  }
  const std::string prompt = Read(argv[4]);
  if (prompt.empty()) return finish(3);
  const std::string message = "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":" + Quote(prompt) + "}]}";
  LiteRtLmSession* shared = nullptr;
  int result = 0;
  for (int i = 0; i < requests && !interrupted; ++i) {
    if (i > 0 && pause_between_ms > 0) {
      log.Write("pause_start", i, ",\"ms\":" + std::to_string(pause_between_ms));
      std::this_thread::sleep_for(std::chrono::milliseconds(pause_between_ms));
      log.Write("pause_end", i);
    }
    log.Write("request_start", i);
    LiteRtLmConversation* conversation = nullptr;
    if (p_litert_lm_conversation_create(engine, nullptr, &conversation) != kLiteRtLmStatusOk || !conversation) {
      result = 3;
      break;
    }
    const char* rendered_ptr = nullptr;
    p_litert_lm_conversation_render_message_to_string(conversation, message.c_str(), &rendered_ptr);
    const std::string rendered = rendered_ptr ? rendered_ptr : "";
    p_litert_lm_conversation_delete(conversation);
    if (rendered.empty()) { result = 3; break; }
    log.Write("input_prepared", i);
    LiteRtLmSession* session = shared;
    if (!session) {
      session = NewSession(engine, max_output_tokens);
      if (!session) { result = 3; break; }
      if (mode == "same") shared = session;
    }
    log.Write("session_ready", i);
    LiteRtLmInputData* input = nullptr;
    if (p_litert_lm_input_data_create(kLiteRtLmInputDataTypeText, rendered.data(), rendered.size(), &input) != kLiteRtLmStatusOk || !input) {
      result = 3;
      break;
    }
    const LiteRtLmInputData* inputs[] = {input};
    log.Write("prefill_api_start", i);
    int status = p_litert_lm_session_run_prefill(session, inputs, 1);
    log.Write("prefill_api_end", i);
    p_litert_lm_input_data_delete(input);
    if (status != kLiteRtLmStatusOk) { result = 3; break; }
    CallbackState state{&log, i};
    log.Write("decode_api_start", i);
    status = p_litert_lm_session_run_decode_async(session, Callback, &state);
    if (status != kLiteRtLmStatusOk) { result = 3; break; }
    {
      std::unique_lock<std::mutex> lock(state.lock);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(180);
      while (!state.done && !interrupted && std::chrono::steady_clock::now() < deadline)
        state.cv.wait_for(lock, std::chrono::milliseconds(200));
      if (!state.done) {
        log.Write(interrupted ? "interrupted" : "timeout", i);
        lock.unlock();
        p_litert_lm_session_cancel_process(session);
        lock.lock();
        if (!state.cv.wait_for(lock, std::chrono::seconds(60), [&] { return state.done; })) {
          log.Write("cancel_timeout", i);
          log.Flush();
          std::_Exit(4);
        }
        result = 3;
      }
    }
    log.Write("decode_api_end", i);
    log.Write("request_end", i, ",\"had_text\":" + std::string(state.had_text ? "true" : "false") +
              ",\"error\":" + Quote(state.error));
    LastTurns(log, session, i);
    Memory(log, i, "request_end");
    if (mode == "new") p_litert_lm_session_delete(session);
    log.Flush();
    if (result || !state.had_text || !state.error.empty()) { result = result ? result : 3; break; }
  }
  if (shared) p_litert_lm_session_delete(shared);
  if (interrupted) result = 5;
  p_litert_lm_engine_delete(engine);
  log.Write("engine_released");
  return finish(result);
}
