// Decision/NPU-check client ported to LiteRT-LM v0.20.0 (C API 1.0/1.1 via dlopen).
#include "c/conversation.h"
#include "c/error_reporter.h"

#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <time.h>

#define LOAD_SYM(name)                                                         \
  static decltype(&::name) p_##name = nullptr;                                 \
  if (!p_##name) {                                                             \
    p_##name = reinterpret_cast<decltype(&::name)>(dlsym(g_lib, #name));       \
    if (!p_##name) {                                                           \
      std::cerr << "missing symbol: " #name "\n";                              \
      std::exit(6);                                                            \
    }                                                                          \
  }

static void* g_lib = nullptr;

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

static std::string Unescape(const std::string& s) {
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { out += '\n'; ++i; }
    else out += s[i];
  }
  return out;
}

static std::vector<std::string> Split(const std::string& line) {
  std::vector<std::string> fields;
  std::string cur;
  for (char c : line) {
    if (c == '\t') { fields.push_back(cur); cur.clear(); } else cur += c;
  }
  fields.push_back(cur);
  return fields;
}

static std::string ResponseText(const std::string& json) {
  const std::string key = "\"text\":";
  size_t p = json.find(key);
  if (p == std::string::npos) return "";
  p = json.find('"', p + key.size());
  if (p == std::string::npos) return "";
  std::string out;
  for (size_t i = p + 1; i < json.size(); ++i) {
    char c = json[i];
    if (c == '"') break;
    if (c == '\\' && i + 1 < json.size()) {
      char n = json[++i];
      if (n == 'n') out += '\n';
      else if (n == 't') out += '\t';
      else if (n == 'u' && i + 4 < json.size()) {
        unsigned code = std::strtoul(json.substr(i + 1, 4).c_str(), nullptr, 16);
        i += 4;
        if (code < 0x80) out += char(code);
        else if (code < 0x800) { out += char(0xC0 | (code >> 6)); out += char(0x80 | (code & 0x3F)); }
        else { out += char(0xE0 | (code >> 12)); out += char(0x80 | ((code >> 6) & 0x3F)); out += char(0x80 | (code & 0x3F)); }
      } else out += n;
    } else out += c;
  }
  return out;
}

static std::string Message(const std::string& text) {
  return "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":" + Quote(text) + "}]}";
}

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "usage: decide_probe <model> <cpu|gpu|npu> <cache_dir> <plan> <event_log> [npu_dispatch_dir]\n";
    return 2;
  }
  g_lib = dlopen("liblitert-lm.so", RTLD_NOW);
  if (!g_lib) {
    std::cerr << "dlopen liblitert-lm.so failed: " << dlerror() << "\n";
    return 2;
  }
  LOAD_SYM(litert_lm_get_last_error_message);
  LOAD_SYM(litert_lm_engine_settings_create);
  LOAD_SYM(litert_lm_engine_settings_delete);
  LOAD_SYM(litert_lm_engine_settings_set_max_num_tokens);
  LOAD_SYM(litert_lm_engine_settings_set_cache_dir);
  LOAD_SYM(litert_lm_engine_settings_set_enable_speculative_decoding);
  LOAD_SYM(litert_lm_engine_settings_set_litert_dispatch_lib_dir);
  LOAD_SYM(litert_lm_engine_create);
  LOAD_SYM(litert_lm_engine_delete);
  LOAD_SYM(litert_lm_engine_create_session);
  LOAD_SYM(litert_lm_session_delete);
  LOAD_SYM(litert_lm_session_config_create);
  LOAD_SYM(litert_lm_session_config_delete);
  LOAD_SYM(litert_lm_session_config_set_apply_prompt_template);
  LOAD_SYM(litert_lm_session_config_set_max_output_tokens);
  LOAD_SYM(litert_lm_session_config_set_sampler_params);
  LOAD_SYM(litert_lm_sampler_params_create);
  LOAD_SYM(litert_lm_sampler_params_delete);
  LOAD_SYM(litert_lm_sampler_params_set_top_k);
  LOAD_SYM(litert_lm_sampler_params_set_top_p);
  LOAD_SYM(litert_lm_sampler_params_set_temperature);
  LOAD_SYM(litert_lm_sampler_params_set_seed);
  LOAD_SYM(litert_lm_input_data_create);
  LOAD_SYM(litert_lm_input_data_delete);
  LOAD_SYM(litert_lm_session_run_prefill);
  LOAD_SYM(litert_lm_session_run_decode);
  LOAD_SYM(litert_lm_responses_get_response_text_at);
  LOAD_SYM(litert_lm_responses_delete);
  LOAD_SYM(litert_lm_conversation_config_create);
  LOAD_SYM(litert_lm_conversation_config_delete);
  LOAD_SYM(litert_lm_conversation_config_set_enable_constrained_decoding);
  LOAD_SYM(litert_lm_conversation_config_set_constraint_provider);
  LOAD_SYM(litert_lm_conversation_create);
  LOAD_SYM(litert_lm_conversation_delete);
  LOAD_SYM(litert_lm_conversation_clone);
  LOAD_SYM(litert_lm_conversation_optional_args_create);
  LOAD_SYM(litert_lm_conversation_optional_args_delete);
  LOAD_SYM(litert_lm_conversation_optional_args_set_max_output_tokens);
  LOAD_SYM(litert_lm_conversation_optional_args_set_constraint);
  LOAD_SYM(litert_lm_conversation_send_message);
  LOAD_SYM(litert_lm_json_response_get_string);
  LOAD_SYM(litert_lm_json_response_delete);
  LOAD_SYM(litert_lm_conversation_get_token_count);
  LOAD_SYM(litert_lm_conversation_render_message_to_string);

  std::ofstream log(argv[5]);
  if (!log) { std::cerr << "cannot open event log\n"; return 2; }
  const std::string backend = argv[2];
  const int64_t t_load0 = Now();
  LiteRtLmEngineSettings* settings = nullptr;
  if (p_litert_lm_engine_settings_create(argv[1], backend.c_str(), nullptr, nullptr, &settings) != kLiteRtLmStatusOk || !settings) {
    std::cerr << "engine settings failed: " << (p_litert_lm_get_last_error_message() ? p_litert_lm_get_last_error_message() : "") << "\n";
    return 3;
  }
  p_litert_lm_engine_settings_set_max_num_tokens(settings, 4096);
  p_litert_lm_engine_settings_set_cache_dir(settings, argv[3]);
  p_litert_lm_engine_settings_set_enable_speculative_decoding(settings, false);
  if (argc > 6) p_litert_lm_engine_settings_set_litert_dispatch_lib_dir(settings, argv[6]);
  LiteRtLmEngine* engine = nullptr;
  auto st = p_litert_lm_engine_create(settings, &engine);
  p_litert_lm_engine_settings_delete(settings);
  const int64_t t_load1 = Now();
  if (st != kLiteRtLmStatusOk || !engine) {
    std::cerr << "engine creation failed: " << (p_litert_lm_get_last_error_message() ? p_litert_lm_get_last_error_message() : "") << "\n";
    return 3;
  }
  log << "{\"op\":\"load\",\"t0\":" << t_load0 << ",\"t1\":" << t_load1 << ",\"backend\":" << Quote(backend) << "}\n";

  std::ifstream plan(argv[4]);
  if (!plan) { std::cerr << "cannot open plan\n"; return 2; }
  std::map<std::string, LiteRtLmConversation*> convs;
  std::string answer, section;
  int result = 0;
  std::string line;
  int line_no = 0;
  while (std::getline(plan, line)) {
    ++line_no;
    if (line.empty()) continue;
    const auto f = Split(line);
    const std::string& op = f[0];
    const int64_t t0 = Now();
    std::string extra;
    bool ok = true;
    if (op == "new" && f.size() == 3) {
      LiteRtLmConversationConfig* config = nullptr;
      if (f[2] == "1") {
        p_litert_lm_conversation_config_create(&config);
        p_litert_lm_conversation_config_set_enable_constrained_decoding(config, true);
        p_litert_lm_conversation_config_set_constraint_provider(config, kLiteRtLmConstraintProviderTypeLlGuidance);
      }
      LiteRtLmConversation* conv = nullptr;
      ok = (p_litert_lm_conversation_create(engine, config, &conv) == kLiteRtLmStatusOk && conv != nullptr);
      if (config) p_litert_lm_conversation_config_delete(config);
      convs[f[1]] = conv;
    } else if (op == "send" && f.size() == 6) {
      LiteRtLmConversationOptionalArgs* args = nullptr;
      p_litert_lm_conversation_optional_args_create(&args);
      p_litert_lm_conversation_optional_args_set_max_output_tokens(args, std::stoi(f[2]));
      if (f[3] != "-") p_litert_lm_conversation_optional_args_set_constraint(args, kLiteRtLmConstraintTypeRegex, f[3].c_str());
      if (f[4] != "-") p_litert_lm_conversation_optional_args_set_constraint(args, kLiteRtLmConstraintTypeJsonSchema, f[4].c_str());
      const std::string message = Message(Unescape(f[5]));
      LiteRtLmJsonResponse* response = nullptr;
      ok = (p_litert_lm_conversation_send_message(convs[f[1]], message.c_str(), nullptr, args, &response) == kLiteRtLmStatusOk && response != nullptr);
      p_litert_lm_conversation_optional_args_delete(args);
      const char* resp_str = nullptr;
      if (ok && p_litert_lm_json_response_get_string(response, &resp_str) == kLiteRtLmStatusOk && resp_str) {
        answer = ResponseText(resp_str);
      } else {
        answer = "";
      }
      if (response) p_litert_lm_json_response_delete(response);
      size_t tok_cnt = 0;
      p_litert_lm_conversation_get_token_count(convs[f[1]], &tok_cnt);
      extra = ",\"conv\":" + Quote(f[1]) + ",\"answer\":" + Quote(answer) + ",\"tokens\":" + std::to_string(tok_cnt);
    } else if (op == "clone" && f.size() == 3) {
      LiteRtLmConversation* conv = nullptr;
      ok = (p_litert_lm_conversation_clone(convs[f[1]], &conv) == kLiteRtLmStatusOk && conv != nullptr);
      convs[f[2]] = conv;
    } else if (op == "close" && f.size() == 2) {
      p_litert_lm_conversation_delete(convs[f[1]]);
      convs.erase(f[1]);
    } else if (op == "mark" && f.size() == 2) {
      section = f[1];
      extra = ",\"label\":" + Quote(section);
    } else if (op == "draw" && f.size() == 4) {
      const int n = std::stoi(f[1]);
      const int seed0 = std::stoi(f[2]);
      LiteRtLmConversation* renderer = nullptr;
      p_litert_lm_conversation_create(engine, nullptr, &renderer);
      const char* rendered_ptr = nullptr;
      if (renderer) p_litert_lm_conversation_render_message_to_string(renderer, Message(Unescape(f[3])).c_str(), &rendered_ptr);
      const std::string rendered = rendered_ptr ? rendered_ptr : "";
      if (renderer) p_litert_lm_conversation_delete(renderer);
      std::map<std::string, int> counts;
      ok = !rendered.empty();
      for (int i = 0; ok && i < n; ++i) {
        LiteRtLmSessionConfig* config = nullptr;
        p_litert_lm_session_config_create(&config);
        p_litert_lm_session_config_set_apply_prompt_template(config, false);
        p_litert_lm_session_config_set_max_output_tokens(config, 1);
        LiteRtLmSamplerParams* sampler = nullptr;
        p_litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, &sampler);
        p_litert_lm_sampler_params_set_top_k(sampler, 1000);
        p_litert_lm_sampler_params_set_top_p(sampler, 1.0f);
        p_litert_lm_sampler_params_set_temperature(sampler, 1.0f);
        p_litert_lm_sampler_params_set_seed(sampler, seed0 + i);
        p_litert_lm_session_config_set_sampler_params(config, sampler);
        p_litert_lm_sampler_params_delete(sampler);
        LiteRtLmSession* session = nullptr;
        ok = (p_litert_lm_engine_create_session(engine, config, &session) == kLiteRtLmStatusOk && session != nullptr);
        p_litert_lm_session_config_delete(config);
        if (ok) {
          LiteRtLmInputData* input = nullptr;
          p_litert_lm_input_data_create(kLiteRtLmInputDataTypeText, rendered.data(), rendered.size(), &input);
          const LiteRtLmInputData* inputs[] = {input};
          ok = (p_litert_lm_session_run_prefill(session, inputs, 1) == kLiteRtLmStatusOk);
          p_litert_lm_input_data_delete(input);
          LiteRtLmResponses* responses = nullptr;
          if (ok) ok = (p_litert_lm_session_run_decode(session, &responses) == kLiteRtLmStatusOk && responses != nullptr);
          if (ok) {
            const char* text = nullptr;
            p_litert_lm_responses_get_response_text_at(responses, 0, &text);
            counts[text ? text : ""] += 1;
            p_litert_lm_responses_delete(responses);
          }
        }
        if (session) p_litert_lm_session_delete(session);
      }
      std::ostringstream json;
      json << "{";
      bool first = true;
      for (const auto& [token, count] : counts) {
        json << (first ? "" : ",") << Quote(token) << ":" << count;
        first = false;
      }
      json << "}";
      extra = ",\"n\":" + std::to_string(n) + ",\"seed0\":" + std::to_string(seed0) + ",\"counts\":" + json.str();
    } else {
      std::cerr << "bad plan line " << line_no << ": " << line << "\n";
      result = 4;
      break;
    }
    const int64_t t1 = Now();
    log << "{\"op\":" << Quote(op) << ",\"line\":" << line_no << ",\"t0\":" << t0 << ",\"t1\":" << t1
        << ",\"section\":" << Quote(section) << ",\"ok\":" << (ok ? "true" : "false") << extra << "}\n";
    if (!ok) {
      std::cerr << "operation failed at line " << line_no << ": "
                << (p_litert_lm_get_last_error_message() ? p_litert_lm_get_last_error_message() : "") << "\n";
      result = 5;
      break;
    }
  }
  for (auto& [name, conv] : convs) if (conv) p_litert_lm_conversation_delete(conv);
  p_litert_lm_engine_delete(engine);
  log.flush();
  return result;
}
