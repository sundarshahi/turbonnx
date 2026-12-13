#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    turbonnx_llm::fuzz::kv_cache_load(data);
});
