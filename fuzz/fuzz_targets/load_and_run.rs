#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    turbonnx_onnx::fuzz::load_and_run(data);
});
