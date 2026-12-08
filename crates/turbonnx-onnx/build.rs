fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file_descriptors = protox::compile(["proto/onnx.proto3"], ["proto"])?;
    // Tensor bytes borrow from the loaded file instead of being copied out.
    prost_build::Config::new()
        .bytes([".onnx.TensorProto.raw_data"])
        .compile_fds(file_descriptors)?;
    println!("cargo:rerun-if-changed=proto/onnx.proto3");
    Ok(())
}
