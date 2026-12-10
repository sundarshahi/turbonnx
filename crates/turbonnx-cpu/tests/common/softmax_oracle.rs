//! ORT 1.32's Softmax and LogSoftmax on seeded rows (`tests/data/softmax_ort132_aarch64.bin`,
//! written by `tools/softmax_oracle.py` on macOS arm64), read by turbonnx-cpu's `kernels` and
//! turbonnx-onnx's `kernels_fast` tests.

/// One case: `rows` rows of `row_len`, the input, ORT's Softmax and LogSoftmax.
pub struct SoftmaxCase {
    pub row_len: usize,
    pub rows: usize,
    pub x: Vec<f32>,
    pub softmax: Vec<f32>,
    pub log_softmax: Vec<f32>,
}

/// Every case of the oracle file, in its order.
pub fn softmax_cases() -> Vec<SoftmaxCase> {
    let data: &[u8] = include_bytes!("../data/softmax_ort132_aarch64.bin");
    assert_eq!(&data[..8], b"TNXSMX01");
    let word = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let mut at = 12;
    let mut out = Vec::new();
    for _ in 0..word(8) {
        let (row_len, rows) = (word(at), word(at + 4));
        at += 8;
        let n = rows * row_len;
        let f32s = |from: usize| -> Vec<f32> {
            data[from..from + 4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        out.push(SoftmaxCase {
            row_len,
            rows,
            x: f32s(at),
            softmax: f32s(at + 4 * n),
            log_softmax: f32s(at + 8 * n),
        });
        at += 12 * n;
    }
    assert_eq!(at, data.len(), "trailing bytes");
    out
}
