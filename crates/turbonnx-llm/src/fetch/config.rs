//! Rewrites a model config for a layer slice.

use std::ops::Range;

use serde_json::{Value, json};
use turbonnx_core::{Result, TurbonnxError};

pub(super) fn check_layer_range(range: &Range<usize>) -> Result<usize> {
    if range.start != 0 || range.end == 0 {
        return Err(TurbonnxError::Model(format!(
            "layer slice {}..{} must be 0..N with N >= 1",
            range.start, range.end
        )));
    }
    Ok(range.end)
}

/// Layer counts seen while slicing a config.
#[derive(Default)]
struct Counts {
    /// The largest `num_hidden_layers` anywhere in the config.
    most: Option<usize>,
    /// Whether some object's `num_hidden_layers` went down to `n`.
    reduced: bool,
}

/// Config keys holding one entry per layer.
const PER_LAYER_KEYS: [&str; 2] = ["layer_types", "no_rope_layers"];

/// Sets `num_hidden_layers = n` in the config and in every nested object
/// that has it, truncating that object's per-layer lists ([`PER_LAYER_KEYS`]
/// as long as its original layer count) to `n`. `mlp_only_layers` holds layer
/// indices, so it keeps the ones below `n` instead. Returns whether any
/// layer count went down, i.e. whether the weights must lose layers.
pub(super) fn slice_config(config: &mut Value, n: usize) -> Result<bool> {
    let mut counts = Counts::default();
    slice_object(config, n, &mut counts)?;
    match counts.most {
        None => Err(TurbonnxError::Model(
            "config.json has no num_hidden_layers".to_string(),
        )),
        Some(most) if n > most => Err(TurbonnxError::Model(format!(
            "cannot slice {n} layers from a model with {most}"
        ))),
        Some(_) => Ok(counts.reduced),
    }
}

fn slice_object(value: &mut Value, n: usize, counts: &mut Counts) -> Result<()> {
    match value {
        Value::Object(map) => {
            if let Some(layers) = map.get("num_hidden_layers") {
                let layers = layers
                    .as_u64()
                    .and_then(|l| usize::try_from(l).ok())
                    .ok_or_else(|| {
                        TurbonnxError::Model("num_hidden_layers is not an integer".to_string())
                    })?;
                counts.most = counts.most.max(Some(layers));
                // A sub-model with no more than `n` layers (often the vision tower) stays whole.
                if n < layers {
                    for (key, item) in map.iter_mut() {
                        let Value::Array(list) = item else { continue };
                        if key == "mlp_only_layers" {
                            list.retain(|i| i.as_u64().is_some_and(|i| i < n as u64));
                        } else if PER_LAYER_KEYS.contains(&key.as_str()) && list.len() == layers {
                            list.truncate(n);
                        }
                    }
                    map.insert("num_hidden_layers".to_string(), json!(n));
                    counts.reduced = true;
                }
            }
            for item in map.values_mut() {
                slice_object(item, n, counts)?;
            }
        }
        Value::Array(list) => {
            for item in list {
                slice_object(item, n, counts)?;
            }
        }
        _ => {}
    }
    Ok(())
}
