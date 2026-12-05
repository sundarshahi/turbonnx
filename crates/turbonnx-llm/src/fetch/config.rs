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

/// Sets `num_hidden_layers = n` in the config and in every nested object
/// that has it, truncating that object's per-layer lists (any array as long
/// as its original layer count) to `n`. `mlp_only_layers` holds layer
/// indices, so it keeps the ones below `n` instead.
pub(super) fn slice_config(config: &mut Value, n: usize) -> Result<()> {
    let mut sliced = 0;
    slice_object(config, n, &mut sliced)?;
    if sliced == 0 {
        return Err(TurbonnxError::Model(
            "config.json has no num_hidden_layers".to_string(),
        ));
    }
    Ok(())
}

fn slice_object(value: &mut Value, n: usize, sliced: &mut usize) -> Result<()> {
    match value {
        Value::Object(map) => {
            if let Some(layers) = map.get("num_hidden_layers") {
                let layers = layers
                    .as_u64()
                    .and_then(|l| usize::try_from(l).ok())
                    .ok_or_else(|| {
                        TurbonnxError::Model("num_hidden_layers is not an integer".to_string())
                    })?;
                if n > layers {
                    return Err(TurbonnxError::Model(format!(
                        "cannot slice {n} layers from a model with {layers}"
                    )));
                }
                for (key, item) in map.iter_mut() {
                    let Value::Array(list) = item else { continue };
                    if key == "mlp_only_layers" {
                        list.retain(|i| i.as_u64().is_some_and(|i| i < n as u64));
                    } else if list.len() == layers {
                        list.truncate(n);
                    }
                }
                map.insert("num_hidden_layers".to_string(), json!(n));
                *sliced += 1;
            }
            for item in map.values_mut() {
                slice_object(item, n, sliced)?;
            }
        }
        Value::Array(list) => {
            for item in list {
                slice_object(item, n, sliced)?;
            }
        }
        _ => {}
    }
    Ok(())
}
