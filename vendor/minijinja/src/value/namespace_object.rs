use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::value::{Enumerator, Object, Value};

/// This object exists for the `namespace` function.
///
/// It's special in that it behaves like a dictionary in many ways but it's the only
/// object that can be used with `{% set %}` assignments.  This is used internally
/// in the vm via downcasting.
#[derive(Debug, Default)]
pub(crate) struct Namespace {
    data: Mutex<BTreeMap<Arc<str>, Value>>,
}

impl Object for Namespace {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.data.lock().unwrap().get(some!(key.as_str())).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let data = self.data.lock().unwrap();
        let keys = data.keys().cloned().map(Value::from);
        Enumerator::Values(keys.collect())
    }

    // turbonnx patch: a Python namespace is true even when empty.
    fn is_true(self: &Arc<Self>) -> bool {
        true
    }
}

impl Namespace {
    pub(crate) fn set_value(&self, key: &str, value: Value) {
        // turbonnx patch: a new attribute counts toward `patch::MAX_ALLOC`;
        // `namespace(**d)` makes one for every key of `d`.
        if self
            .data
            .lock()
            .unwrap()
            .insert(key.into(), value)
            .is_none()
        {
            crate::patch::count_alloc(attribute_bytes(key));
        }
    }
}

impl Namespace {
    /// turbonnx patch: drops every attribute, giving back what each counted, so a namespace
    /// that holds itself through a loop or cycler is no longer kept alive by that cycle.
    pub(crate) fn clear(&self) {
        let data = std::mem::take(&mut *self.data.lock().unwrap_or_else(|e| e.into_inner()));
        data.keys()
            .for_each(|key| crate::patch::uncount_alloc(attribute_bytes(key)));
        drop(data);
    }
}

fn attribute_bytes(key: &str) -> u64 {
    crate::patch::ALLOC_BASE + (key.len() + std::mem::size_of::<Value>()) as u64
}

// turbonnx patch: a namespace that goes away gives back what its attributes counted.
impl Drop for Namespace {
    fn drop(&mut self) {
        let data = self.data.get_mut().unwrap_or_else(|e| e.into_inner());
        data.keys()
            .for_each(|key| crate::patch::uncount_alloc(attribute_bytes(key)));
    }
}
