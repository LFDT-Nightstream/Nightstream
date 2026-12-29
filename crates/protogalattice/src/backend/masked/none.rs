use alloc::{string::String, sync::Arc, vec::Vec};

pub(crate) enum Device {}

impl Device {
    pub(super) fn open() -> Result<Self, String> {
        Err("this build has no GPU kernels for its target".into())
    }

    pub(super) fn is_default() -> bool {
        false
    }

    pub(super) fn products(&self, _: &Arc<Vec<u64>>, _: usize, _: &[usize], _: &mut [u64], _: impl FnMut(usize, &mut [u64]) + Send, _: &mut [u64]) -> Result<(), String> {
        match *self {}
    }
}
