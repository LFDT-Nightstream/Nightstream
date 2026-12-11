//! Ported from SuperNeo-deprecated at commit `730c07e9`, `crates/neo-wasm/tests/common/shared_host.rs`
//! (Apache-2.0; see `NOTICE`).

use std::num::NonZeroUsize;

use pgl_wasm::nebula::{plan_ordered_slots, step_inputs, WasmApplication};
use pgl_wasm::WasmVmStep;

pub(crate) fn check(trace: &[WasmVmStep]) {
    for rows in [7, 8, 9] {
        let rows = NonZeroUsize::new(rows).unwrap();
        let mut geometry = pgl_wasm::nebula::WasmSize::Small.geometry();
        geometry.b_ops = plan_ordered_slots(rows).unwrap().len();
        let app = WasmApplication::new(
            &geometry,
            pgl_wasm::nebula::WasmSize::Small
                .limits()
                .regions()
                .unwrap()
                .0,
            rows,
        )
        .unwrap();
        for step in step_inputs(trace, trace.len().div_ceil(rows.get()) + 1, rows).unwrap() {
            app.check(&step.z).unwrap();
        }
    }
}
