use super::*;

#[test]
fn linked_create_checks_both_ivc_and_memory_step_counts() {
    let wasm = MemoryGeometry { r: 13, mu: 11, w_ts: 17, b_ops: 5312, b_scan: 5120, n: 2, s_max: 12 };
    let interleaving = MemoryGeometry { r: 8, mu: 12, w_ts: 15, b_ops: 496, b_scan: 544, n: 8, s_max: 8 };
    assert!(check_shape(1, &wasm, 1, 2).is_ok());
    assert!(check_shape(1, &interleaving, 8, 1).is_ok());
    assert!(check_shape(2, &wasm, 1, 2).is_err());
    assert!(check_shape(1, &wasm, 2, 2).is_err());
    assert!(check_shape(1, &interleaving, 1, 1).is_err());
}
