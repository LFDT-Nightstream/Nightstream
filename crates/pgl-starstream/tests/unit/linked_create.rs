use super::*;

#[test]
fn linked_create_roles_follow_the_ledger_order() {
    let coordinator = (Coroutine::Coord(5), ());
    let utxo = (Coroutine::Utxo(3), ());
    assert!(check_roles(&[coordinator, utxo]).is_ok());
    for roles in [&[coordinator][..], &[utxo, coordinator], &[coordinator, coordinator], &[coordinator, utxo, utxo]] {
        assert!(check_roles(roles).is_err());
    }
    assert!(check_roles(&[(Coroutine::Coord(u32::MAX), ()), utxo]).is_err());
}

#[test]
fn linked_create_takes_two_wasm_steps_and_one_interleaving_step() {
    assert!(check_steps([2, 2, 1].into_iter()).is_ok());
    for steps in [[1, 2, 1], [2, 2, 2], [2, 1, 1], [3, 2, 1]] {
        assert!(check_steps(steps.into_iter()).is_err(), "{steps:?}");
    }
    assert!(check_steps([2, 2].into_iter()).is_err());
}
