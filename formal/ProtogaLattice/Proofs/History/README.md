# History extraction proofs

For the frozen `HistoryRecovery` statement, start with the
[comparator hypotheses](../../../comparator/Trusted/V1.lean).
The [solution](../../../comparator/Solution/V1.lean) applies
[PrimitiveSecurity.compact_split_keyed_history](../../Claims/Security/Primitives.lean).
Its [proof](../Security/StateHash/SplitStateHash.lean) uses the
[terminal report definitions](Recovery/Keyed.lean).

For submitted proof bytes, start with the [kind-14 claims](../../Claims/README.md#kind-14-history-extraction).
Keep proofs used only by extraction and replay out of the core verifier imports.

To see which history modules each root imports, run this command from `formal/` in Bash.
The last line counts the modules that none of the listed roots import.

```bash
python3 scripts/import_closure.py ProtogaLattice.Proofs.History Trusted.V1 \
  ProtogaLattice.Claims.{Fold,FPrime,IVC,Compression,Nebula}
```
