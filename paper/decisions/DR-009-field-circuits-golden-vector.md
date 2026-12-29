# DR-009: F_q circuits in v1, and a Poseidon2 golden vector from Lean

Status: **Proposed** 2026-10-21. DR-010 **supersedes items 1 to 3**
as the encoding. Lean **implemented items 4 to 6** on 2026-10-22.
DR-012, DR-014, DR-015, DR-022, DR-025 and DR-026 amend the example.

## Decision

1. Represent each field value by 41 balanced-ternary ring entries.
2. Read the constant column through the fold's homogenizing value `u`.
3. Encode DR-008's Poseidon2 permutation with one row per S-box and the linear layers in the input forms.
4. Generate a golden example from Lean. Include the circuit, DR-011's seed and digest, each step's inputs, outputs, challenges and proof, and the final check with rejection cases. DR-014 links three permutations. DR-018 removed the standalone run package.
5. Check the permutation equations and the executable reference separately. For positive exponent and width divisible by four, `Poseidon2CCS` relates satisfying assignments to the permutation. `Poseidon2CircuitV1` specializes it to 16 inputs, 166 live rows and 183 live columns (DR-026).
6. Preserve agreement with the reference when speeding up generation. Repeated evaluation of closures and quadratic range rows made even small examples slow. Tabulating values, equality weights and sum-checks avoids the repeated work.

## Why the encoding changed

An extension can satisfy equations with no base-field solution
([ERR-PGL-018](../errata.md)). On the historical Goldilocks profile,
`2^32 − 1` had a cube root in the degree-42 extension but none in the
base field. Ternary digits alone did not rule it out. DR-010 keeps
the application over the field. The example depended on DR-012's field
and does not transfer to DR-022.

See [the Lean targets](../../formal/tests/Exec/ExecGolden.lean) and
[the vector guide](../../vectors/README.md). The circuit and setup
live in `vectors/golden/poseidon2/`, the run in `vectors/lane_golden/poseidon2/`.
This small circuit leaves full-size generation cost open.
