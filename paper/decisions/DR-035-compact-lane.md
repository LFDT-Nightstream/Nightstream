# DR-035. Compact lane accumulator

**Implemented in Lean and Rust beside version 1. No acceptance recorded.**
The caller selects the [compact v2 package](../../vectors/lane_package_v2/).
Live Starstream uses version 1. Applications that need the individual
claims must use the full encoding.

## What the digest authenticates

The next step reads the two claims and error through one constant
`c₀ = e + Y₀ + β₀Y₁`. Compact v2 retains that element, the commitment,
point, generators, `β` and `u`. Its canonical representative sets
both claims to zero and `e = c₀`. This saves 128 field words per
running instance. Akita uses the canonical representative.

Under the prime and nonsquare hypotheses, [`linear_lift_project`,
`out_lift_project` and `decide_lift_project`](../../formal/ProtogaLattice/Implementation/Folding/Lane/Computation/Compact.lean)
preserve the linear reading, the fold output at fixed challenges and
proof, and the decider at fixed layout, key, bound and witness.
Binding covers the projection only.

The [Rust encoding](../../crates/protogalattice/src/folding/compact.rs)
uses separate accumulator and state domains. The challenge order
stays the same. On the base step compact v2 selects the initial digest
(`CompactLane.selectedDigest`). Full v1 writes the initial accumulator
into the successor block before hashing (`laneAccScaleFC`,
`FreshOutputFields.output_block`).

| F′ at the reference shape | Original v1 | Optimized v1 | Compact v2 |
| --- | ---: | ---: | ---: |
| Input columns | 3,843 | 3,843 | 3,715 |
| Own columns | 94,374 | 93,783 | 88,048 |
| Constraint rows | 94,445 | 93,854 | 88,119 |

## Package changes

The compact DR-023 sampler checks centered ternary digits with `x⁷ = x`
and quinary digits with `x(x² − 1)(x² − 4)(x² + 5) = 0`. At the v1 prime
`gcd(6,q − 1) = 2` and `−5` has no square root. Given these field
conditions and inputs depending only on earlier columns,
`CompactDrawSampler` gives the same coefficients and an honest
assignment satisfying all 628 rows. Four draws save 888 rows and
columns per step.

For private Karatsuba triples, store `p₀ + 2p₁`, `p₁` and
`p₂ − p₀ − p₁` where `p₀ = a₀b₀`, `p₁ = a₁b₁` and
`p₂ = (a₀ + a₁)(b₀ + b₁)`. The outer coordinates are the product's
components. Each triple stays inside one private expression batch.
Consuming rows use the inverse substitution. `KaratsubaBasis.encodedRows`
and `CompactLane.encodedSlotFill_eq` relate the satisfying assignments
and honest recipe. `CompactLane.sound`, `CompactLane.complete`,
`CompactLane.packageAssembly` and `CompactLane.packagePp` retain the fit, span and well-formedness hypotheses.

The registered transform removed 615,815 sparse entries and 786,496
recipe words without changing the public layout or row count.
Both versions need the original package and public-parameter digest
for each historical statement, even when the wire version is unchanged.
