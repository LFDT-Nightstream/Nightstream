import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSlotCompression

/-! # Two-slot IVC, variant R: the compression argument in place of the two lattice slot witnesses -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open scoped Matrix

/-- DR-043, section 1: what the two-slot final check asks of each slot witness. It accepts a
running instance with a witness for each slot exactly when both depths are within the cap and
each witness is in DR-030's relation `LaneAccRel` for its slot's accumulator, private CCS and
lane layout under the one commitment key: the opening `A w = cm`, the infinity norm
`‖w‖_∞ ≤ limit K d` at the slot's depth `d`, exactly, and the linear equation
`∑_a pow_a(β) row_a(u, Ŷ, w) = e` at the accumulator's carried point. The carried point is in
`F_q[u]/(u^2 − r)`, the quadratic extension. `slot_bound_by_depth` gives the bound's value. -/
theorem slot_final_check_relation {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ)
    (U : Running X.shape.Acc) (W : Slots X.shape.AccWitness) :
    X.finalCheck n U W ↔ U.schedule.within X.cap ∧ ∀ slot,
      LaneAccRel (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r)) (negaRingTwist q N)
        (binEquiv ℓ₁) ((X.lay slot).span.toLayout q) (negaNorm q N) (X.key.map RqC.toRq)
        ((X.cs slot).toSpec.priv (X.cs slot).pubSet)
        (Params.TwoSlot.limit X.K (U.schedule.depths.get slot))
        (toLaneAcc X.idx X.bits (U.slots.get slot)) fun j => RqC.toRq (W.get slot j) :=
  finalCheck_iff X n U W

/-- DR-043, section 1: the slot bound by depth. With `K` children the honest bound of a slot at
depth `d` is `(K + 1 + d) · 128`. It does not shrink with the depth, and with at most 10 children
at a depth of at most 64 it is at most `9600`. At the cap it is `9472` with 9 children and
`9600` with 10 (`bounds_nine`, `bounds_ten`). -/
theorem slot_bound_by_depth (K d : ℕ) :
    Params.TwoSlot.limit K d = (K + 1 + d) * 128 ∧
      (∀ cap, d ≤ cap → Params.TwoSlot.limit K d ≤ Params.TwoSlot.limit K cap) ∧
      (K ≤ 10 → d ≤ 64 → Params.TwoSlot.limit K d ≤ 9600) :=
  limit_by_depth K d

/-- DR-043, section 2: knowledge of the compressed slot check with ideal Akita openings. The
check is one compression argument with a running claim and a table for each lattice slot
(`SlotCompression.game`), in the verifier model of DR-028's single-lane compressed final
verifier. For a setup whose argument fits with error at most `ε` at all depths within the cap
(`Premises`), a prover with `Q` queries in the state-restoration experiment makes the verifier
accept a running instance that the two-slot final check rejects with the witnesses that the
prover's `W` holds on the two claims' slices, with probability at most `Q · ε`. So the extractor
is the reading of `W`, and it does not rewind.

The prover names `W` and `V` in the clear here. The deployed argument commits them and Akita
opens them, which `slot_compression_knowledge` covers under a hypothesis. -/
theorem slot_compression_knowledge_ideal {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε) (st : Strategy (SlotResult X))
    (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o) ≤ Q * ε :=
  S.sound prem st Q

/-- DR-043, section 2: knowledge of the compressed slot check with Akita's openings. The
hypothesis `akita` is DR-028's `AkitaKnowledge` (section 7) stated for this game: for every
prover `real` with Akita's openings, whose probability of the event is `winsOf real`, there is a
prover of the game with ideal openings and the same `Q` queries whose probability of the event
is at most `εAkita` lower. The event is `SlotForged`: the verifier accepts a running instance
that no slot witnesses make pass the two-slot final check. Under it each prover wins with
probability at most `Q · ε + εAkita`.

`εAkita` has no number in Lean. It is the error of Akita's knowledge soundness, whose extractor
rewinds the prover in the classical random-oracle model (ePrint 2026/1983, Theorem 3.10), so it
is a computational term of its own and not a share of the permutations that the bounds of
variant R count. No claim adds it to them. -/
theorem slot_compression_knowledge {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε) {Real : Type} (winsOf : Real → ℝ)
    (Q : ℕ) (εAkita : ℝ) (akita : OpeningKnowledge S.game winsOf SlotForged Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  S.real_sound prem winsOf Q εAkita akita real

/-- DR-043, section 2: what acceptance by the compressed final verifier gives. `CompressedAccepts`
is the deployed final verifier `RAccepts` of variant R with the result of the slot argument in
place of the two slot witnesses. A claim that it accepts on a function `O` on the sponge's
states either has slot witnesses `W` with which `RAccepts` accepts it on `O`, so the witnesses
pass the original two-slot final check, or its proof holds a slot result that is `SlotForged`.
This is a case split on the slot result that the claim holds, and it has no probability:
`CompressedAccepts` reads the result as a field of the proof and does not run the game's
verifier. `slot_compression_knowledge` bounds the event `SlotForged` of the game's own
experiment, for a prover of the game. No theorem bounds the chance that an adversary of
`CompressedAccepts` writes a forged result into a claim.

Nothing here bounds the chance of accepting a false claim: no probability is proved for the
deployed scheme with or without the argument, and the ideal scheme's theorem
(`variant_r_ideal_knowledge_sound`) does not read the lattice final check. -/
theorem slot_compression_accepts_witnessed {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {K : Type} [Field K] [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ}
    (R : X.VariantR K cp ν lam l₂ sp tq ρ) {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (SlotResult X × R.Final)} (accepts : R.CompressedAccepts O claim) :
    (∃ W, R.RAccepts O (R.withSlots W claim)) ∨
      ∃ p, claim.proof = some p ∧ SlotForged p.decider.1 :=
  R.compressedAccepts_witnessed accepts

/-- DR-043, section 2: completeness of the compressed slot check at the level of the claims. For
a running instance that passes the two-slot final check with the slot witnesses `Ws`, a layout
whose slices hold a witness of `2^ℓ₁` ring elements, and a table `W` that holds each witness on
its claim's slice, the values that the honest prover names satisfy the argument's `Relation` and
pass each claim's check against its slot's accumulator.

It is not a statement that the game accepts an honest prover: the argument's own completeness is
the ported one at the level of the claims, as for the single-lane compressed final verifier. -/
theorem slot_compression_complete {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (S : X.SlotCompression) (U : Running X.shape.Acc) (Ws : Slots X.shape.AccWitness)
    (W : ℕ → ZMod q) (final : X.finalCheck 0 U Ws)
    (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (S.layout.witness c).vars)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y) :
    Relation (S.argParams U.schedule.depths) (S.honestClaims U Ws) W ∧
      S.Checks U (S.honestClaims U Ws) :=
  S.complete U Ws W final fits holds

/-- DR-043, section 3: the argument's error at v1's shapes for the two slots. At `q = 2^64 − 59`
with challenges in `F_{q^2}`, rank 17, the ring of degree 64 and 4 matrices, a setup with 4
lookup challenges, 5 row variables, a column point of 2 variables and a well-formed layout whose
two slices have at most `2^26` cells below a span of `2^27` fits at all depths within a cap of at
most 64, for at most 10 children, with error at most `2^−121`.

DR-028's number, `CompressLaneError`, is for claims of at most `2^25` cells and a table bound of
at most `8192`. A slot has `2^26` cells and a bound of up to `9600`, so this is a new number from
the same formula. The layout's well-formedness is a hypothesis: `V1RSlotCompression` gives a
layout that meets it at the deployed instance. -/
theorem slot_compression_error {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (S : X.SlotCompression) (hq : q = Params.v1Modulus) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 17) (hs : s = 4)
    (children : X.K ≤ 10) (cap : X.cap ≤ 64) (hL : S.lookups = 4) (hrow : S.rowVars = 5)
    (hcol : S.columnVars = 2) (cells : ∀ c, (S.layout.witness c).vars ≤ 26)
    (span : S.layout.spanVars ≤ 27)
    (key_fits : ∀ c, (S.layout.witness c).vars - ℓ₀ ≤ S.layout.keyBlockVars)
    (wf : ∀ depths : Slots ℕ, (∀ slot, depths.get slot ≤ X.cap) →
      WellFormed (S.argParams depths)) :
    S.Premises (1 / 2 ^ 121) :=
  S.premises_of_shapes hq hℓ₀ hκ hs children cap hL hrow hcol cells span key_fits wf

end ProtogaLattice.Claims.TwoAccumulator
