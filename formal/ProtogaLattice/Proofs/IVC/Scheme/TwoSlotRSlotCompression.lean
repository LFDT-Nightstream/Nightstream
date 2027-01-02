import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRSlotCompression
import ProtogaLattice.Implementation.Folding.Lane.Computation.CompressError
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge

/-!
# Variant R: knowledge and completeness of the compressed slot check

Decision records: `paper/decisions/DR-043-slot-compression.md` and
`paper/decisions/DR-028-akita-compression.md`, sections 1, 5 and 7. The game is
`SlotCompression.game` of `Spec.IVC.Scheme.TwoSlotRSlotCompression`: one compression argument
with a running claim for each lattice slot of variant R.

The claims of `Implementation.Folding.Lane.Computation.Compress` hold for any number of claims,
any bounds and any layout, so they apply to the two slots unchanged (`claims_decide`,
`claims_complete`, `claimCheck_honest`). The numbers of `CompressLaneError` do not: they are
stated for claims of at most `2^25` cells and a bound of at most `8192`, and a slot has `2^26`
cells and a bound of up to `9600`. `error_le_shapes` is that bound at any cell count and any
table bound, and `slot_error` its number for the two slots.

* `slotAt_claimOf`, `claimOf_slotAt`: the claims and the slots correspond.
* `finalCheck_iff`, `limit_eq`: **what the two-slot final check asks of each slot witness**: the
  opening, the equation at the carried point and the norm `(K + 1 + d) · 128` at depth `d`.
* `limit_le_cap`, `slotBound_le`: a slot's bound is at most `Params.TwoSlot.limit K cap`, and
  `limit K cap ≤ 9600` for at most 10 children at the cap 64 (`limit_le_ten`).
* `SlotCompression.Fits`, `Premises`: what the argument needs at the slots' depths, with its
  error at most `ε`, and that it holds at all depths within the cap.
* `SlotCompression.clear_of_checks`: `Relation` and the checks give the two-slot final check on
  the witnesses of the claims' slices.
* `SlotCompression.game_ends`, `game_avoids`, `game_densityLe`: an accepted outcome is within the
  cap and passes its checks; off the bad sets it is `Clear`; each draw has density at most `ε`.
* `SlotCompression.sound`, `sound_forged`: **with ideal Akita openings**, a prover with `Q`
  queries makes the verifier accept an outcome that is not `Clear` with probability at most
  `Q · ε`. The extractor is the reading of `W` on the two slices.
* `SlotCompression.real_sound`: **with Akita's openings**, under DR-028's `AkitaKnowledge` for
  this game and the event `SlotForged`, each prover wins with probability at most
  `Q · ε + εAkita`. The term `εAkita` is not a count of permutation queries.
* `SlotCompression.honestClaims`, `complete`: **completeness at the level of the claims**: for a
  running instance that passes the two-slot final check with the witnesses `Ws`, and a `W` that
  holds them on the claims' slices, the honest values satisfy `Relation` and every check.
* `VariantR.rAccepts_of_clear`, `rAccepts_of_witnessed`, `compressedAccepts_witnessed`: **the
  bridge to the deployed final verifier.** A claim that `CompressedAccepts` accepts with an
  outcome that has slot witnesses is a claim that `RAccepts` accepts with those witnesses; so an
  accepted compressed claim has slot witnesses that pass the original final check, or its
  outcome is `SlotForged`. It is a case split with no probability: the slot result is a
  field of the claim, and `CompressedAccepts` does not run the game's verifier.
* `error_le_shapes`, `slot_error`, `SlotCompression.premises_of_shapes`: at `q = 2^64 − 59`,
  `F_{q^2}`, `κ = 17`, `ℓ₀ = 6`, `s = 4`, 4 lookup challenges and a column point of 2 variables,
  two claims of at most `2^26` cells with bounds of at most `9600` below a span of `2^27` cells
  have error below `2^−121`.
-/

namespace ProtogaLattice.Exec.Compress.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Protocols
open ProtogaLattice.Compression.Verifier
open ProtogaLattice.Params (v1Modulus)

section Shapes

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [Algebra (ZMod q) E]
  {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

/-- `error` at v1's field, ring, rank and matrices with `L = 4` lookup challenges and a column
point of `2` variables, for at most `N` claims of at most `2^C` cells and bound `B` each, below a
span of `2^S` cells. `error_le_v1` is the case `C = 25`, `B = 8192`. -/
theorem error_le_shapes
    (vf : VerifierData (params (E := E) A L cs bound table lookups rowVars layout))
    (hq : q = v1Modulus) (card_E : Fintype.card E = q ^ 2) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 17)
    (hs : s = 4) (hL : lookups = 4) (columns : vf.columnVars = 2) {C B N S : ℕ}
    (cells : ∀ c, (layout.witness c).vars ≤ C) (bounds : ∀ c, bound c ≤ B)
    (claims : n ≤ N) (span : layout.spanVars ≤ S) :
    error vf ≤ N * (((2 ^ C + (2 * B + 1) : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((N - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) := by
  subst hq hℓ₀ hκ hs hL
  have q_pos : (0 : ℝ) < v1Modulus := by norm_num [v1Modulus]
  have K_pos : (0 : ℝ) < (v1Modulus ^ 2 : ℕ) := by norm_num [v1Modulus]
  rw [error_params, card_E, columns]
  have tau : ∑ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
      v1Modulus) ^ 4 else 0) ≤ N * (((2 ^ C + (2 * B + 1) : ℕ) : ℝ) / v1Modulus) ^ 4 := by
    have each : ∀ c, (if table c then (((2 ^ (layout.witness c).vars + (2 * bound c + 1) : ℕ) : ℝ) /
        v1Modulus) ^ 4 else 0) ≤ (((2 ^ C + (2 * B + 1) : ℕ) : ℝ) / v1Modulus) ^ 4 := fun c => by
      split_ifs
      swap
      · positivity
      refine pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right ?_ q_pos.le) 4
      have := Nat.pow_le_pow_right two_pos (cells c)
      have := bounds c
      exact_mod_cast (by omega :
        2 ^ (layout.witness c).vars + (2 * bound c + 1) ≤ 2 ^ C + (2 * B + 1))
    refine (sum_le_sum fun c _ => each c).trans ?_
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast claims) (by positivity)
  have rings : (((n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1))) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((((N - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega :
      n - 1 + (17 + 1 + 4 + (2 ^ 6 - 1)) ≤ N - 1 + (22 + 63))) K_pos.le
  have spanned : ((2 + layout.spanVars : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) ≤
      ((2 + S : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) :=
    div_le_div_of_nonneg_right (by exact_mod_cast (by omega : 2 + layout.spanVars ≤ 2 + S))
      K_pos.le
  push_cast at tau rings spanned ⊢
  linarith

end Shapes

/-- The numbers of `error_le_shapes` at the two lattice slots of variant R: `2` claims of `2^26`
cells with bound `9600` below a span of `2^27` cells give less than `2^−121`. -/
theorem slot_error :
    (2 : ℕ) * (((2 ^ 26 + (2 * 9600 + 1) : ℕ) : ℝ) / v1Modulus) ^ 4 +
      ((((2 - 1 + (22 + 63)) : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ) +
        ((2 + 27 : ℕ) : ℝ) / (v1Modulus ^ 2 : ℕ)) +
      3 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) + 2 / (v1Modulus ^ 2 : ℕ) < 1 / 2 ^ 121 := by
  norm_num [v1Modulus]

end ProtogaLattice.Exec.Compress.Lane

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.RoK
open scoped Matrix

namespace LaneTwoSlotIVC

theorem slotAt_claimOf (slot : CircuitKind) : slotAt (claimOf slot) = slot := by
  cases slot <;> rfl

theorem claimOf_slotAt (c : Fin 2) : claimOf (slotAt c) = c := by
  fin_cases c <;> rfl

/-- The honest bound does not shrink with the depth. -/
theorem limit_le_cap (K : ℕ) {d cap : ℕ} (within : d ≤ cap) :
    Params.TwoSlot.limit K d ≤ Params.TwoSlot.limit K cap :=
  Nat.add_le_add_left (Nat.mul_le_mul_left _ within) _

/-- With at most 10 children, the honest bound at a depth of at most 64 is at most `9600`. -/
theorem limit_le_ten {K d : ℕ} (children : K ≤ 10) (within : d ≤ 64) :
    Params.TwoSlot.limit K d ≤ 9600 := by
  have : Params.TwoSlot.limit K d = (K + 1) * 128 + 128 * d := rfl
  omega

/-- The honest bound at depth `d` is `(K + 1 + d) · 128`. -/
theorem limit_eq (K d : ℕ) : Params.TwoSlot.limit K d = (K + 1 + d) * 128 := by
  have : Params.TwoSlot.limit K d = (K + 1) * 128 + 128 * d := rfl
  omega

/-- The honest bound by depth: its value, that it does not shrink with the depth, and that it is
at most `9600` for at most 10 children at a depth of at most 64. -/
theorem limit_by_depth (K d : ℕ) :
    Params.TwoSlot.limit K d = (K + 1 + d) * 128 ∧
      (∀ cap, d ≤ cap → Params.TwoSlot.limit K d ≤ Params.TwoSlot.limit K cap) ∧
      (K ≤ 10 → d ≤ 64 → Params.TwoSlot.limit K d ≤ 9600) :=
  ⟨limit_eq K d, fun _ within => limit_le_cap K within, limit_le_ten⟩

/-- **What the two-slot final check asks of each slot witness.** It accepts exactly when both
depths are within the cap and each slot's witness is in DR-030's relation `LaneAccRel` for the
slot's accumulator, private CCS and layout under the commitment key: the opening `A w = cm`, the
norm `‖w‖_∞ ≤ limit K d` at the slot's depth `d`, and the equation
`∑_a pow_a(β) row_a(u, Ŷ, w) = e` at the accumulator's carried point, which is a point of
`F_q[u]/(u^2 − r)`. -/
theorem finalCheck_iff {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (n : ℕ)
    (U : Running X.shape.Acc) (W : Slots X.shape.AccWitness) :
    X.finalCheck n U W ↔ U.schedule.within X.cap ∧ ∀ slot,
      LaneAccRel (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r)) (negaRingTwist q N)
        (binEquiv ℓ₁) ((X.lay slot).span.toLayout q) (negaNorm q N) (X.key.map RqC.toRq)
        ((X.cs slot).toSpec.priv (X.cs slot).pubSet)
        (Params.TwoSlot.limit X.K (U.schedule.depths.get slot))
        (toLaneAcc X.idx X.bits (U.slots.get slot)) fun j => RqC.toRq (W.get slot j) :=
  Iff.and Iff.rfl (forall_congr' fun _ => laneDecide_iff _ _ _ _ _ _ _ _)

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

omit [NeZero q] in
theorem slotBound_le (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    {depths : Slots ℕ} (within : ∀ slot, depths.get slot ≤ X.cap) (c : Fin 2) :
    X.slotBound depths c ≤ Params.TwoSlot.limit X.K X.cap :=
  limit_le_cap X.K (within (slotAt c))

variable [Fact q.Prime] [Fact (NonSquare q r)]

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

namespace SlotCompression

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : X.SlotCompression)

omit [NeZero q] [Fact (NonSquare q r)] in
theorem get_witnessesOf (W : ℕ → ZMod q) (slot : CircuitKind) :
    (S.witnessesOf W).get slot = sliceWitnessC W (S.layout.witness (claimOf slot)) := by
  cases slot <;> rfl

/-- What the argument needs at the slots' depths: a well-formed layout whose slices have fewer
than `q` cells and fit the key's blocks, the lookups within the column point, the key's rows
within its row variables, and the argument's error at most `ε`. -/
structure Fits (ε : ℝ) (depths : Slots ℕ) : Prop where
  wf : WellFormed (S.argParams depths)
  small : ∀ c, 2 ^ (S.layout.witness c).vars < q
  columns : S.lookups ≤ 2 ^ S.columnVars
  rows : κ ≤ 2 ^ S.rowVars
  key_fits : ∀ c, (S.layout.witness c).vars - ℓ₀ ≤ S.layout.keyBlockVars
  error_le : error (S.vf depths) ≤ ε

/-- `ε` is not negative, and the argument fits at all depths within the cap. -/
def Premises (ε : ℝ) : Prop :=
  0 ≤ ε ∧ ∀ depths : Slots ℕ, (∀ slot, depths.get slot ≤ X.cap) → S.Fits ε depths

variable {S}

/-- `Relation` and the checks give the two-slot final check on the witnesses of the claims'
slices: the lane `claims_decide` puts each slot's slice in `laneDecide` at the slot's bound. -/
theorem clear_of_checks {U : Running X.shape.Acc}
    {st : Fin 2 → ClaimValues (ZMod q) (Fq2 q r)} {W : ℕ → ZMod q}
    (wf : WellFormed (S.argParams U.schedule.depths)) (within : U.schedule.within X.cap)
    (holds : Relation (S.argParams U.schedule.depths) st W) (checks : S.Checks U st) :
    S.Clear (U, st, W) := by
  refine ⟨within, fun slot => ?_⟩
  have decided := claims_decide X.bits X.key (fun c => X.lay (slotAt c))
    (fun c => X.cs (slotAt c)) (X.slotBound U.schedule.depths) (fun _ => true) S.lookups
    S.rowVars S.layout (fun c => U.slots.get (slotAt c)) st W wf holds (claimOf slot) rfl
    (checks (claimOf slot))
  change laneDecide (X.lay slot) X.idx X.bits (X.cs slot) X.key
    (Params.TwoSlot.limit X.K (U.schedule.depths.get slot)) (U.slots.get slot)
    ((S.witnessesOf W).get slot) = true
  rw [get_witnessesOf, S.idx]
  cases slot <;> exact decided

variable (S)

/-- Every outcome that the verifier accepts has its depths within the cap and passes its
checks. -/
theorem game_ends :
    S.game.Ends fun res => ∀ o, res = some o → o.1.schedule.within X.cap ∧ S.Checks o.1 o.2.1 := by
  intro U
  dsimp only
  split_ifs with within
  · rw [ends_bind]
    refine Ends.of_forall (fun res o ho => ?_) _
    rcases res with _ | a
    · cases ho
    · simp only [Option.bind_some] at ho
      split_ifs at ho with checks
      cases ho
      exact ⟨within, checks⟩
  · intro o ho
    cases ho

/-- On each path of `game` that avoids the bad sets, an accepted outcome is `Clear`. -/
theorem game_avoids {ε : ℝ} (prem : S.Premises ε) :
    S.game.Avoids fun res => ∀ o, res = some o → S.Clear o := by
  intro U
  dsimp only
  split_ifs with within
  · have fits := prem.2 _ within
    rw [avoids_bind]
    have main : (Compression.Verifier.game (S.vf U.schedule.depths)).Avoids fun res =>
        ∀ a, res = some a → Relation (S.argParams U.schedule.depths) a.1 a.2 :=
      Compression.Verifier.game_avoids (S.vf U.schedule.depths) fits.wf
        (countsNonzero_params _ _ _ _ _ _ _ _ fits.small)
        (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) fits.columns fits.rows fits.key_fits
    refine main.mono fun res hres o ho => ?_
    rcases res with _ | a
    · cases ho
    · simp only [Option.bind_some] at ho
      split_ifs at ho with checks
      cases ho
      exact clear_of_checks fits.wf within (hres a rfl) checks
  · intro o ho
    cases ho

/-- Each draw of `game` has density at most `ε`. -/
theorem game_densityLe {ε : ℝ} (prem : S.Premises ε) : S.game.DensityLe ε := by
  intro U
  dsimp only
  split_ifs with within
  · have fits := prem.2 _ within
    exact densityLe_bind
      ((Compression.Verifier.game_densityLe (S.vf U.schedule.depths) fits.wf).mono fits.error_le)
      (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial
  · trivial

/-- **Knowledge of the compressed slot check with ideal Akita openings.** In the
state-restoration experiment with `Q` queries, the verifier accepts an outcome whose slices of
`W` do not pass the two-slot final check with probability at most `Q · ε`. -/
theorem sound {ε : ℝ} (prem : S.Premises ε) (st : Strategy (SlotResult X)) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o) ≤ Q * ε :=
  restore_sound S.game st (fun res => ∀ o, res = some o → S.Clear o) ε (S.game_avoids prem)
    (S.game_densityLe prem) prem.1 Q

/-- With ideal openings, the verifier accepts a running instance with no slot witnesses with
probability at most `Q · ε`. -/
theorem sound_forged {ε : ℝ} (prem : S.Premises ε) (st : Strategy (SlotResult X)) (Q : ℕ) :
    prob st (restore S.game Q []) SlotForged ≤ Q * ε :=
  (prob_mono st _ fun _ forged clear => forged fun a ha o ho => ⟨_, clear a ha o ho⟩).trans
    (S.sound prem st Q)

/-- **Knowledge of the compressed slot check with Akita's openings.** Under DR-028's
`AkitaKnowledge` for this game and the event `SlotForged`, with the error `εAkita`, each prover
with Akita's openings makes the verifier accept a running instance with no slot witnesses with
probability at most `Q · ε + εAkita`. -/
theorem real_sound {ε : ℝ} (prem : S.Premises ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ)
    (εAkita : ℝ) (akita : OpeningKnowledge S.game winsOf SlotForged Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound_forged prem st Q) real

/-- The values that the honest prover names for the claim of each slot, with the slot witnesses
`Ws`: the accumulator's commitment, point and slack. -/
noncomputable def honestClaims (U : Running X.shape.Acc) (Ws : Slots X.shape.AccWitness)
    (c : Fin 2) : ClaimValues (ZMod q) (Fq2 q r) :=
  honestValues (X.lay (slotAt c)).span (S.priv c)
    (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).cm
    (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).r
    (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).u
    fun j => RqC.toRq (Ws.get (slotAt c) j)

/-- **Completeness of the compressed slot check at the level of the claims.** For a running
instance that passes the two-slot final check with the slot witnesses `Ws`, and a table `W` that
holds each witness on its claim's slice, the honest values satisfy `Relation` and pass every
check. -/
theorem complete (U : Running X.shape.Acc) (Ws : Slots X.shape.AccWitness) (W : ℕ → ZMod q)
    (final : X.finalCheck 0 U Ws)
    (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (S.layout.witness c).vars)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y) :
    Relation (S.argParams U.schedule.depths) (S.honestClaims U Ws) W ∧
      S.Checks U (S.honestClaims U Ws) := by
  have rel : ∀ c : Fin 2, LaneAccRel bF (negaRingTwist q (2 ^ ℓ₀)) (binEquiv ℓ₁)
      ((X.lay (slotAt c)).span.toLayout q) (negaNorm q (2 ^ ℓ₀)) (X.key.map RqC.toRq) (S.priv c)
      (X.slotBound U.schedule.depths c)
      (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c)))
      (fun j => RqC.toRq (Ws.get (slotAt c) j)) := fun c => by
    have decided := (laneDecide_iff _ _ _ _ _ _ _ _).mp (final.2 (slotAt c))
    rw [S.idx] at decided
    exact decided
  refine ⟨?_, fun c => ?_⟩
  · exact claims_complete (X.key.map RqC.toRq) (fun c => (X.lay (slotAt c)).span) S.priv
      (X.slotBound U.schedule.depths) (fun _ => true) S.lookups S.rowVars S.layout
      (fun c => (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).cm)
      (fun c => (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).r)
      (fun c => (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c))).u)
      (fun c j => RqC.toRq (Ws.get (slotAt c) j)) W fits (fun c => (rel c).1)
      (fun c _ => (rel c).2.1) holds
  · exact claimCheck_honest bF (X.key.map RqC.toRq) (X.lay (slotAt c)).span (S.priv c) _ _ _ _
      (toLaneAcc_G_zero _ _) (rel c)

attribute [local irreducible] Real.instLT in
/-- At v1's field, rank and ring with 4 matrices, a setup with 4 lookup challenges, 5 row
variables, a column point of 2 variables and a well-formed layout of slices of at most `2^26`
cells below a span of `2^27`, for at most 10 children and a cap of at most 64, fits at all
depths within the cap with error at most `2^−121`. -/
theorem premises_of_shapes (hq : q = Params.v1Modulus) (hℓ₀ : ℓ₀ = 6) (hκ : κ = 17) (hs : s = 4)
    (children : X.K ≤ 10) (cap : X.cap ≤ 64) (hL : S.lookups = 4) (hrow : S.rowVars = 5)
    (hcol : S.columnVars = 2) (cells : ∀ c, (S.layout.witness c).vars ≤ 26)
    (span : S.layout.spanVars ≤ 27)
    (key_fits : ∀ c, (S.layout.witness c).vars - ℓ₀ ≤ S.layout.keyBlockVars)
    (wf : ∀ depths : Slots ℕ, (∀ slot, depths.get slot ≤ X.cap) →
      WellFormed (S.argParams depths)) :
    S.Premises (1 / 2 ^ 121) := by
  subst hq hℓ₀ hκ hs
  refine ⟨by positivity, fun depths within => ?_⟩
  have bounds : ∀ c, X.slotBound depths c ≤ 9600 := fun c =>
    limit_le_ten children ((within (slotAt c)).trans cap)
  refine ⟨wf depths within, fun c => ?_, by rw [hL, hcol]; norm_num, by rw [hrow]; norm_num,
    key_fits, ?_⟩
  · exact lt_of_le_of_lt (Nat.pow_le_pow_right two_pos (cells c))
      (by norm_num [Params.v1Modulus])
  · have shaped := error_le_shapes _ _ _ _ _ _ _ _ (S.vf depths) rfl (Fq2.card _ _) rfl rfl rfl hL
      hcol (C := 26) (B := 9600) (N := 2) (S := 27) cells bounds le_rfl span
    exact (shaped.trans_lt slot_error).le

end SlotCompression

namespace VariantR

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **A compressed claim with slot witnesses is a deployed claim.** If the compressed final
verifier accepts a claim whose slot argument accepted the outcome `o`, and the slot witnesses
`W` pass the two-slot final check on the outcome's running instance, then the deployed final
verifier `RAccepts` accepts the claim with `W` as its slot witnesses. -/
theorem rAccepts_of_witnessed {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (SlotResult X × R.Final)}
    {p : FinalProof R.types (SlotResult X × R.Final)} {o : SlotOutcome X}
    {W : Slots X.shape.AccWitness} (accepts : R.CompressedAccepts O claim)
    (proof : claim.proof = some p) (outcome : p.decider.1 = some (some o))
    (final : X.finalCheck 0 o.1 W) : R.RAccepts O (R.withSlots W claim) := by
  obtain ⟨n, z0, zn, pr⟩ := claim
  cases proof
  obtain ⟨⟨pos, hash, U, verify, o', ho', same⟩, cert, steps⟩ := accepts
  have ho : o' = o := Option.some.inj (Option.some.inj (ho'.symm.trans outcome))
  subst ho
  obtain ⟨calls, opens, short⟩ := cert p rfl
  refine ⟨⟨pos, hash, U, verify, ?_⟩, calls, fun p' hp' => ?_, steps⟩
  · change X.finalCheck n U.1 W
    rw [← same]
    exact final
  · cases hp'
    exact ⟨opens, short⟩

/-- The bridge at the witnesses that the argument's `W` holds: an accepted compressed claim
whose outcome is `Clear` is accepted by `RAccepts` with the witnesses of the claims' slices. -/
theorem rAccepts_of_clear (S : X.SlotCompression)
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (SlotResult X × R.Final)}
    {p : FinalProof R.types (SlotResult X × R.Final)} {o : SlotOutcome X}
    (accepts : R.CompressedAccepts O claim) (proof : claim.proof = some p)
    (outcome : p.decider.1 = some (some o)) (clear : S.Clear o) :
    R.RAccepts O (R.withSlots (S.slotWitnesses o) claim) :=
  R.rAccepts_of_witnessed accepts proof outcome clear

/-- **Acceptance gives slot witnesses or a forged slot argument.** A claim that the compressed
final verifier accepts either has slot witnesses with which the deployed final verifier
`RAccepts` accepts it, or its proof holds a slot result that is `SlotForged`: an accepted outcome
whose running instance no slot witnesses make pass the two-slot final check.

This is a case split on the result that the claim holds, and it has no probability.
`CompressedAccepts` reads the slot result as a field of the proof and does not run the game's
verifier. `real_sound` bounds the event `SlotForged` of the game's own experiment, for a prover
of the game. No theorem bounds the chance that an adversary of `CompressedAccepts` writes a
forged result into a claim: that needs a final verifier defined by running the argument's
verifier, which is not stated. -/
theorem compressedAccepts_witnessed {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (SlotResult X × R.Final)} (accepts : R.CompressedAccepts O claim) :
    (∃ W, R.RAccepts O (R.withSlots W claim)) ∨
      ∃ p, claim.proof = some p ∧ SlotForged p.decider.1 := by
  rcases hp : claim.proof with _ | p
  · left
    obtain ⟨n, z0, zn, pr⟩ := claim
    cases hp
    obtain ⟨start, -, steps⟩ := accepts
    refine ⟨⟨0, 0⟩, start, ?_, fun p' hp' => ?_, steps⟩
    · simp only [claimCheckM, withSlots, Option.map_none, OracleComp.run_pure']
    · simp only [withSlots, Option.map_none, reduceCtorEq] at hp'
  · obtain ⟨o, outcome⟩ : ∃ o : SlotOutcome X, p.decider.1 = some (some o) := by
      have first := accepts.1
      unfold IVC.Scheme.Accepts at first
      rw [hp] at first
      obtain ⟨-, -, U, -, o, ho, -⟩ := first
      exact ⟨o, ho⟩
    by_cases witnessed : SlotWitnessed o
    · obtain ⟨W, final⟩ := witnessed
      exact Or.inl ⟨W, R.rAccepts_of_witnessed accepts hp outcome final⟩
    · refine Or.inr ⟨p, rfl, fun all => witnessed (all _ outcome o rfl)⟩

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
