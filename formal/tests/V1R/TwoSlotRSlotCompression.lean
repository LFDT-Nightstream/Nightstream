import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSlotCompression
import tests.V1R.TwoSlotRVerifier
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the compression argument in place of the two lattice slot witnesses

Decision records: `paper/decisions/DR-043-slot-compression.md`,
`paper/decisions/DR-028-akita-compression.md`, sections 1, 5 and 7, and
`paper/decisions/DR-041-refresh-certificate.md`, section 7. The deployed final proof of variant R
holds one witness of `2^20` ring elements of 64 coefficients for each lattice slot. Here one
compression argument with a claim for each slot stands in their place
(`Spec.IVC.Scheme.TwoSlotRSlotCompression`).

* `slotLayout`: **a layout of `W` for the two claims**: each slot's witness on `2^26` cells, the
  light slot from cell `0` and the refresh slot from cell `2^26`, a span of `2^27` cells, each
  table's counts on `2^15` cells from cell `2^27`, in a `W` of `2^28` cells, with key blocks of
  `2^20`.
* `slotLayout_wellFormed`: the layout is well formed for claims with bounds of at most `9600`.
* `rSlotSetup`, `rSlotSetup_premises`: the setup with that layout, 4 lookup challenges, 5 row
  variables and a column point of 2 variables, and its fit with error at most `2^−121`.
* `slotTable`, `slotTable_holds`: a `W` that holds two slot witnesses on the layout's slices.
* `rSlotWitnessElems`: the two slot witnesses are `134,217,728` elements of `ℤ_q`, `2^30` bytes
  at 8 bytes an element, of the `134,222,826` that `rProofBound` counts outside the fold proof
  and the certificate part.
* `RSlotCompression`, `V1RSlotCompression`, `V1RSlotCompressionTen`: **the compressed slot check
  at the deployed instance** with 9 and with 10 children.
-/

namespace ProtogaLattice.Tests.TwoSlotRSlotCompression

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.CertTagsR ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.TwoSlotRInstance

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

local notation "Q" => Params.v1Modulus

/-- **A layout of `W` for the two slots' claims.** Claim `c` has its witness on the `2^26` cells
from `c · 2^26` and its table's counts on the `2^15` cells from `2^27 + c · 2^15`. The witnesses
span `2^27` cells, `W` has `2^28`, and the key has blocks of `2^20`. -/
def slotLayout : Compress.Layout 2 where
  witness c := ⟨c.val * 2 ^ 26, 26⟩
  counts c := ⟨2 ^ 27 + c.val * 2 ^ 15, 15⟩
  witnessVars := 28
  spanVars := 27
  keyBlockVars := 20

section Layout

variable {q r κ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  {X : LaneTwoSlotIVC q r (2 ^ 6) (2 ^ 6) κ 6 20 ℓz s ℓ₂ t}

/-- `slotLayout` is well formed for the two claims at bounds of at most `9600`: the slices are
aligned and inside `W`, a witness of `2^20` blocks of `2^6` lanes fills its slice, a table of at
most `19201` values fits its counts, and the witnesses are inside the span. -/
theorem slotLayout_wellFormed (S : X.SlotCompression) (layout : S.layout = slotLayout)
    {depths : Slots ℕ} (bounds : ∀ c, X.slotBound depths c ≤ 9600) :
    WellFormed (S.argParams depths) where
  witness_fits c := by
    change (S.layout.witness c).Fits S.layout.witnessVars
    rw [layout]
    fin_cases c
    · exact ⟨⟨0, by norm_num [slotLayout]⟩, by norm_num [slotLayout], by norm_num [slotLayout]⟩
    · exact ⟨⟨1, by norm_num [slotLayout]⟩, by norm_num [slotLayout], by norm_num [slotLayout]⟩
  counts_fits c _ := by
    change (S.layout.counts c).Fits S.layout.witnessVars
    rw [layout]
    fin_cases c
    · exact ⟨⟨2 ^ 12, by norm_num [slotLayout]⟩, by norm_num [slotLayout],
        by norm_num [slotLayout]⟩
    · exact ⟨⟨2 ^ 12 + 1, by norm_num [slotLayout]⟩, by norm_num [slotLayout],
        by norm_num [slotLayout]⟩
  blocks_fit c := by
    change 2 ^ 6 * 2 ^ 20 ≤ 2 ^ (S.layout.witness c).vars
    rw [layout]
    norm_num [slotLayout]
  public_fit _ := Nat.zero_le _
  table_fit c _ := by
    change 2 * X.slotBound depths c + 1 ≤ 2 ^ (S.layout.counts c).vars
    rw [layout]
    have := bounds c
    norm_num [slotLayout]
    omega
  span_fit c _ := by
    change (S.layout.witness c).offset + 2 ^ (S.layout.witness c).vars ≤ 2 ^ S.layout.spanVars ∧
      (S.layout.witness c).vars ≤ S.layout.spanVars
    rw [layout]
    fin_cases c <;> norm_num [slotLayout]
  span_le := by
    change S.layout.spanVars ≤ S.layout.witnessVars
    rw [layout]
    norm_num [slotLayout]

end Layout

/-- A table that holds the witness `light` on the first `2^26` cells and `refresh` on the next
`2^26`. -/
noncomputable def slotTable {q : ℕ} [Fact q.Prime] (light refresh : Fin (2 ^ 20) → NegaQ q (2 ^ 6))
    (x : ℕ) : ZMod q :=
  if x < 2 ^ 26 then witnessCell light x else witnessCell refresh (x - 2 ^ 26)

/-- `slotTable` holds each slot's witness on its claim's slice of `slotLayout`. -/
theorem slotTable_holds {q : ℕ} [Fact q.Prime] (w : CircuitKind → Fin (2 ^ 20) → NegaQ q (2 ^ 6))
    (c : Fin 2) (y : ℕ) (cell : y < 2 ^ (slotLayout.witness c).vars) :
    slotTable (w .light) (w .refresh) ((slotLayout.witness c).offset + y) =
      witnessCell (w (slotAt c)) y := by
  have small : y < 2 ^ 26 := cell
  fin_cases c
  · change slotTable (w .light) (w .refresh) (0 * 2 ^ 26 + y) = witnessCell (w .light) y
    rw [slotTable, zero_mul, zero_add]
    exact ite_eq_left small
  · have past : ¬ 1 * 2 ^ 26 + y < 2 ^ 26 := by omega
    change slotTable (w .light) (w .refresh) (1 * 2 ^ 26 + y) = witnessCell (w .refresh) y
    rw [slotTable, one_mul] at *
    exact (ite_eq_right past).trans (by rw [Nat.add_sub_cancel_left])

/-- **The two slot witnesses of a deployed final proof are `134,217,728` elements of `ℤ_q`**,
`2^30` bytes at 8 bytes an element: the term `2^ℓ₁ · N + 2^ℓ₁ · N` of `VariantR.latticeBound` at
`ℓ₁ = 20` and `N = 64`. The lattice part and the side state outside the fold proof are
`134,222,826` elements (`rProofBound`), so `5,098` of them are not slot witnesses. -/
theorem rSlotWitnessElems :
    2 ^ 20 * 64 + 2 ^ 20 * 64 = 134217728 ∧ 134217728 * 8 = 2 ^ 30 ∧
      134222826 = 5098 + 134217728 := by
  decide

section Instance

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- The two-slot IVC of variant R at its sizes, with its ring degree written `2^6`. -/
noncomputable abbrev rSlotIVC : LaneTwoSlotIVC Q 2 (2 ^ 6) (2 ^ 6) 17 6 20 21 4 3 1 :=
  rSteps children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
    lays words

/-- Variant R at its sizes over `rSlotIVC`. -/
noncomputable abbrev rSlotScheme :
    (rSlotIVC children hK params seed circuits B T lays words).VariantR RField 4 25 7 1 123 132
      8 :=
  rScheme children hK params seed circuits B T (rSideGadgets children params seed circuits B T)
    lays words

/-- **The setup of the compressed slot check at variant R's sizes**: the coefficient slots are
`binEquiv 6`, 4 lookup challenges, 5 row variables for the key's 17 rows, the layout
`slotLayout`, a column point of 2 variables and no zero in `V`'s opening point. -/
noncomputable def rSlotSetup :
    (rSlotIVC children hK params seed circuits B T lays words).SlotCompression where
  idx := rfl
  lookups := 4
  rowVars := 5
  layout := slotLayout
  columnVars := 2
  zeros := 0

/-- **The setup fits at all depths within the cap with error at most `2^−121`**, for at most 10
children. -/
theorem rSlotSetup_premises (few : children ≤ 10) :
    (rSlotSetup children hK params seed circuits B T lays words).Premises (1 / 2 ^ 121) :=
  SlotCompression.premises_of_shapes _ rfl rfl rfl rfl few le_rfl rfl rfl rfl
    (fun c => by fin_cases c <;> exact le_rfl) le_rfl
    (fun c => by fin_cases c <;> exact le_rfl)
    fun _ within => slotLayout_wellFormed _ rfl fun c =>
      limit_le_ten few (within (slotAt c))

end Instance

/-- **The compressed slot check of variant R** at `children` children with the table bound
`bound`. At a parameter list, a seed and five tags, take any circuits, block, lane layouts and
lane words, the two-slot IVC `X` of variant R over them and variant R over it.

* **The relation.** The two-slot final check asks of each slot witness the opening of the slot's
  commitment under the key of rank 17, the linear equation at the accumulator's carried point,
  and an infinity norm of at most `(children + 1 + d) · 128` at the slot's depth `d`. That bound
  is the table bound of the slot's claim, and it is at most `bound` at every depth within the
  cap.
* **The field.** The carried point and the argument's challenges are in `F_q[u]/(u^2 − 2)`, of
  `q^2` elements. The degree-4 extension of variant R is the field of the hash accumulators and
  is not read by the lattice final check.
* **A setup exists.** `rSlotSetup` fits at all depths within the cap with error at most
  `2^−121`.
* **Knowledge with ideal openings.** For every setup that fits with error at most `2^−121`, a
  prover with `queries` queries in the state-restoration experiment makes the verifier accept a
  running instance whose slices of `W` fail the two-slot final check with probability at most
  `queries / 2^121`.
* **Knowledge with Akita's openings.** Under DR-028's `AkitaKnowledge` for this game and the
  event `SlotForged`, with the error `εAkita`, each prover wins with probability at most
  `queries / 2^121 + εAkita`. `εAkita` has no number, and it is a term of its own: it is not a
  share of the permutations of any bound of variant R.
* **The bridge.** A claim that `CompressedAccepts` accepts on a permutation `O` has slot
  witnesses with which `RAccepts` accepts it on `O`, or its slot result is `SlotForged`.
* **Completeness at the level of the claims.** For a running instance that passes the two-slot
  final check with witnesses `Ws`, and a `W` that holds them on the claims' slices, the honest
  values satisfy the argument's `Relation` and pass every check. For `rSlotSetup` the table
  `slotTable` is such a `W`.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RSlotCompression (children : ℕ) (hK : children + 1 < 2 ^ 32) (bound : ℕ) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
    let X := rSlotIVC children hK params seed circuits B T lays words
    let R := rSlotScheme children hK params seed circuits B T lays words
    (∀ (depths : Slots ℕ) (c : Fin 2),
      X.slotBound depths c = (children + 1 + depths.get (slotAt c)) * 128 ∧
        ((∀ slot, depths.get slot ≤ X.cap) → X.slotBound depths c ≤ bound)) ∧
    Fintype.card (Fq2 Q 2) = Q ^ 2 ∧
    (rSlotSetup children hK params seed circuits B T lays words).Premises (1 / 2 ^ 121) ∧
    ∀ S : X.SlotCompression, S.Premises (1 / 2 ^ 121) →
      (∀ (st : Strategy (SlotResult X)) (queries : ℕ),
        prob st (restore S.game queries [])
          (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o) ≤
            queries * (1 / 2 ^ 121)) ∧
      (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
        OpeningKnowledge S.game winsOf SlotForged queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 121) + εAkita) ∧
      (∀ (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
        (claim : Claim R.types (SlotResult X × R.Final)), R.CompressedAccepts O claim →
          (∃ W, R.RAccepts O (R.withSlots W claim)) ∨
            ∃ p, claim.proof = some p ∧ SlotForged p.decider.1) ∧
      ∀ (U : Running X.shape.Acc) (Ws : Slots X.shape.AccWitness), X.finalCheck 0 U Ws →
        (∀ W : ℕ → ZMod Q, (∀ c, 2 ^ 6 * 2 ^ 20 ≤ 2 ^ (S.layout.witness c).vars) →
          (∀ c, ∀ y < 2 ^ (S.layout.witness c).vars, W ((S.layout.witness c).offset + y) =
            witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y) →
          Relation (S.argParams U.schedule.depths) (S.honestClaims U Ws) W ∧
            S.Checks U (S.honestClaims U Ws)) ∧
        (S.layout = slotLayout →
          Relation (S.argParams U.schedule.depths) (S.honestClaims U Ws)
              (slotTable (fun j => RqC.toRq (Ws.light j)) fun j => RqC.toRq (Ws.refresh j)) ∧
            S.Checks U (S.honestClaims U Ws))

theorem rSlotCompression_of (children : ℕ) (hK : children + 1 < 2 ^ 32) (few : children ≤ 10)
    {bound : ℕ} (hbound : Params.TwoSlot.limit children Params.TwoSlot.cap = bound)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RSlotCompression children hK bound params seed T := by
  intro circuits B lays words X R
  refine ⟨fun depths c => ⟨?_, fun within => ?_⟩, Fq2.card _ _,
    rSlotSetup_premises children hK params seed circuits B T lays words few,
    fun S prem => ⟨fun st queries => S.sound prem st queries,
      fun Real winsOf queries εAkita akita real => S.real_sound prem winsOf queries εAkita akita real,
      fun O claim accepts => R.compressedAccepts_witnessed accepts,
      fun U Ws final => ⟨fun W fits holds => S.complete U Ws W final fits holds, fun layout => ?_⟩⟩⟩
  · exact limit_eq children _
  · exact hbound ▸ X.slotBound_le within c
  · refine S.complete U Ws _ final (fun c => ?_) fun c y cell => ?_
    · rw [layout]
      fin_cases c <;> exact le_rfl
    · rw [layout] at cell ⊢
      have held := slotTable_holds
        (fun kind j => RqC.toRq (Ws.get kind j) : CircuitKind → Fin (2 ^ 20) → NegaQ Q (2 ^ 6))
        c y cell
      exact held

/-- **The compressed slot check of variant R with 9 children**: each slot's table bound is at
most `9472`, and the argument's error is at most `2^−121`. -/
def V1RSlotCompression : Prop :=
  AtDeployed (RSlotCompression 9 nine_children 9472)

theorem v1RSlotCompression : V1RSlotCompression := fun _ _ =>
  rSlotCompression_of 9 nine_children (by norm_num) (by decide) _ _ _

/-- **The compressed slot check of variant R with 10 children**: each slot's table bound is at
most `9600`, and the argument's error is at most `2^−121`. -/
def V1RSlotCompressionTen : Prop :=
  AtDeployed (RSlotCompression 10 ten_children 9600)

theorem v1RSlotCompressionTen : V1RSlotCompressionTen := fun _ _ =>
  rSlotCompression_of 10 ten_children le_rfl (by decide) _ _ _

end ProtogaLattice.Tests.TwoSlotRSlotCompression

#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.slotLayout_wellFormed
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.slotTable_holds
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.rSlotWitnessElems
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.rSlotSetup_premises
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.rSlotCompression_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.v1RSlotCompression
#audit_axioms ProtogaLattice.Tests.TwoSlotRSlotCompression.v1RSlotCompressionTen
#audit_axioms ProtogaLattice.Exec.Compress.Lane.error_le_shapes
#audit_axioms ProtogaLattice.Exec.Compress.Lane.slot_error
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.slotAt_claimOf
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.claimOf_slotAt
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.limit_le_cap
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.limit_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.limit_by_depth
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.finalCheck_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.limit_le_ten
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.slotBound_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.get_witnessesOf
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.clear_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.game_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.sound_forged
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.SlotCompression.premises_of_shapes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_of_witnessed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.rAccepts_of_clear
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.compressedAccepts_witnessed
