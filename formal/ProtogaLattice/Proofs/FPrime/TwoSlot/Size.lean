import ProtogaLattice.Implementation.FPrime.TwoSlot.Layout
import ProtogaLattice.Proofs.FPrime.Size

/-!
# The two-slot step circuit: its size

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-030-hybrid-encoding.md`, section 6, as the one-slot `Proofs.FPrime.Size`. The
step circuit's columns and rows are a function of its dimensions and of its fold verifier's guard
and circuit (`stepWidth`, `stepHeight`).

* `slotsHashSize`: a two-slot state hash, 10 selections and `150` per call of the hash of its 28
  elements with two states.
* `guardsFC_sized`, `foldFC_sized`, `hashCoreFC_sized`, `checksFC_sized`, `hashesFC_sized`: the
  step circuit's stages over a fold verifier whose guard and circuit have a size.
* `stepFC_sized`: the step circuit over such a verifier.
* `lightGuard_sized`, `lightGadget_fc_sized`, `stepLight_sized`: the light fold verifier's guard
  and circuit, and the light step circuit.
* `stepLight_v1_sized`: at v1 (`κ = 17`, `ℓ₀ = 6`, `ℓ₁ = 19`, `ℓ₂ = 3`, `t = 1`, `b = 2`, a state
  of 4, a cap of `2^6`) the light step circuit takes 118,864 columns and 118,936 rows for every
  `ℓz`, against the one-slot `F'`'s 93,783 and 93,854 (`laneFPrime_v1_sized`): 25,081 columns
  and 25,082 rows more, for the other slot's digest of 165 calls, a third call in each state
  hash, 30 selections, `i + 1 ≠ 0` and the row of the bit.
* `stepInSlot_light_v1`, `stepRows_light_v1`, `stepEnd_light_v1`: at v1 the light step circuit's
  inputs take 5,828 columns, it has 118,936 rows, and its columns end at 124,692.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open FormalCircuit

local notation "Q" => Params.v1Modulus

/-! ## Sizes as functions of the dimensions -/

/-- A two-slot state hash: 10 selections that put the digests and the depths in the order light,
refresh, and `150` per call of the hash of both keys, `i`, `z_0`, `z`, both digests, the kind and
both depths. -/
def slotsHashSize (zw w : ℕ) : ℕ :=
  10 + 150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + zw + zw + 4 + 4 + 3) w

/-- The step circuit's columns, from its dimensions, the state width `zw`, the public state's
width `w`, and the columns `gw` of the fold verifier's guard and `fw` of its circuit: the guards',
the fold's and the state hashes'. -/
def stepWidth (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw : ℕ) : ℕ :=
  (3 + gw) +
    ((4 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
      (fw + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)))) +
    (slotsHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (6 + slotsHashSize zw w))))

/-- The step circuit's rows, with the rows `gk` of the fold verifier's guard and `fk` of its
circuit. -/
def stepHeight (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk : ℕ) : ℕ :=
  (4 + gk) +
    ((4 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
      (fk + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)))) +
    (slotsHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (6 + slotsHashSize zw w)) +
      (zw + 3 * w)))

/-! ## The step circuit's stages -/

theorem pickFC_sized {n : ℕ} (p : Lin Q) (x y : Fin n → Lin Q) :
    (pickFC p x y).Sized (n * 1) (n * 1) :=
  forFC_sized _ _ fun _ => selectCircuit_sized _ _ _

theorem stateForms_length {zw : ℕ} (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q)
    (z0 z : Fin zw → Lin Q) (digs : Slots (Fin 4 → Lin Q)) (prev : Lin Q) (depths : Slots (Lin Q)) :
    (stateForms keys i z0 z digs prev depths).length = 4 + 4 + 1 + zw + zw + 4 + 4 + 3 := by
  simp only [stateForms, List.length_append, List.length_ofFn, List.length_cons, List.length_nil]

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]
  (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- A state hash: the selections of both digests and both depths, and the hash. -/
theorem stateHashFC_sized (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q) (z0 z : Fin X.zw → Lin Q)
    (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q) :
    (stateHashFC X keys i z0 z p d d' dig dig' prev).Sized (slotsHashSize X.zw X.w)
      (slotsHashSize X.zw X.w) := by
  have h : (stateHashFC X keys i z0 z p d d' dig dig' prev).Sized
      (4 * 1 + (4 * 1 + (1 + (1 +
        150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3) X.w))))
      (4 * 1 + (4 * 1 + (1 + (1 +
        150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3) X.w)))) := by
    unfold stateHashFC
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
    refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
    exact (hashFC_sized _ _ _).congr (by rw [stateForms_length]) (by rw [stateForms_length])
  exact h.congr (by rw [slotsHashSize]; ring) (by rw [slotsHashSize]; ring)

variable {X} {kind : CircuitKind} (G : FoldGadget X kind)

/-- The guards: the zero test, `i + 1 ≠ 0`, the bit and the fold verifier's guard. -/
theorem guardsFC_sized {gw gk : ℕ} (hg : ∀ e d, (G.guard e d).Sized gw gk) (inp : In G) :
    (guardsFC X G inp).Sized (2 + (1 + (0 + gw))) (2 + (1 + (1 + gk))) := by
  unfold guardsFC
  refine (isZeroCircuit_sized _).andThen fun _ => ?_
  refine (nonZeroCircuit_sized _).andThen fun _ => ?_
  refine (bitCircuit_sized _).andThen fun _ => ?_
  exact (hg _ _).mapOut _

/-- The fold: the selected key, both slots' digests, the fold verifier and the scaling. -/
theorem foldFC_sized {fw fk : ℕ}
    (hf : ∀ e x dig π, dig.length = 4 → (G.fc e x dig π).Sized fw fk) (inp : In G) (zf : Lin Q) :
    (foldFC X G inp zf).Sized
      (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (fw + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))))
      (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (fk + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)))) := by
  unfold foldFC
  refine (pickFC_sized _ _ _).andThen fun _ => ?_
  refine (laneAccDigestFC_sized' X.params inp.acc).andThen fun n => ?_
  refine (laneAccDigestFC_sized' X.params inp.rest).andThen fun _ => ?_
  refine (hf _ _ _ _ (laneAccDigestFC_length X.params inp.acc n)).andThen fun _ => ?_
  exact (laneAccScaleFC_sized _ _).mapOut _

/-- The two state hashes with the next accumulator's digest, the other slot's digest and the next
depths. -/
theorem hashCoreFC_sized (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (hashCoreFC X G inp zf dig dig' U').Sized
      (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w)))))
      (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w))))) := by
  unfold hashCoreFC
  refine (stateHashFC_sized X _ _ _ _ _ _ _ _ _ _).andThen fun _ => ?_
  refine (laneAccDigestFC_sized' X.params U').andThen fun _ => ?_
  refine (pickFC_sized _ _ _).andThen fun _ => ?_
  refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
  refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
  exact (stateHashFC_sized X _ _ _ _ _ _ _ _ _ _).mapOut _

/-- A row per check of `z_i = z_0`, of `u_i`'s output state and of the public states. -/
theorem checksFC_sized (inp : In G) (zf : Lin Q) (hi xo : List (Lin Q)) :
    (checksFC X G inp zf hi xo).Sized (X.zw * 0 + (X.w * 0 + (X.w * 0 + X.w * 0)))
      (X.zw * 1 + (X.w * 1 + (X.w * 1 + X.w * 1))) := by
  unfold checksFC
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => eqCircuit_sized _ _).andThen fun _ => ?_
  exact (forFC_sized _ _ fun _ => eqCircuit_sized _ _).mapOut _

/-- The state hashes and their checks. -/
theorem hashesFC_sized (inp : In G) (zf : Lin Q) (dig dig' : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (hashesFC X G inp zf dig dig' U').Sized
      (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w)))) +
        (X.zw * 0 + (X.w * 0 + (X.w * 0 + X.w * 0))))
      (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w)))) +
        (X.zw * 1 + (X.w * 1 + (X.w * 1 + X.w * 1)))) := by
  unfold hashesFC
  refine (hashCoreFC_sized G inp zf dig dig' U').andThen fun _ => ?_
  exact (checksFC_sized G inp zf _ _).mapOut _

/-- The step circuit over a fold verifier whose guard takes `gw` columns and `gk` rows and whose
circuit, on a digest of 4 forms, takes `fw` and `fk`: `stepWidth` columns and `stepHeight`
rows. -/
theorem stepFC_sized {gw gk fw fk : ℕ} (hg : ∀ e d, (G.guard e d).Sized gw gk)
    (hf : ∀ e x dig π, dig.length = 4 → (G.fc e x dig π).Sized fw fk) (inp : In G) :
    (stepFC X G inp).Sized (stepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w gw fw)
      (stepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w gk fk) := by
  have h : (stepFC X G inp).Sized
      (2 + (1 + (0 + gw)) +
        (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (fw + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) +
        (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w)))) +
          (X.zw * 0 + (X.w * 0 + (X.w * 0 + X.w * 0))))))
      (2 + (1 + (1 + gk)) +
        (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (fk + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) +
        (slotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (4 * 1 + (1 + (1 + slotsHashSize X.zw X.w)))) +
          (X.zw * 1 + (X.w * 1 + (X.w * 1 + X.w * 1)))))) := by
    unfold stepFC
    refine (guardsFC_sized G hg inp).andThen fun _ => ?_
    refine (foldFC_sized G hf inp _).andThen fun _ => ?_
    exact hashesFC_sized G inp _ _ _ _
  exact h.congr (by rw [stepWidth]; ring) (by rw [stepHeight]; ring)

/-! ## The light fold verifier -/

section Light

attribute [local instance high] neZero_64

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- The light guard: the selection and the range check of `k` bits. -/
theorem lightGuard_sized (k : ℕ) (hk : 2 ^ k + 1 < Q) (e d : Lin Q) :
    (lightGuard k hk e d).Sized (1 + k) (1 + (k + 1)) :=
  (selectCircuit_sized _ _ _).andThen fun _ => rangeCircuit_sized _ _ _

/-- The light fold verifier's circuit on a digest of 4 forms: the one-slot verifier's size on the
light circuit's CCS. -/
theorem lightGadget_fc_sized (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hX : X.sponge = Duplex.v1) (hc : X.circuits.refresh = X.circuits.light)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (k : ℕ) (hk : 2 ^ k + 1 < Q)
    (hcap : X.cap = 2 ^ k) (h1 : 1 ≤ ℓ₀ + ℓ₁) (e : Lin Q)
    (x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w) (dig : List (Lin Q)) (hdig : dig.length = 4)
    (π : (lightGadget X hX hc hℓ hℓ₂ ht k hk hcap).Form) :
    ((lightGadget X hX hc hℓ hℓ₂ ht k hk hcap).fc e x dig π).Sized
      (laneVerifierCols .products 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.w (mergedKh X.b (X.cs .light).degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁
          (((X.cs .light).mats l).filter fun c => (X.cs .light).isPub c.col))
        (3 * ((X.cs .light).terms.map fun T => T.2.length - 1).sum))
      (laneVerifierRows .products 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.w (mergedKh X.b (X.cs .light).degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁
          (((X.cs .light).mats l).filter fun c => (X.cs .light).isPub c.col))
        (3 * ((X.cs .light).terms.map fun T => T.2.length - 1).sum)) :=
  laneVerifierFC_sized .products X.idx X.bits X.params X.b (X.cs .light) fprime_hN h1 ht e x dig
    hdig π

end Light

/-! ## At v1 -/

section V1

attribute [local instance high] neZero_64

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 19 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hk : 2 ^ 6 + 1 < Q) (hcap : X.cap = 2 ^ 6)

/-- On v1's dimensions at `2^19` and `κ = 17`, the light step circuit's size is `stepFC_sized`'s
formula with the light guard's 7 columns and 8 rows and the one-slot verifier's size on the shape
`linkedCCS (2^25) 4 [] (2^ℓz)`: public state `w = 4`, degree 7, 73 for the public cells and 21 for
the terms. -/
theorem stepLight_v1 (hb : X.b = 2) (hzw : X.zw = 4)
    (inp : In (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)) :
    (stepFC (stepShape X h8) (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)
        inp).Sized
      (stepWidth 64 17 6 19 4 3 1 4 4 (1 + 6)
        (laneVerifierCols .products 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21))
      (stepHeight 64 17 6 19 4 3 1 4 4 (1 + (6 + 1))
        (laneVerifierRows .products 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21)) := by
  have hpub : (∑ l : Fin 4, lanePubSize 6 19 ((((stepShape X h8).cs .light).mats l).filter
      fun c => ((stepShape X h8).cs .light).isPub c.col)) = 73 :=
    lanePubSize_linked_v1 (by omega)
  have hb' : (stepShape X h8).b = 2 := hb
  have hzw' : (stepShape X h8).zw = 4 := hzw
  have hw : (stepShape X h8).w = 4 := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  have hterms : 3 * (((stepShape X h8).cs .light).terms.map fun T => T.2.length - 1).sum = 21 :=
    rfl
  have hg : ∀ e d,
      ((stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap).guard e d).Sized
        (1 + 6) (1 + (6 + 1)) :=
    fun e d => lightGuard_sized 6 hk e d
  have hf := fun e x dig π hdig =>
    lightGadget_fc_sized (stepShape X h8) hX rfl (by norm_num) (by norm_num) le_rfl 6 hk hcap
      (by norm_num) e x dig hdig π
  have h := stepFC_sized (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap) hg hf inp
  rw [hpub, hdeg, hterms, hb', hzw', hw] at h
  exact h

set_option maxRecDepth 100000 in
/-- The light step circuit at v1, `2^19` and `κ = 17`, on the shape: 118,864 columns and 118,936
rows, `stepFC_sized`'s formula evaluated there, for every `ℓz`. The one-slot `F'` takes 93,783 and
93,854 (`laneFPrime_v1_sized`). -/
theorem stepLight_v1_sized (hb : X.b = 2) (hzw : X.zw = 4)
    (inp : In (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)) :
    (stepFC (stepShape X h8) (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)
        inp).Sized 118864 118936 := by
  refine (stepLight_v1 X h8 hX hk hcap hb hzw inp).congr ?_ ?_
  · rw [stepWidth, laneVerifierCols, laneStepCalls_v1]
    decide +kernel
  · rw [stepHeight, laneVerifierRows, laneStepCalls_v1]
    decide +kernel

set_option maxRecDepth 100000 in
/-- The light step circuit's inputs at v1 take 5,828 columns: the public states, both keys, `i`,
`z_0`, `z_i` and `z_{i+1}`, 29; the bit and both depths, 3; both accumulators, 1,978 each; the
fresh commitment and public state, 1,096; and the proof, 744. -/
theorem stepInSlot_light_v1 (hb : X.b = 2) (hzw : X.zw = 4) :
    (stepInSlot (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)).width = 5828 := by
  have hb' : (stepShape X h8).b = 2 := hb
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  simp only [stepInSlot, stepLight, lightGadget, laneAccSlot, proofSlot, Slot.pair, Slot.vec,
    Slot.map, linSlot, rSlot, eSlot, hzw, hb', hdeg]
  decide

/-- The light step circuit at v1 has 118,936 rows. -/
theorem stepRows_light_v1 (hb : X.b = 2) (hzw : X.zw = 4) :
    (stepRows (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap)).length =
      118936 :=
  (stepLight_v1_sized X h8 hX hk hcap hb hzw _).rows _

/-- The light step circuit's columns at v1 end at 124,692: its 5,828 inputs, then its own
118,864. -/
theorem stepEnd_light_v1 (hb : X.b = 2) (hzw : X.zw = 4) :
    stepEnd (stepLight X h8 hX (by norm_num) (by norm_num) le_rfl 6 hk hcap) = 124692 := by
  rw [stepEnd, stepOn, (stepLight_v1_sized X h8 hX hk hcap hb hzw _).next,
    stepInSlot_light_v1 X h8 hX hk hcap hb hzw]

end V1

end ProtogaLattice.Exec.Circuit.TwoSlotStep
