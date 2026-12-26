import ProtogaLattice.Proofs.FPrime.TwoSlot.Size
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSound

/-!
# The size of the step circuits of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Exact
column and row counts of `rStepFC` as closed forms, over a fold verifier and an update of the
side state of given sizes, and the counts of the light and the refresh update.

* `digestSize`, `rSlotsHashSize`, `rSideWidth`, `rSideHeight`, `rStepWidth`, `rStepHeight`: the
  closed forms.
* `digestFC_sized`, `chainFC_sized`, `rStateHashFC_sized`, `rHashCoreFC_sized`, `wfFC_sized`,
  `rSideFC_sized`, `rStepFC_sized`: the circuits have them.
* `lightMidFC_sized`: the light update has no column and no row.
* `refreshCoreFC_sized`: the size of the refresh update without a check, over the rows that
  come last.
* `refreshMidWidth`, `refreshMidHeight`, `refreshMidFC_sized`: **the refresh update's size**: the
  chain digest of the certificate's public inputs, three more digests, nine checks and the
  compiled verifier.
* `certRaw_width`: **the certificate's input columns**, which the verifier's count leaves out.
* `rStepWidth_sub`, `rStepHeight_sub`, `rStepWidth_mid`, `rStepHeight_mid`: what variant R adds
  to the two-slot step circuit, and what the update adds.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation
open FormalCircuit

local notation "Q" => Params.v1Modulus

/-- The columns, and the rows, of a hash of `n` elements to 4. -/
def digestSize (n : ℕ) : ℕ :=
  150 * RoK.Duplex.hashCalls 12 n 4

/-- The columns, and the rows, of a state hash of variant R: `slotsHashSize` with the side
state's 26 elements. -/
def rSlotsHashSize (zw w : ℕ) : ℕ :=
  10 + 150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + zw + zw + 4 + 4 + 3 + 26) w

/-- The side state's columns for a public input of `n` elements and an update of `mw` columns. -/
def rSideWidth (n mw : ℕ) : ℕ :=
  13 + digestSize (1 + 4 + n) + mw + 52

/-- The side state's rows for a public input of `n` elements and an update of `mk` rows. -/
def rSideHeight (n mk : ℕ) : ℕ :=
  10 + 13 + digestSize (1 + 4 + n) + mk + 52

/-- The columns of variant R's step circuit: `stepWidth` with the side state's and the larger
state hashes. -/
def rStepWidth (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw mw : ℕ) : ℕ :=
  (3 + gw) +
    ((4 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
      (fw + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)))) +
    (rSideWidth (w + w) mw +
      (rSlotsHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (6 + rSlotsHashSize zw w)))))

/-- The rows of variant R's step circuit. -/
def rStepHeight (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk mk : ℕ) : ℕ :=
  (4 + gk) +
    ((4 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
      (fk + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t)))) +
    (rSideHeight (w + w) mk +
      (rSlotsHashSize zw w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (6 + rSlotsHashSize zw w)) +
        (zw + 3 * w))))

theorem digestFC_sized (tag : Fin Q × Fin Q) (xs : List (Lin Q)) {n : ℕ} (h : xs.length = n) :
    (digestFC tag xs).Sized (digestSize n) (digestSize n) := by
  subst h
  exact (hashFC_sized _ _ _).mapOut _

theorem chainFC_sized (tag : Fin Q × Fin Q) {n : ℕ} : ∀ (xs : List (List (Lin Q)))
    (d : Fin 4 → Lin Q), (∀ x ∈ xs, x.length = n) →
      (chainFC tag d xs).Sized (xs.length * digestSize (1 + 4 + n))
        (xs.length * digestSize (1 + 4 + n))
  | [], d, _ => by
    rw [chainFC]
    exact (pureFC_sized d).congr (by simp) (by simp)
  | x :: xs, d, h => by
    rw [chainFC]
    refine ((digestFC_sized tag _ (n := 1 + 4 + n) ?_).andThen fun _ =>
      chainFC_sized tag xs _ fun y hy => h y (List.mem_cons_of_mem _ hy)).congr ?_ ?_
    · rw [List.length_cons, List.length_append, List.length_ofFn, h x List.mem_cons_self]
      omega
    · rw [List.length_cons]
      ring
    · rw [List.length_cons]
      ring

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem rStateHashFC_sized (tag : Fin Q × Fin Q) (keys : Slots (Fin 4 → Lin Q)) (i : Lin Q)
    (z0 z : Fin X.zw → Lin Q) (p d d' : Lin Q) (dig dig' : Fin 4 → Lin Q) (prev : Lin Q)
    (side : List (Lin Q)) (hs : side.length = 26) :
    (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).Sized (rSlotsHashSize X.zw X.w)
      (rSlotsHashSize X.zw X.w) := by
  have h : (rStateHashFC X tag keys i z0 z p d d' dig dig' prev side).Sized
      (4 * 1 + (4 * 1 + (1 + (1 +
        150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 + 26) X.w))))
      (4 * 1 + (4 * 1 + (1 + (1 +
        150 * RoK.Duplex.hashCalls 12 (4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 + 26) X.w)))) := by
    unfold rStateHashFC
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
    refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
    exact (hashFC_sized _ _ _).congr (by rw [List.length_append, stateForms_length, hs])
      (by rw [List.length_append, stateForms_length, hs])
  exact h.congr (by rw [rSlotsHashSize]; ring) (by rw [rSlotsHashSize]; ring)

variable {X} {kind : CircuitKind} (G : FoldGadget X kind)

theorem rHashCoreFC_sized (tag : Fin Q × Fin Q) (inp : In G) (zf : Lin Q)
    (dig dig' : List (Lin Q)) (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (side side' : List (Lin Q)) (hs : side.length = 26) (hs' : side'.length = 26) :
    (rHashCoreFC X G tag inp zf dig dig' U' side side').Sized
      (rSlotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + rSlotsHashSize X.zw X.w)))))
      (rSlotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
        (4 * 1 + (1 + (1 + rSlotsHashSize X.zw X.w))))) := by
  unfold rHashCoreFC
  refine (rStateHashFC_sized X _ _ _ _ _ _ _ _ _ _ _ _ hs).andThen fun _ => ?_
  refine (laneAccDigestFC_sized' X.params U').andThen fun _ => ?_
  refine (pickFC_sized _ _ _).andThen fun _ => ?_
  refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
  refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
  exact (rStateHashFC_sized X _ _ _ _ _ _ _ _ _ _ _ _ hs').mapOut _

omit [Fact (NonSquare Q r)] in
theorem wfFC_sized (v : Fin 13 → Lin Q) : (wfFC v).Sized (0 + 4 * 0) (1 + 4 * 1) := by
  unfold wfFC
  refine (bitCircuit_sized _).andThen fun _ => ?_
  exact (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).mapOut _

omit [Fact (NonSquare Q r)] in
/-- The side state's rows over an update of `mw` columns and `mk` rows. -/
theorem rSideFC_sized {n mw mk : ℕ} (T : RConsts) (M : SideGadget)
    (hm : ∀ F p e sel pa, (M.fc F p e sel pa).Sized mw mk) (p e : Lin Q) (xu : Fin n → Lin Q)
    (sL sR : Fin 13 → Lin Q) (F : M.Form) :
    (rSideFC T M p e xu sL sR F).Sized (rSideWidth n mw) (rSideHeight n mk) := by
  have h : (rSideFC T M p e xu sL sR F).Sized
      (0 + 4 * 0 + (0 + 4 * 0 + (13 * 1 + (digestSize (1 + 4 + n) + (mw + (13 * 1 + (13 * 1 +
        (13 * 1 + 13 * 1))))))))
      (1 + 4 * 1 + (1 + 4 * 1 + (13 * 1 + (digestSize (1 + 4 + n) + (mk + (13 * 1 + (13 * 1 +
        (13 * 1 + 13 * 1)))))))) := by
    unfold rSideFC
    refine (wfFC_sized _).andThen fun _ => ?_
    refine (wfFC_sized _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (digestFC_sized _ _ (by
      rw [List.length_cons, List.length_append, List.length_ofFn, List.length_ofFn]
      omega)).andThen fun _ => ?_
    refine (hm _ _ _ _ _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    refine (pickFC_sized _ _ _).andThen fun _ => ?_
    exact (pickFC_sized _ _ _).mapOut _
  exact h.congr (by rw [rSideWidth]; ring) (by rw [rSideHeight]; ring)

/-- **The size of variant R's step circuit** over a fold verifier whose guard takes `gw` columns
and `gk` rows and whose circuit, on a digest of 4 forms, takes `fw` and `fk`, and an update of
the side state that takes `mw` and `mk`. -/
theorem rStepFC_sized {gw gk fw fk mw mk : ℕ} (hg : ∀ e d, (G.guard e d).Sized gw gk)
    (hf : ∀ e x dig π, dig.length = 4 → (G.fc e x dig π).Sized fw fk) (T : RConsts)
    (M : SideGadget) (hm : ∀ F p e sel pa, (M.fc F p e sel pa).Sized mw mk) (inp : In G)
    (sL sR : Fin 13 → Lin Q) (F : M.Form) :
    (rStepFC X G T M inp sL sR F).Sized (rStepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w gw fw mw)
      (rStepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.w gk fk mk) := by
  have h : (rStepFC X G T M inp sL sR F).Sized
      (2 + (1 + (0 + gw)) +
        (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (fw + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) +
        (rSideWidth (X.w + X.w) mw +
          (rSlotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
            (4 * 1 + (1 + (1 + rSlotsHashSize X.zw X.w)))) +
            (X.zw * 0 + (X.w * 0 + (X.w * 0 + X.w * 0)))))))
      (2 + (1 + (1 + gk)) +
        (4 * 1 + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
          (fk + laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t))) +
        (rSideHeight (X.w + X.w) mk +
          (rSlotsHashSize X.zw X.w + (laneDigestSize N κ ℓ₀ ℓ₁ s ℓ₂ t +
            (4 * 1 + (1 + (1 + rSlotsHashSize X.zw X.w)))) +
            (X.zw * 1 + (X.w * 1 + (X.w * 1 + X.w * 1))))))) := by
    unfold rStepFC
    refine (guardsFC_sized G hg inp).andThen fun _ => ?_
    refine (foldFC_sized G hf inp _).andThen fun _ => ?_
    refine (rSideFC_sized T M hm _ _ _ _ _ _).andThen fun _ => ?_
    refine (rHashCoreFC_sized G _ inp _ _ _ _ _ _ (length_sideElems _ _)
      (length_sideElems _ _)).andThen fun _ => ?_
    exact (checksFC_sized G inp _ _ _).mapOut _
  exact h.congr (by rw [rStepWidth]; ring) (by rw [rStepHeight]; ring)

omit [NeZero N] in
/-- **What variant R adds to the two-slot step circuit's columns**: the side state's, and the
growth of the two state hashes. -/
theorem rStepWidth_sub (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw mw : ℕ) :
    rStepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw mw + 2 * slotsHashSize zw w =
      stepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw + rSideWidth (w + w) mw + 2 * rSlotsHashSize zw w := by
  rw [rStepWidth, stepWidth]
  ring

omit [NeZero N] in
/-- What variant R adds to the two-slot step circuit's rows. -/
theorem rStepHeight_sub (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk mk : ℕ) :
    rStepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk mk + 2 * slotsHashSize zw w =
      stepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk + rSideHeight (w + w) mk +
        2 * rSlotsHashSize zw w := by
  rw [rStepHeight, stepHeight]
  ring

omit [NeZero N] in
/-- The update's columns add to the step circuit's with an update of no column. -/
theorem rStepWidth_mid (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw mw : ℕ) :
    rStepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw mw = rStepWidth N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gw fw 0 + mw := by
  rw [rStepWidth, rStepWidth, rSideWidth, rSideWidth]
  ring

omit [NeZero N] in
/-- The update's rows add to the step circuit's with an update of no row. -/
theorem rStepHeight_mid (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk mk : ℕ) :
    rStepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk mk =
      rStepHeight N κ ℓ₀ ℓ₁ s ℓ₂ t zw w gk fk 0 + mk := by
  rw [rStepHeight, rStepHeight, rSideHeight, rSideHeight]
  ring

omit [Fact (NonSquare Q r)] in
/-- The light update has no column and no row. -/
theorem lightMidFC_sized (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    (lightMidFC sel pa).Sized 0 0 :=
  pureFC_sized _

section Refresh

attribute [local instance] fact_five_lt_v1

variable [Fact (TowerNonSquare Q r)] {m' κ' k' ν lam l₂ sp tq ρ : ℕ}
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m' κ' k' ν lam l₂ sp tq ρ)

/-- The refresh update's columns: the chain digest of the certificate's public inputs, the
digests of two accumulators, the export digest, one selection and the compiled verifier. -/
def refreshMidWidth : ℕ :=
  Z.fresh.width * digestSize (1 + 4 + κ') +
    2 * digestSize (Z.acc.digest + (ν + 1 + m' + κ' + 1) * 4) + digestSize 18 + 1 +
    accVerifierColumns Z

/-- The refresh update's rows: its columns', and 8 for its two checks. -/
def refreshMidHeight : ℕ :=
  Z.fresh.width * digestSize (1 + 4 + κ') +
    2 * digestSize (Z.acc.digest + (ν + 1 + m' + κ' + 1) * 4) + digestSize 18 + 9 +
    accVerifierRows Z

variable {Z}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
theorem accInst_length {d m' κ' ν : ℕ} (a : AccInstForms d m' κ' ν) :
    (List.ofFn a.root ++ a.claim.enc).length = d + (ν + 1 + m' + κ' + 1) * 4 := by
  rw [List.length_append, List.length_ofFn, AccClaimForms.length_enc]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The size of the refresh update without a check**, over rows `V` of `vw` columns and `vk`
rows: the chain digest of `w` public inputs, the digests of two accumulators, the export digest
and one selection, with 8 more rows for its two checks. -/
theorem refreshCoreFC_sized {w κ' d m' ν vw vk : ℕ} (T : RConsts) (xs : Fin w → Fin κ' → Lin Q)
    (old new : AccInstForms d m' κ' ν) {V : FormalCircuit Q Unit} (hV : V.Sized vw vk)
    (p e : Lin Q) (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    (refreshCoreFC T xs old new V p e sel pa).Sized
      (w * digestSize (1 + 4 + κ') + 2 * digestSize (d + (ν + 1 + m' + κ' + 1) * 4) +
        digestSize 18 + 1 + vw)
      (w * digestSize (1 + 4 + κ') + 2 * digestSize (d + (ν + 1 + m' + κ' + 1) * 4) +
        digestSize 18 + 9 + vk) := by
  have h : (refreshCoreFC T xs old new V p e sel pa).Sized
      (((List.ofFn xs).map List.ofFn).length * digestSize (1 + 4 + κ') +
        (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) +
        (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) + (digestSize 18 +
        (4 * 0 + (1 + (4 * 0 + vw)))))))
      (((List.ofFn xs).map List.ofFn).length * digestSize (1 + 4 + κ') +
        (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) +
        (digestSize (d + (ν + 1 + m' + κ' + 1) * 4) + (digestSize 18 +
        (4 * 1 + (1 + (4 * 1 + vk))))))) := by
    unfold refreshCoreFC
    refine (chainFC_sized _ _ _ fun x hx => by
      obtain ⟨y, -, rfl⟩ := List.mem_map.mp hx
      exact List.length_ofFn).andThen fun _ => ?_
    refine (digestFC_sized _ _ (accInst_length _)).andThen fun _ => ?_
    refine (digestFC_sized _ _ (accInst_length _)).andThen fun _ => ?_
    refine (digestFC_sized _ _ (by
      simp only [List.length_cons, List.length_append, List.length_ofFn])).andThen fun _ => ?_
    refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
    refine (selectCircuit_sized _ _ _).andThen fun _ => ?_
    refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
    exact hV.mapOut _
  refine h.congr ?_ ?_
  · rw [List.length_map, List.length_ofFn]
    ring
  · rw [List.length_map, List.length_ofFn]
    ring

/-- **The refresh update's size.** -/
theorem refreshMidFC_sized (T : RConsts) (A : AccArities Z) (η₀ : Fq4 Q r) (hold : 0 < l₂)
    (hwd : Z.acc.width = 4) (hmid : 0 < Z.midSize) (I : AccVerifierIn Z) (p e : Lin Q)
    (sel : Fin 13 → Lin Q) (pa : Fin 4 → Lin Q) :
    (refreshMidFC T A η₀ hold I p e sel pa).Sized (refreshMidWidth Z) (refreshMidHeight Z) :=
  refreshCoreFC_sized T I.xs (I.olds ⟨0, hold⟩) I.new (accVerifierFC_sized (kindCap Z.tag p) A η₀ I hwd hmid) p e
    sel pa

variable (Z) in
/-- **The certificate's input columns**: the statement, the new accumulator and the proof, which
`accVerifierColumns` leaves out. -/
theorem certRaw_width :
    (certRaw Z).width = Z.fresh.width * κ' + (Z.fresh.digest +
      (l₂ * (Z.acc.digest + (ν + 1 + m' + κ' + 1) * 4) +
      ((Z.acc.digest + (ν + 1 + m' + κ' + 1) * 4) +
      (Z.fresh.width * 4 + (lam * ((Z.step.roundDegree + 1) * 4) + (4 + (ν * (3 * 4) +
      (tq * Z.fresh.width + (tq * (Z.freshHeight * (Z.fresh.arity * Z.fresh.digest)) +
      (tq * (l₂ * Z.acc.width) +
        tq * (l₂ * (Z.accHeight * (Z.acc.arity * Z.acc.digest))))))))))))) := by
  simp only [certRaw, instRaw, claimRaw, kRaw, Slot.pair, Slot.vec, linSlot]
  ring

end Refresh

end ProtogaLattice.Exec.Circuit.TwoSlotStep
