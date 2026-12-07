import ProtogaLattice.Implementation.Circuits.Gadgets.KaratsubaFill
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactFPrime
import ProtogaLattice.Proofs.FPrime.V1

/-!
# Input slots and CCS geometry for the compact fold verifier
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open IVC
open ProtogaLattice.Exec.CompactLane (Compact project)
open ProtogaLattice.Exec.IVC.CompactLane (compactTypes compactScheme compactStateHash)
local notation "Q" => Params.v1Modulus

def accSlot (r κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) :
    Slot (Compact (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)
      (Compact (RLin Q 64) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t 64) :=
  ((rSlot.vec κ).pair (((eSlot r).vec (ℓ₀ + ℓ₁)).pair (((eSlot r).vec ℓ₂).pair ((eSlot r).pair
    ((((eSlot r).vec 64).vec s).pair ((rSlot.vec t).pair (rSlot.pair rSlot))))))).map
    (fun a => ⟨a.1, a.2.1, a.2.2.1, a.2.2.2.1, a.2.2.2.2.1, a.2.2.2.2.2.1,
      a.2.2.2.2.2.2.1, a.2.2.2.2.2.2.2⟩)
    (fun a => (a.cm, a.r, a.lam, a.μ0, a.K, a.β, a.c0, a.u)) (fun _ => rfl)
    (fun a => ⟨a.1, a.2.1, a.2.2.1, a.2.2.2.1, a.2.2.2.2.1, a.2.2.2.2.2.1,
      a.2.2.2.2.2.2.1, a.2.2.2.2.2.2.2⟩)
    (fun b env => evalCompact r b env) (fun _ _ => rfl) DependsBelow
    (fun _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, fun _ => RLin.dependsBelow_zero _,
      h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2⟩)
    (fun _ _ _ h hm => LaneAccDepends.mono h hm)

variable {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)] (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
def inputSlot :=
  (linSlot.vec X.dk.cs.w).pair ((linSlot.vec X.dk.cs.w).pair ((linSlot.vec 4).pair (linSlot.pair
    ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair
    ((accSlot r κ ℓ₀ ℓ₁ s ℓ₂ t).pair ((rSlot.vec κ).pair
    ((linSlot.vec (X.dk.cs.w + X.dk.cs.w)).pair
    (proofSlot r ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree)
      (s + 2) t))))))))))

/-- The input forms: the slot's forms from column `0`. -/
def inputForms : Input X :=
  let b := (inputSlot X).forms 0
  ⟨b.2.2.1, b.2.2.2.1, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2, b.1, b.2.1⟩

/-- An input, `z_{i+1}` and the public states as the slot's values, with `i` as an element. The
input's witness has no column of `F'`'s. -/
def inputVals (inp : Protocols.IVC.Input (compactTypes X)) (zNext : Fin X.zw → Fin Q)
    (sIn sOut : Fin X.dk.cs.w → Fin Q) :=
  (sIn, sOut, inp.key, Fin.ofNat Q inp.iteration, inp.z0, inp.zi, zNext, inp.running, inp.fresh.1,
    inp.fresh.2, inp.proof)

omit [Fact (NonSquare Q r)] in
/-- An assignment that holds an input's coordinates on the first columns, with `i < q`, reads back
as the input with its own witness, `z_{i+1}` and the public states. -/
theorem inputForms_eval (inp : Protocols.IVC.Input (compactTypes X)) (zNext : Fin X.zw → Fin Q)
    (sIn sOut : Fin X.dk.cs.w → Fin Q) (env : Env Q)
    (h : ∀ j < (inputSlot X).width,
      env j = (inputSlot X).coord (inputVals X inp zNext sIn sOut) j)
    (hi : inp.iteration < Q) :
    evalInput X (inputForms X) env inp.witness = inp ∧
      (fun j => ((inputForms X).zNext j).eval env) = zNext ∧
      (fun j => ((inputForms X).sIn j).eval env) = sIn ∧
      (fun j => ((inputForms X).sOut j).eval env) = sOut := by
  have hv := (inputSlot X).eval_forms (inputVals X inp zNext sIn sOut) 0 env fun j hj => by
    rw [zero_add]
    exact h j hj
  refine ⟨?_, congrArg (·.2.2.2.2.2.2.1) hv, congrArg Prod.fst hv, congrArg (·.2.1) hv⟩
  have hit : ((inputForms X).iter.eval env).val = inp.iteration := by
    rw [show (inputForms X).iter.eval env = Fin.ofNat Q inp.iteration from
      congrArg (·.2.2.2.1) hv, Fin.val_ofNat, Nat.mod_eq_of_lt hi]
  obtain ⟨key, it, z0, zi, U, ⟨cm, xu⟩, ω, π⟩ := inp
  simp only [evalInput, Protocols.IVC.Input.mk.injEq, Prod.mk.injEq]
  exact ⟨congrArg (·.2.2.1) hv, hit, congrArg (·.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.1) hv,
    ⟨congrArg (·.2.2.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.2.2.1) hv⟩, trivial,
    congrArg (·.2.2.2.2.2.2.2.2.2.2) hv⟩


section V2

variable {ℓz : ℕ} (X : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1) (h8 : 4 + 4 < 2 ^ ℓz)

attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

def slotOn :=
  slotFC (laneFprimeShape X h8) fprime_hN Nat.zero_lt_one 6 v1_hk (inputForms (laneFprimeShape X h8))

def slotOps := (slotOn X h8).main.ops (inputSlot (laneFprimeShape X h8)).width

def encodedSlotOps := KaratsubaBasis.encodedOps (inputSlot (laneFprimeShape X h8)).width 2 (slotOps X h8)

def rowsOf : List (Row Q) := rows (encodedSlotOps X h8)

def basisChange (T : (Fin 3 → Fin Q) → Fin 3 → Fin Q) :=
  KaratsubaBasis.change (KaratsubaBasis.checked (inputSlot (laneFprimeShape X h8)).width (slotOps X h8)) T

abbrev decodeSlot := basisChange X h8 (KaratsubaBasis.backward 2)
abbrev encodeSlot := basisChange X h8 (KaratsubaBasis.forward 2)

def slotEnd : ℕ := (slotOn X h8).main.next (inputSlot (laneFprimeShape X h8)).width

theorem slotEnd_encoded :
    (inputSlot (laneFprimeShape X h8)).width + width (encodedSlotOps X h8) = slotEnd X h8 := by
  rw [slotEnd, (slotOn X h8).next_eq, encodedSlotOps, KaratsubaBasis.encodedOps,
    KaratsubaBasis.rewriteWidth]
  rfl

def assembledCCS : FqCCS Q (2^25) (2^ℓz) 4 :=
  linkedCCS (2^25) 4 (assemble (rowsOf X h8) (laneZiColumn X) (slotEnd X h8) X.app) (2^ℓz)

def assembled : LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  X.withCCS X.dk.seed (assembledCCS X h8) h8

def firstColumn : ℕ := 91772
def firstRow : ℕ := 88127

/-- The compact package binds its span layout to the columns of its versioned circuit. -/
def base (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    LaneIVC Q 2 64 64 17 6 19 ℓz 4 3 1 :=
  { v1LaneBase h8 seed B spans with
    lay := spanLayoutC ℓz (2^19) 64 41 firstColumn spans
    layWords := spanWords firstColumn spans }

open FormalCircuit

set_option maxHeartbeats 2000000

theorem hashSizes {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t r : ℕ}
    (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [NeZero N] (inp : Input X)
    (zf : Lin Q) (dig : List (Lin Q)) (hdig : dig.length = 4)
    (a : Compact (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    let d := 150 * RoK.Duplex.hashCalls 12 (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4
    (hashesFC X inp zf dig a).Sized
      (stateHashSize X.zw X.dk.cs.w + ((d + 4) + stateHashSize X.zw X.dk.cs.w))
      (stateHashSize X.zw X.dk.cs.w + ((d + 4) + (stateHashSize X.zw X.dk.cs.w + (X.zw + 3*X.dk.cs.w)))) := by
  dsimp only
  have hsh : ∀ (i : Lin Q) (z : Fin X.zw → Lin Q) (d : List (Lin Q)), d.length = 4 →
      (hashFC (rootForms (IVC.CompactLane.compactStateTag X)) (stateForms inp.key i inp.z0 z d) X.dk.cs.w).Sized
        (stateHashSize X.zw X.dk.cs.w) (stateHashSize X.zw X.dk.cs.w) :=
    fun i z d hd => (hashFC_sized _ _ _).congr (by rw [stateForms_length, hd]; rfl)
      (by rw [stateForms_length, hd]; rfl)
  unfold hashesFC
  refine (hsh _ _ _ hdig).andThen fun _ => ?_
  have hs : (selectedDigest X (Lin.ofConst 1 - zf) a).Sized
      ((150 * RoK.Duplex.hashCalls 12 (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4) + 4)
      ((150 * RoK.Duplex.hashCalls 12 (compactLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4) + 4) := by
    unfold selectedDigest
    refine (compactDigest_sized _ _).andThen fun _ => ?_
    exact (forFC_sized _ _ fun _ => selectCircuit_sized _ _ _).mapOut _
  refine hs.andThen fun n => ?_
  refine ((hsh _ _ _ (by simp only [selectedDigest, andThen_output, mapOut_output, List.length_ofFn])).andThen
    (w₂ := X.zw * 0 + (X.dk.cs.w * 0 + (X.dk.cs.w * 0 + X.dk.cs.w * 0)))
    (k₂ := X.zw * 1 + (X.dk.cs.w * 1 + (X.dk.cs.w * 1 + X.dk.cs.w * 1))) fun _ => ?_).congr
    (by ring) (by ring)
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ => ?_
  refine (forFC_sized _ _ fun _ => eqCircuit_sized _ _).andThen fun _ => ?_
  exact (forFC_sized _ _ fun _ => eqCircuit_sized _ _).mapOut _

set_option maxRecDepth 100000 in
theorem slotOn_sized (hb : X.b = 2) (hzw : X.zw = 4) :
    (slotOn X h8).Sized 88048 88119 := by
  let S := laneFprimeShape X h8
  let inp := inputForms S
  have hcs : S.dk.cs = linkedCCS (2^25) 4 [] (2^ℓz) := rfl
  have hb' : S.b = 2 := hb
  have hzw' : S.zw = 4 := hzw
  have hpub : (∑ l : Fin 4, lanePubSize 6 19 ((S.dk.cs.mats l).filter fun c => S.dk.cs.isPub c.col)) = 73 := by
    rw [hcs]; exact lanePubSize_linked_v1 h8
  change (slotFC S fprime_hN Nat.zero_lt_one 6 v1_hk inp).Sized _ _
  unfold slotFC
  refine (iterGuardFC_sized 6 v1_hk _).andThen (w₂ := 88039) (k₂ := 88109) fun _ => ?_
  have hf (zf : Lin Q) : (foldFC S fprime_hN Nat.zero_lt_one inp zf).Sized 64185 64239 := by
    unfold foldFC
    refine (compactDigest_v1_sized _ _).andThen (w₂ := 40935) (k₂ := 40989) fun n => ?_
    have hv := laneVerifierFC_sized .seventhPower (r := 2) S.idx S.bits S.params S.b S.dk.cs fprime_hN
      (by decide) (by decide) (Lin.ofConst 1 - zf) (statement S inp) ((compactDigestFC S.params inp.U).main.output n) (hashFC_length _ _ _ n) inp.π
    refine (hv.congr (w' := 40808) (k' := 40862) ?_ ?_).andThen (w₂ := 127) (k₂ := 127) fun _ => ?_
    · rw [hpub, hcs, hb']
      change laneVerifierCols .seventhPower 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 = 40808
      rw [laneVerifierCols, laneStepCalls_v1]; decide +kernel
    · rw [hpub, hcs, hb']
      change laneVerifierRows .seventhPower 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 = 40862
      rw [laneVerifierRows, laneStepCalls_v1]; decide +kernel
    · exact (projectFC_sized _ _ _).mapOut _
  refine (hf _).andThen (w₂ := 23854) (k₂ := 23870) fun n => ?_
  refine (hashSizes S inp _ _ ?_ _).congr ?_ ?_
  · unfold foldFC
    simp only [andThen_output, mapOut_output]
    exact hashFC_length _ _ _ n
  · rw [hcs, hzw']; rfl
  · rw [hcs, hzw']; rfl

set_option maxRecDepth 100000 in
theorem inputWidth (hb : X.b = 2) (hzw : X.zw = 4) :
    (inputSlot (laneFprimeShape X h8)).width = 3715 := by
  have hw : (laneFprimeShape X h8).dk.cs.w = 4 := rfl
  have hz : (laneFprimeShape X h8).zw = 4 := hzw
  have hdeg : (laneFprimeShape X h8).dk.cs.degree = 7 := rfl
  have hb' : (laneFprimeShape X h8).b = 2 := hb
  simp only [inputSlot, accSlot, proofSlot, Slot.pair, Slot.vec, Slot.map, linSlot,
    rSlot, eSlot, hw, hz, hb', hdeg]
  decide

theorem firstColumn_eq (hb : X.b = 2) (hzw : X.zw = 4) :
    1 + 4 + 4 + slotEnd X h8 = firstColumn := by
  rw [slotEnd, (slotOn_sized X h8 hb hzw).next, inputWidth X h8 hb hzw, firstColumn]

theorem firstRow_eq (hb : X.b = 2) (hzw : X.zw = 4) :
    8 + (rowsOf X h8).length = firstRow := by
  rw [rowsOf, encodedSlotOps, KaratsubaBasis.encodedOps, KaratsubaBasis.rewriteRows, List.length_map, slotOps, (slotOn_sized X h8 hb hzw).rows, firstRow]

end V2
end ProtogaLattice.Exec.Circuit.CompactLane
