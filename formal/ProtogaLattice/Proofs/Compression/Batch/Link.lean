import ProtogaLattice.Proofs.Compression.Batch.Fresh
import ProtogaLattice.Proofs.Compression.Batch.Trace
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge

/-! # Binding a fresh witness to all public inputs of the augmented step -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus
local notation "F" => ZMod Q
local notation "R" => NegaQ Q 64

noncomputable section

variable {l e : ℕ}

def column (L : LaneLayoutC e (2^l) 64) (w : Fin (2^l) → R) (c : ℕ) : F :=
  toZ (circuitEnv (L.decodeLaneC fun j => RqC.ofRq (w j)) c)

theorem column_degree (L : LaneLayoutC e (2^l) 64) (w u : Fin (2^l) → R) (c : ℕ) :
    HasDegree 1 fun b : F => column L (w + b • u) c := by
  unfold column circuitEnv Poseidon2.zAt
  by_cases h : c + (1+4+4) < 2^e
  · let j : Fin (2^e) := ⟨c+(1+4+4),h⟩
    apply (decoding_degree (n := 6) L.span w u ((binEquiv e).symm j)).congr
    intro b
    have eq := L.toZ_decodeLaneC (fun k => RqC.ofRq ((w+b • u) k)) ((binEquiv e).symm j)
    rw [Equiv.apply_symm_apply] at eq
    simp only [RqC.toRq_ofRq] at eq
    rw [dite_eq_left h]
    exact eq.symm
  · simp only [dite_eq_right h]
    exact .const _

variable {r κ p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ 6 l e 4 p t) (h8 : 4 + 4 < 2^e)

local notation "Y" => laneFprimeIVC X h8 6 v1_hk
local notation "Z" => laneFprimeShape X h8
local notation "S" => LaneIVC.scheme Y
local notation "Rel" => LaneIVC.relations Y v1LaneGamma 1 Params.v1.chainMSIS (laneFprimeLayout X h8 6 v1_hk)

variable (H : Trace (laneFprimeIVC X h8 6 v1_hk).types) (i : Fin 64)

def expectedColumn (c : ℕ) : Fin Q :=
  let inp := H.input S i (fun _ => 0)
  let out := H.output S i
  (laneInSlot Z).coord (laneInputVals Z inp out.zNext ((Z).stateHash inp.prior) out.x) c

abbrev Slot := Fin (laneInSlot Z).width

def linkEq (w : Fin (2^l) → R) (c : Slot X h8) : F :=
  column (Y).lay w c.val - toZ (expectedColumn X h8 H i c.val)

theorem link_degree (w u : Fin (2^l) → R) (c : Slot X h8) :
    HasDegree 7 fun b : F => linkEq X h8 H i (w + b • u) c :=
  ((column_degree (Y).lay w u c.val).sub (.const (toZ (expectedColumn X h8 H i c.val)))).mono (by decide : 1 ≤ 7)

theorem link_read (w : Fin (2^l) → R)
    (fresh : (Rel).fresh (H.after i).fresh (fun j => RqC.ofRq (w j)))
    (link : ∀ c, linkEq X h8 H i w c = 0) :
    H.StepOpening S (Rel) i (fun j => RqC.ofRq (w j)) := by
  let E := circuitEnv ((Y).lay.decodeLaneC fun j => RqC.ofRq (w j))
  let ω := laneWitnessOf X h8 6 v1_hk E
  let inp := H.input S i ω
  let out := H.output S i
  have coords (c : ℕ) (hc : c < (laneInSlot Z).width) :
      E c = (laneInSlot Z).coord (laneInputVals Z inp out.zNext ((Z).stateHash inp.prior)
        out.x) c :=
    toZ_injective (sub_eq_zero.mp (link ⟨c,hc⟩))
  have lt : inp.iteration < Q := lt_trans i.isLt (by decide : 64 < Q)
  obtain ⟨hi,hz,_⟩ := laneInputForms_eval Z inp out.zNext ((Z).stateHash inp.prior)
    out.x E coords lt
  exact ⟨fresh,hi,(laneWitnessOf_step X h8 6 v1_hk (H.before i).state E).trans hz⟩

end

end ProtogaLattice.RoK.Batch
