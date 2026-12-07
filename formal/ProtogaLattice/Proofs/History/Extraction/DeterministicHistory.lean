import ProtogaLattice.Proofs.History.Extraction.Adaptive.HistorySelection

/-!
# Witness histories of a deterministic application circuit

Construction 2's `Extraction.Valid` checks a witness at every step, the number of
steps and the final state. `AppCircuit.block_sound` and `block_complete` identify
those histories with iterates of the function implemented by a fitting block.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DeterministicHistory

open Protocols.IVC Circuit
attribute [local instance] fact_nonSquare_v1

def witnesses {Z W : Type} (F : Z → Z) (fill : Z → W) : ℕ → Z → List W
  | 0, _ => []
  | n+1, z => fill z :: witnesses F fill n (F z)

theorem witness_length {Z W : Type} (F : Z → Z) (fill : Z → W) (n : ℕ) (z : Z) :
    (witnesses F fill n z).length = n := by
  induction n generalizing z with
  | zero => rfl
  | succ n ih => simp only [witnesses,List.length_cons,ih]

theorem valid_witnesses {T : Types} (S : Scheme T) (F : T.State → T.State)
    (fill : T.State → T.Witness) (complete : ∀ z, S.valid z (fill z) ∧ S.step z (fill z) = F z)
    (n : ℕ) (z : T.State) : S.ValidRun z (witnesses F fill n z) := by
  induction n generalizing z with
  | zero => trivial
  | succ n ih =>
    exact ⟨(complete z).1,(complete z).2 ▸ ih (F z)⟩

theorem valid_endpoint {T : Types} (S : Scheme T) (F : T.State → T.State)
    (sound : ∀ z w, S.valid z w → S.step z w = F z)
    (ws : List T.Witness) (z : T.State) (valid : S.ValidRun z ws) :
    ws.foldl S.step z = F^[ws.length] z := by
  induction ws generalizing z with
  | nil => rfl
  | cons w ws ih =>
    rw [List.length_cons,Function.iterate_succ_apply,List.foldl_cons,ih _ valid.2,sound z w valid.1]

variable {F : (Fin 4 → Fin Params.v1Modulus) → Fin 4 → Fin Params.v1Modulus}

theorem lane_iff {e : ℕ} (room : 4 + 4 < 2^e) (seed : List UInt8) (B : Block Params.v1Modulus 4)
    (spans : List Span) (A : AppCircuit Params.v1Modulus 4 F) (same : B = A.block)
    (x y : Fin 4 → Fin Params.v1Modulus) (n : ℕ) :
    let X := v1LaneIVC room seed B spans
    (∃ ws : List X.types.Witness, ws.length = n ∧ X.scheme.ValidRun x ws ∧ ws.foldl X.scheme.step x = y) ↔
      y = F^[n] x := by
  subst B
  let S := (v1LaneIVC room seed A.block spans).scheme
  have sound : ∀ z w, S.valid z w → S.step z w = F z := A.block_sound
  have complete : ∀ z, S.valid z (A.witness z) ∧ S.step z (A.witness z) = F z := A.block_complete
  constructor
  · rintro ⟨ws,len,valid,last⟩
    exact last.symm.trans (len ▸ valid_endpoint S F sound ws x valid)
  · intro endpoint
    let ws := witnesses F A.witness n x
    have valid : S.ValidRun x ws := valid_witnesses S F A.witness complete n x
    have len : ws.length = n := witness_length ..
    exact ⟨ws,len,valid,(valid_endpoint S F sound ws x valid).trans (len ▸ endpoint.symm)⟩

theorem history_iff (a : Application) (A : AppCircuit Params.v1Modulus 4 F) (same : a.block = A.block)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) :
    (∃ ws, (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c) ↔ c.zn = F^[c.steps] c.z0 :=
  lane_iff a.room seed a.block a.spans A same c.z0 c.zn c.steps

theorem unattainable_iff (a : Application) (A : AppCircuit Params.v1Modulus 4 F) (same : a.block = A.block)
    (seed : List UInt8) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : ℕ) (wire : Wire) (raw : List Bool) (decoded : (wire.statement seed).decode raw = some ⟨a,c⟩) :
    HistorySelection.unattainable depth wire seed raw ↔
      c.steps ≤ depth ∧ (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧ c.zn ≠ F^[c.steps] c.z0 := by
  constructor
  · rintro ⟨b,d,h,within,accepted,missing⟩
    cases Option.some.inj (decoded.symm.trans h)
    exact ⟨within,accepted,fun eq => missing ((history_iff a A same seed c).mpr eq)⟩
  · rintro ⟨within,accepted,different⟩
    exact ⟨a,c,decoded,within,accepted,fun hist => different ((history_iff a A same seed c).mp hist)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DeterministicHistory
