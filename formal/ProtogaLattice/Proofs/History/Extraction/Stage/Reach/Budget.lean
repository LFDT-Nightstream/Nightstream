import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Chain

/-!
# Wire widths before choosing reverse extractors

HyperNova Lemma 18 and `Pending.advance`. From a finite set of original claims and
pending records, each step branches over all v1 witness pairs and Module-SIS outputs.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageReachBudget

open Protocols.IVC

variable (a : Application) (seed : List UInt8)

abbrev Record := StageProjection.Result (a.lane seed).types

noncomputable local instance : Fintype (RqC Params.v1Modulus 64) :=
  Fintype.ofInjective (fun x : RqC Params.v1Modulus 64 => x.coeff)
    (fun _ _ h => RqC.ext_coeff (congrFun h))

noncomputable def advance (r : Record a seed) (o : Opening (2^19)) : Record a seed :=
  (r.1, r.2.advance (a.scheme seed) (a.relation seed) o)

open Classical in
noncomputable def layer (s : Finset (Record a seed)) : Finset (Record a seed) :=
  s ∪ s.biUnion (fun r => Finset.univ.image (advance a seed r))

theorem mem_layer (s : Finset (Record a seed)) (r : Record a seed) :
    r ∈ layer a seed s ↔ r ∈ s ∨ ∃ p ∈ s, ∃ o, advance a seed p o = r := by
  classical
  simp only [layer, Finset.mem_union, Finset.mem_biUnion, Finset.mem_image,
    Finset.mem_univ, true_and]

noncomputable def records (s : Finset (Record a seed)) : ℕ → Finset (Record a seed)
  | 0 => s
  | n+1 => records (layer a seed s) n

theorem mem_records (s : Finset (Record a seed)) (depth : ℕ) (r : Record a seed) :
    r ∈ records a seed s depth ↔ ∃ p ∈ s, ∃ choices : List (Opening (2^19)),
      choices.length ≤ depth ∧ choices.foldl (advance a seed) p = r := by
  induction depth generalizing s with
  | zero => simp [records]
  | succ n ih =>
    rw [records,ih]
    constructor
    · rintro ⟨p,member,cs,len,endEq⟩
      rcases (mem_layer a seed s p).mp member with old | ⟨q,mem,o,rfl⟩
      · exact ⟨p,old,cs,Nat.le_succ_of_le len,endEq⟩
      · exact ⟨q,mem,o::cs,Nat.succ_le_succ len,endEq⟩
    · rintro ⟨p,mem,cs,len,endEq⟩
      cases cs with
      | nil => exact ⟨p,(mem_layer a seed s p).mpr (.inl mem),[],Nat.zero_le _,endEq⟩
      | cons o cs =>
        exact ⟨_,(mem_layer a seed s _).mpr (.inr ⟨p,mem,o,rfl⟩),
          cs,Nat.le_of_succ_le_succ len,endEq⟩

abbrev State := Stage (a.lane seed).types (a.lane seed).types.RunningWitness

def record (st : State a seed) (t : st.Tape) : Record a seed := (st.claim t,st.pending t)

theorem next_record (st : State a seed) (e : NifsExtractor st.nifs)
    (t : (st.next (a.scheme seed) (a.relation seed) e).Tape) :
    record a seed _ t = advance a seed (record a seed st t.1) (e.run t.1 t.2) := rfl

theorem fold_record (st : State a seed) (t : st.Tape) :
    (StageProjection.split (record a seed st t)).2 = st.nifs.claim t := by
  cases h : st.pending t <;> simp [record, StageProjection.split, Stage.nifs, h]

theorem chain_records {st : State a seed} {k : ℕ}
    (ch : Chain (a.scheme seed) (a.relation seed) st k)
    (s : Finset (Record a seed)) (depth : ℕ) (fits : k ≤ depth)
    (initial : ∀ t, record a seed st t ∈ s) (i : Fin (k+1))
    (t : (FiniteStageChain.stageAt ch i).Tape) :
    record a seed _ t ∈ records a seed s depth := by
  have self (st : State a seed) (s : Finset (Record a seed)) (depth : ℕ)
      (h : ∀ t, record a seed st t ∈ s) (t : st.Tape) :
      record a seed st t ∈ records a seed s depth :=
    (mem_records a seed s depth _).mpr ⟨_,h t,[],Nat.zero_le _,rfl⟩
  induction ch generalizing depth s with
  | nil st => exact self st s depth initial t
  | cons st e rest ih =>
    cases depth with
    | zero => omega
    | succ d =>
      refine Fin.cases (motive := fun j => ∀ t : (FiniteStageChain.stageAt (.cons st e rest) j).Tape,
        record a seed _ t ∈ records a seed s (d+1)) (self st s (d+1) initial) ?_ i t
      intro j
      apply ih (layer a seed s) d (Nat.le_of_succ_le_succ fits) _ j
      intro u
      rw [next_record]
      exact (mem_layer a seed s _).mpr (.inr ⟨_,initial u.1,_,rfl⟩)

noncomputable def width (wire : StageWire (a.lane seed).types) (s : Finset (Record a seed)) (depth : ℕ) : ℕ :=
  (records a seed s depth).sup fun r =>
    max (wire.stage.encode r).length (wire.fold.encode (StageProjection.split r).2).length

/-- Every extractor chain up to the specified depth obeys the same two output bounds
on every tape. No bound on the size or the encoding of a product tape is imposed. -/
theorem chain_outputs (wire : StageWire (a.lane seed).types) {st : State a seed} {k : ℕ}
    (ch : Chain (a.scheme seed) (a.relation seed) st k)
    (s : Finset (Record a seed)) (depth : ℕ) (fits : k ≤ depth)
    (initial : ∀ t, record a seed st t ∈ s) (i : Fin (k+1))
    (t : (FiniteStageChain.stageAt ch i).Tape) :
    let v := FiniteStageChain.stageAt ch i
    (wire.stage.encode (record a seed v t)).length ≤ width a seed wire s depth ∧
      (wire.fold.encode (v.nifs.claim t)).length ≤ width a seed wire s depth := by
  dsimp only
  rw [← fold_record]
  have h := Finset.le_sup (f := fun r : Record a seed =>
    max (wire.stage.encode r).length (wire.fold.encode (StageProjection.split r).2).length)
    (chain_records a seed ch s depth fits initial i t)
  exact ⟨(Nat.le_max_left ..).trans h,(Nat.le_max_right ..).trans h⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageReachBudget
