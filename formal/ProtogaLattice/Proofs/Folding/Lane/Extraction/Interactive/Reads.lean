import ProtogaLattice.Proofs.Folding.Lane.Bind

/-! # A challenge set determined before the stacked replies -/

namespace ProtogaLattice.Protocols.FoldSegment
open Math Relations RoK Finset Fintype
open scoped Classical

variable {E : Type*} [Field E] {j k : ℕ} (bits : Fin j ↪ (Fin k → Bool))
  (S : Finset E) (v w : Fin j → E)

def equalMix (lam : Fin k → E) :=
  ∑ i, eqVal lam (cube (bits i)) * v i = ∑ i, eqVal lam (cube (bits i)) * w i

noncomputable def readBad (v₀ w₀ : Fin j → E) :=
  (piFinset fun _ : Fin k => S).filter fun lam =>
    (v ≠ w ∨ v₀ ≠ w₀) ∧ equalMix bits v w lam ∧ equalMix bits v₀ w₀ lam

theorem read_bound (v₀ w₀ : Fin j → E) :
    (readBad bits S v w v₀ w₀).card ≤ k * S.card ^ (k-1) := by
  by_cases fresh : v = w
  · by_cases running : v₀ = w₀
    · simp [readBad,fresh,running]
    · refine le_trans (card_le_card ?_) (card_stack_zeros_le bits S running)
      exact fun _ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.2⟩
  · refine le_trans (card_le_card ?_) (card_stack_zeros_le bits S fresh)
    exact fun _ h => mem_filter.mpr ⟨(mem_filter.mp h).1,(mem_filter.mp h).2.2.1⟩

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

theorem check_reads (hDM : D ≤ M) (b : ℕ) (set : Finset E)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (w0 w1 : Fin m → R)
    (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)
    (mem : π.2 ∈ piFinset fun _ => set)
    (ok : pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π)
    (rows : pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 π) :
    let L := inst.toLin bE rt
    let (α,β,γ,r) := π.1
    SumcheckPassesAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (laneQ cr ctw idx bE rt pos lay b cs P x L α β γ w0 w1)
      (γ^2 * vAccL cr ctw idx β L.c0) (pr.sc α β γ) r ∨
      π.2 ∈ readBad bits set (pr.v1 α β γ r) (laneReads cr ctw idx bE rt pos lay cs P L β r 1 w1)
        (pr.v0 α β γ r) (laneReads cr ctw idx bE rt pos lay cs P L β r inst.u w0) := by
  obtain ⟨⟨α,β,γ,r⟩,lam⟩ := π
  obtain ⟨checks,final,fresh,running⟩ := ok
  let L := inst.toLin bE rt
  simp only at final ⊢
  by_cases eq : pr.v1 α β γ r = laneReads cr ctw idx bE rt pos lay cs P L β r 1 w1 ∧
      pr.v0 α β γ r = laneReads cr ctw idx bE rt pos lay cs P L β r inst.u w0
  · refine .inl ⟨checks,final.trans ?_⟩
    rw [eq.1,eq.2]
    exact eval_laneQ cr ctw idx bE rt pos lay hDM b cs P x L α β γ r w0 w1
  · refine .inr (mem_filter.mpr ⟨mem,not_and_or.mp eq,?_,?_⟩)
    · exact fresh.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1
        _ w1 fun a => (rows a).1)
    · exact running.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam
        inst.u _ w0 fun a => (rows a).2)

end ProtogaLattice.Protocols.FoldSegment
