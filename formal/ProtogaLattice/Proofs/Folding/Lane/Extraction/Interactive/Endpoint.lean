import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Checkpoint
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Segment

/-! # The fixed-candidate segment ends at the two accepted v1 openings -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

theorem interpolates {B : Type*} [CommRing B] {m : ℕ} (w : (Fin 1 → B) → Fin m → B)
    (c d : Fin 1 → B) (u : IsUnit (c 0 - d 0)) :
    let o := rewindExtract w c d
    w c = o 0 + c 0 • o 1 ∧ w d = o 0 + d 0 • o 1 := by
  have slope := smul_rewindOpening (w := w) (c := c) (c' := d) (j := 0) u
  rw [update_fin_one,sub_smul] at slope
  simp only [rewindExtract,Fin.sum_univ_one,Fin.cons_zero]
  exact ⟨(sub_add_cancel _ _).symm,by
    change w d = w c - c 0 • rewindOpening w c d 0 + d 0 • rewindOpening w c d 0
    rw [show w c - c 0 • rewindOpening w c d 0 + d 0 • rewindOpening w c d 0 =
      w c - (c 0 • rewindOpening w c d 0 - d 0 • rewindOpening w c d 0) by abel, slope, sub_sub_cancel]⟩

abbrev Front := StackPath (Fq2 Q 2) 6 25 3
abbrev Openings := Fin (1+1) → Fin (2^19) → R
variable {seed : List UInt8} {s : Statement seed} (x : Certificate seed s)

noncomputable def rows (seed : List UInt8) (s : Statement seed) (pr : Strategy)
    (π : Front) (o : Openings) : (Fin 2 → R) × (Fin 2 → R) :=
  let X := s.1.lane seed
  let inst := toLaneAcc X.idx X.bits s.2.running
  let rt := negaRingTwist Q 64
  let mult := laneMult (negaCoeffRep Q 64) (negaCtTwist (Fq2 Q 2) 64) X.idx Fq2.basis X.bits
    (inst.toLin Fq2.basis rt) π.1.2.1 π.1.2.2.2 π.2
  let row := laneStackRow Fq2.basis rt (binEquiv 19) (X.lay.span.toLayout Q)
    (X.dk.cs.toSpec.priv X.dk.cs.pubSet) π.1.2.2.2 mult
  let front := pr.rp 0
  (fun i => row i 1 (front.Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) (o 1),
   fun i => row i inst.u (front.Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) (o 0))

noncomputable def values : (Fin 2 → R) × (Fin 2 → R) := rows seed s x.prover x.pre.1.1 (candidate x)
noncomputable def coeff : Fin 1 → R := (x.prover.fold fun _ => x.pre.1).F x.pre.2.1

theorem on_line (r : R) (mem : r ∈ ({x.c.val,x.d.val} : Finset R)) :
    acceptLast seed s x.prover x.pre r ∧
      OnLine x.prover (candidate x) (x.pre.1,x.pre.2.1,x.pre.2.2,r) := by
  have pair := interpolates (response x) (fun _ => x.c.val) (fun _ => x.d.val) (unit x)
  simp only [mem_insert,mem_singleton] at mem
  rcases mem with rfl | rfl
  · exact ⟨x.first,pair.1⟩
  · exact ⟨x.second,pair.2⟩

set_option maxRecDepth 3000 in
theorem endpoint :
    atAlpha (values x).1 (values x).2 x.pre.1.2 x.pre.2.1 (coeff x) x.pre.2.2 := by
  let S : Finset R := insert x.c.val ({x.d.val} : Finset R)
  have sub : S ⊆ C := by
    intro r mem
    simp only [S,mem_insert,mem_singleton] at mem
    rcases mem with rfl | rfl
    · exact x.c.property
    · exact x.d.property
  have sep : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R :=
    fun a ha b hb ne => (Params.nega64ChallengeSet.isUnit_sub _ (sub ha) _ (sub hb) ne).mem_nonZeroDivisors
  have two : 1 < S.card := by simp [S,x.distinct]
  exact (lane_identity_at sep two (on_line x)).2

set_option maxRecDepth 3000 in
theorem separated : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R :=
  fun _ ha _ hb ne => (Params.nega64ChallengeSet.isUnit_sub _ ha _ hb ne).mem_nonZeroDivisors

set_option maxRecDepth 3000 in
theorem bad_challenge (σ : x.pre.1.2 ∈ C) (α : x.pre.2.2 ∈ C)
    (wrong : ¬exactRows (values x).1 (values x).2) :
    x.pre.1.2 ∈ sigmaBad (values x).1 (values x).2 1 C ∨
      x.pre.2.2 ∈ alphaBad (values x).1 (values x).2 1 C x.pre.1.2 x.pre.2.1 (coeff x) := by
  by_cases bad : x.pre.1.2 ∈ sigmaBad (values x).1 (values x).2 1 C
  · exact .inl bad
  · exact .inr (mem_filter.mpr ⟨α,persist_sigma _ _ _ _ σ bad wrong,endpoint x⟩)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
