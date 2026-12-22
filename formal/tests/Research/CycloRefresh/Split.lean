import tests.Research.CycloRefresh.Reduction

/-! # The pending input at the split terminal and the missing one-step running slice -/

namespace ProtogaLattice.Research.CycloRefresh.Checkpoint
open ProtogaLattice.Params ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
open Nested Finset
open scoped Matrix
noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 1400000
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k κ l z s r d : ℕ}
  {X : Fin k → LaneIVC v1Modulus 2 (2^6) (2^6) κ 6 l z s r d}
  (S : CompressSetup X) (c : Fin k) {queries : ℕ} {Cert Break : Type}
  (cp : CheckpointOpening S.game queries Cert Break)
  (p : Transcript 1 κ) (scale : R) (D : Finset R) (accept : Tape 1 → Prop)
  (tape : Tape 1 → cp.Tape)

def pending (ω : cp.Tape) : Vec (2 ^ l) :=
  match cp.recovered ω with
  | some (some o) => fun j => RqC.toRq (S.freshWitness o c j)
  | _ => 0

def publicFresh (o : Outcome X) : Vec κ := fun i => RqC.toRq ((o.1 c).fresh.1 i)

theorem open_pending {ω : cp.Tape} {o : Outcome X}
    (actual : cp.actual ω = some (some o)) (ok : ¬issue S cp ω) :
    key S *ᵥ pending S c cp ω = publicFresh c o ∧
    N.vecNorm (pending S c cp ω) ≤ (X c).b - 1 ∧
    FreshOK (X c) (o.1 c).fresh (S.freshWitness o c) := by
  obtain ⟨certified, clear⟩ := recovered_clear S cp actual ok
  have f := (clear c).2.2
  have spec := freshOK_spec f
  rw [S.key c] at spec
  rw [pending, certified]
  exact ⟨spec.1, spec.2.1, f⟩

theorem one_step_limit {ω : cp.Tape} {o : Outcome X}
    (actual : cp.actual ω = some (some o)) (ok : ¬issue S cp ω)
    (one : (o.1 c).steps = 1) {acc : Vec κ} (unit : IsUnit scale)
    (bound : commitment c o = scale • acc) : acc = 0 := by
  have clear := (recovered_clear S cp actual ok).2
  exact unit.smul_eq_zero.mp (bound.symm.trans (first_commitment S c one clear))

def SplitBound (last : Tape 1 → Vec κ) : Prop :=
  ∀ u ∈ Replay.tapes (Site 1) D, accept u → ∃ o, cp.actual (tape u) = some (some o) ∧
    (o.1 c).steps = 2 ∧ commitment c o = scale • finalCm p u ∧ publicFresh c o = last u

theorem split_131 (inside : D ⊆ C) (unit : IsUnit scale)
    {last : Tape 1 → Vec κ} (bound : SplitBound S c cp p scale D accept tape last)
    {parent hard : Vec κ} (link : parentCm p parent hard)
    {w : Trial 1 D} (mem : w ∈ Replay.trials D (Site 1)) (pass : accept w.1)
    (hits : ¬lostEdge D accept w)
    (cert : ¬defect D accept (fun u => issue S cp (tape u)) w) :
    success S c cp p scale D accept tape w parent hard ∧
    key S *ᵥ pending S c cp (tape w.1) = last w.1 ∧
    N.vecNorm (pending S c cp (tape w.1)) ≤ (X c).b - 1 := by
  have binds : Bound S c cp p scale D accept tape := by
    intro u member accepted
    obtain ⟨o, actual, _, anchor, _⟩ := bound u member accepted
    exact ⟨o, actual, anchor⟩
  obtain ⟨o, actual, _, _, fresh⟩ := bound w.1 (mem_product.mp mem).1 pass
  have good : ¬issue S cp (tape w.1) :=
    fun bad => cert ⟨(none, false, none), pass, bad⟩
  have leafOK := open_pending S c cp actual good
  exact ⟨extract_130 S c cp p scale D accept tape inside unit binds link mem pass hits cert,
    leafOK.1.trans fresh, leafOK.2.1⟩

end
end ProtogaLattice.Research.CycloRefresh.Checkpoint
