import tests.Research.CycloRefresh.Checkpoint

/-! # Opening extraction at step 130 from certified, statement-bound terminal replays -/

namespace ProtogaLattice.Research.CycloRefresh.Checkpoint
open ProtogaLattice.Params ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
open Nested Finset Classical
open scoped Matrix
noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 1600000
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance] CheckpointOpening.finite

variable {k κ l z s r d : ℕ}
  {X : Fin k → LaneIVC v1Modulus 2 (2^6) (2^6) κ 6 l z s r d}
  (S : CompressSetup X) (c : Fin k) {queries : ℕ} {Cert Break : Type}
  (cp : CheckpointOpening S.game queries Cert Break)
  (p : Transcript 1 κ) (scale : R) (D : Finset R) (accept : Tape 1 → Prop)
  (tape : Tape 1 → cp.Tape)

def Bound : Prop :=
  ∀ u ∈ Replay.tapes (Site 1) D, accept u →
    ∃ o, cp.actual (tape u) = some (some o) ∧ commitment c o = scale • finalCm p u

def leaf (u : Tape 1) := Ring.inverse scale • read S c cp (tape u)

theorem terminal {u : Tape 1} (unit : IsUnit scale)
    (bound : Bound S c cp p scale D accept tape)
    (mem : u ∈ Replay.tapes (Site 1) D) (pass : accept u)
    (cert : ¬issue S cp (tape u)) :
    key S *ᵥ leaf S c cp scale tape u = finalCm p u := by
  obtain ⟨o, opened, linked⟩ := bound u mem pass
  rw [leaf, Matrix.mulVec_smul, project S c cp opened cert, linked, smul_smul,
    Ring.inverse_mul_cancel _ unit, one_smul]

def extracted (w : Trial 1 D) := decode p D accept (leaf S c cp scale tape) w

def parentCm (parent hard : Vec κ) : Prop :=
  p.cm 1 = (3 : R) • parent - (3 : R) • Interval.trits
    (List.ofFn fun i : Fin 9 => p.cm i.succ.succ) ∧ p.cm 1 = hard

def success (w : Trial 1 D) (parent hard : Vec κ) : Prop :=
  let q := extracted S c cp p scale D accept tape w
  key S *ᵥ q.digits.opening = parent ∧ key S *ᵥ q.digits.low = hard ∧
  key S *ᵥ q.column 0 = p.cm 0 ∧
  key S *ᵥ q.base.hard = q.base.hardCm ∧
  key S *ᵥ q.base.base.fresh 0 = q.base.base.cm 0 ∧
  ((∀ i : Fin 11, i ≠ 0 → N.vecNorm (q.column i) ≤ 1) →
    Opens (key S) parent hard q.digits.opening ∧
    readHard ((3 : R) • q.digits.opening) = q.column 1) ∧
  (q.InRange → Opens (key S) q.after q.base.hardCm q.base.base.leaf ∧
    q.batch.Checks (key S) q.x q.y q.base.base.leaf q.after q.base.hardCm)

theorem extract_130 (inside : D ⊆ C) (unit : IsUnit scale)
    (bound : Bound S c cp p scale D accept tape)
    {parent hard : Vec κ} (link : parentCm p parent hard)
    {w : Trial 1 D} (mem : w ∈ Replay.trials D (Site 1)) (pass : accept w.1)
    (hits : ¬lostEdge D accept w)
    (cert : ¬defect D accept (fun u => issue S cp (tape u)) w) :
    success S c cp p scale D accept tape w parent hard := by
  have ok := all_live D accept pass hits
  have complete : ¬defect D accept (Missing (key S) p (leaf S c cp scale tape)) w := by
    rintro ⟨i, live, miss⟩
    obtain ⟨member, accepted⟩ := Replay.node_ok D accept mem live
    exact miss (terminal S c cp p scale D accept tape unit bound (mem_product.mp member).1
      accepted (fun h => cert ⟨i, live, h⟩))
  let q := extracted S c cp p scale D accept tape w
  have obs : q.Observed (key S) :=
    observed _ _ _ _ _ _ inside (stable_one p) mem ok complete
  have prior := q.opens_parent (key S) obs link
  have tail := q.base.extract (key S) obs.1
  refine ⟨prior.1, prior.2, q.opens_column (key S) obs 0, tail.2.1, tail.2.2 0,
    q.bounded_parent (key S) obs link, ?_⟩
  intro short
  have supplied := q.supply (key S) obs (by decide) short
  exact ⟨supplied.1, supplied.2.1⟩

def aborts (parent hard : Vec κ) (w : Trial 1 D) :=
  accept w.1 ∧ ¬(¬lostEdge D accept w ∧
    ¬defect D accept (fun u => issue S cp (tape u)) w ∧
    success S c cp p scale D accept tape w parent hard)

theorem failure_count (inside : D ⊆ C) (unit : IsUnit scale)
    (bound : Bound S c cp p scale D accept tape)
    {parent hard : Vec κ} (link : parentCm p parent hard) :
    let Ω := Replay.trials D (Site 1)
    #{w ∈ Ω | aborts S c cp p scale D accept tape parent hard w} * #D ≤
      #Ω * 47 + 48 * #{w ∈ Ω | accept w.1 ∧ issue S cp (tape w.1)} * #D := by
  intro Ω
  let lost := {w ∈ Ω | lostEdge D accept w}
  let faults := {w ∈ Ω | defect D accept (fun u => issue S cp (tape u)) w}
  have incl : {w ∈ Ω | aborts S c cp p scale D accept tape parent hard w} ⊆ lost ∪ faults := by
    intro w hw
    obtain ⟨mem, pass, invalid⟩ := mem_filter.mp hw
    by_cases miss : lostEdge D accept w
    · exact mem_union_left _ (mem_filter.mpr ⟨mem, miss⟩)
    refine mem_union_right _ (mem_filter.mpr ⟨mem, ?_⟩)
    by_contra cert
    exact invalid ⟨miss, cert, extract_130 S c cp p scale D accept tape inside unit bound link mem pass miss cert⟩
  have count := (card_le_card incl).trans (card_union_le _ _)
  refine (Nat.mul_le_mul_right _ count).trans ?_
  rw [add_mul]
  exact Nat.add_le_add (lost_count D accept)
    (Nat.mul_le_mul_right _ (terminal_count D accept (fun u => issue S cp (tape u))))

end
end ProtogaLattice.Research.CycloRefresh.Checkpoint
