import W24OpeningPrefix

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

variable {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
  (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness)
  (start : ℕ)

private theorem before {i n : ℕ} (mem : i ∈ Finset.Ico 0 n)
    (skip : i ∉ Finset.Ico start n) : ¬ start ≤ i :=
  fun h => skip (Finset.mem_Ico.mpr ⟨h, (Finset.mem_Ico.mp mem).2⟩)

theorem charge_eq : (afterPrefix c start).checkError = c.chargeFrom start := by
  rw [Structure.checkError_eq_chargeFrom]
  unfold Structure.chargeFrom
  have sub : Finset.Ico start c.protocol.stages ⊆ Finset.Ico 0 (afterPrefix c start).protocol.stages :=
    fun _ h => Finset.mem_Ico.mpr ⟨Nat.zero_le _, (Finset.mem_Ico.mp h).2⟩
  refine (Finset.sum_subset sub ?_).symm.trans (Finset.sum_congr rfl ?_)
  · intro i mem skip
    have h := before start (n := c.protocol.stages) mem skip
    simp only [Structure.charge, afterPrefix, ite_eq_right h, ite_self]
  · intro i mem
    simp only [Structure.charge, afterPrefix, ite_eq_left (Finset.mem_Ico.mp mem).1]

theorem loops_eq : (afterPrefix c start).loopsFrom 0 = c.loopsFrom start := by
  unfold Structure.loopsFrom
  have sub : Finset.Ico start c.protocol.stages ⊆ Finset.Ico 0 (afterPrefix c start).protocol.stages :=
    fun _ h => Finset.mem_Ico.mpr ⟨Nat.zero_le _, (Finset.mem_Ico.mp h).2⟩
  refine (Finset.sum_subset sub ?_).symm.trans (Finset.sum_congr rfl ?_)
  · intro i mem skip
    simp only [Structure.loops, afterPrefix, ite_eq_right (before start (n := c.protocol.stages) mem skip)]
  · intro i mem
    simp only [Structure.loops, afterPrefix, ite_eq_left (Finset.mem_Ico.mp mem).1]

theorem size_eq : (afterPrefix c start).treeSize = c.treeFrom start := by
  unfold Structure.treeSize Structure.treeFrom
  have sub : Finset.Ico start c.protocol.stages ⊆ Finset.Ico 0 (afterPrefix c start).protocol.stages :=
    fun _ h => Finset.mem_Ico.mpr ⟨Nat.zero_le _, (Finset.mem_Ico.mp h).2⟩
  refine (Finset.prod_subset sub ?_).symm.trans (Finset.prod_congr rfl ?_)
  · intro i mem skip
    simp only [Structure.arity, afterPrefix, ite_eq_right (before start (n := c.protocol.stages) mem skip)]
  · intro i mem
    simp only [Structure.arity, afterPrefix, ite_eq_left (Finset.mem_Ico.mp mem).1]

section

variable {Wire : Type} {total : ℕ} [Fintype Slot] [Nonempty Slot] [Fintype Coord]
  [DecidableEq Coord] {accept : Prefix Wire (Option Coord → Slot) total → Prop} {first : ℕ}
  {Opens : Prefix Wire (Option Coord → Slot) total → Witness → Prop}
  {body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot
    (ℕ → Wire) Cert Break Cand Key Witness}
  {error : ℝ} {loops tree : ℕ} (s : Tier.Suffix accept first Opens body error loops tree)
  (inside : first ≤ total) (prover : OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire))
include s inside

theorem valid : (afterPrefix body first).Lawful := by
  apply lawful
  · rw [s.protocol]
    exact inside
  · rw [s.protocol]
    exact s.lawfulFrom

theorem opens_original (budget : ℕ) (table : Address Wire total → Option Coord → Slot)
    (tape : Tape (Address Wire total) (Option Coord) Slot budget body.protocol.stages)
    (out : Cert ⊕ Break)
    (got : extract (afterPrefix body first) prover budget table tape = some out) :
    accept (body.protocol.final prover table) ∧
      Sum.elim (fun y => Opens (body.protocol.input prover table first) (body.witness y))
        body.breaks out := by
  let c := afterPrefix body first
  obtain ⟨accepted, holds⟩ := node_sound c prover (valid s inside) budget
    c.protocol.stages 0 (Nat.zero_add _) table tape out got
  refine ⟨(congrFun (congrArg Protocol.accept s.protocol) _).mp accepted, ?_⟩
  rcases out with y | b
  · have reach : first ≤ c.frontier c.protocol.stages 0 := by
      have le : first ≤ c.protocol.stages := by change first ≤ body.protocol.stages; rw [s.protocol]; exact inside
      simpa only [Nat.zero_add] using c.plain_le_frontier first c.protocol.stages 0 le
        (fun l _ h => by simp only [c, afterPrefix, ite_eq_right (show ¬ first ≤ l by omega)])
    have found : body.protocol.cut first (body.point y) =
        some (body.protocol.input prover table first) := holds.2 first reach
    have yes : body.holds first y := by simpa only [c, afterPrefix, Nat.max_zero] using holds.1
    change Opens _ _
    rw [s.protocol] at found ⊢
    rw [(transcript_cut found).2]
    exact s.rooted _ _ (s.opened y yes).2
  · exact holds

variable [Finite Wire] {q b : ℕ}

theorem miss_le (queries : prover.QueryBound q) (budget : 0 < b) :
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot b body.protocol.stages,
      if accept (body.protocol.final prover table) ∧
          extract (afterPrefix body first) prover b table tape = none then (1 : ℝ) else 0) ≤
      (q + 1) * error + (q + 1) * loops / b := by
  have h := checkpoint_extraction_le _ prover (valid s inside) queries budget
  rw [charge_eq, loops_eq, s.errorSum, s.loopCount] at h
  rw [← (show body.protocol.accept = accept from congrArg Protocol.accept s.protocol)]
  exact h

omit inside in
theorem runs_le (queries : prover.QueryBound q) (budget : ℕ) :
    (𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget body.protocol.stages,
       (extractRuns (afterPrefix body first) prover budget table tape : ℝ)) ≤
      tree + (q + 1) * (tree - 1) := by
  have h := extract_runs_le (afterPrefix body first) prover queries budget
  rw [size_eq, s.treeSize] at h
  exact h

end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.valid
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.opens_original
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.miss_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.runs_le
