import tests.Research.CycloRefresh.Transcript
import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # Projecting a certified terminal outcome to the running commitment -/

namespace ProtogaLattice.Research.CycloRefresh.Checkpoint
open ProtogaLattice.Params ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Compression.Game
open scoped Matrix
noncomputable section
set_option maxRecDepth 8000
set_option maxHeartbeats 1500000
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k κ l z s r d : ℕ}
  {X : Fin k → LaneIVC v1Modulus 2 (2^6) (2^6) κ 6 l z s r d}
  (S : CompressSetup X) (c : Fin k)

def key : Matrix (Fin κ) (Fin (2 ^ l)) R := S.A.map RqC.toRq

def commitment (o : Outcome X) : Vec κ := fun i => RqC.toRq ((o.1 c).running.cm i)

def running (o : Outcome X) : Vec (2 ^ l) := fun j => RqC.toRq (S.runningWitness o c j)

theorem open_running {o : Outcome X} (clear : S.Clear o) :
    key S *ᵥ running S c o = commitment c o := by
  have decided := (clear c).2.1
  rw [laneDecide_iff, S.key c] at decided
  exact decided.1

theorem first_running {o : Outcome X} (one : (o.1 c).steps = 1) :
    running S c o = 0 := by
  funext j
  simp [running, CompressSetup.runningWitness, one, RqC.toRq_zero]

theorem first_commitment {o : Outcome X} (one : (o.1 c).steps = 1) (clear : S.Clear o) :
    commitment c o = 0 := by
  rw [← open_running S c clear, first_running S c one, Matrix.mulVec_zero]

variable {queries : ℕ} {Cert Break : Type}
  (cp : CheckpointOpening S.game queries Cert Break)

def read (ω : cp.Tape) : Vec (2 ^ l) :=
  match cp.recovered ω with
  | some (some o) => running S c o
  | _ => 0

def issue (ω : cp.Tape) : Prop :=
  cp.Miss ω ∨ cp.Collision ω ∨
    ¬ ∀ a, cp.recovered ω = some a → ∀ o, a = some o → S.Clear o

theorem recovered_clear {ω : cp.Tape} {o : Outcome X} (actual : cp.actual ω = some (some o))
    (ok : ¬issue S cp ω) : cp.recovered ω = some (some o) ∧ S.Clear o := by
  have certified : cp.recovered ω = some (some o) := by
    cases out : cp.outcome ω with
    | none => exact False.elim (ok (.inl ⟨by simp [actual], out⟩))
    | some v =>
      cases v with
      | inl cert => exact (cp.certified ω cert out).symm.trans actual
      | inr b => exact False.elim (ok (.inr (.inl ⟨b, out⟩)))
  have clear : S.Clear o := by
    by_contra h
    exact ok (.inr (.inr fun all => h (all _ certified _ rfl)))
  exact ⟨certified, clear⟩

theorem project {ω : cp.Tape} {o : Outcome X} (actual : cp.actual ω = some (some o))
    (ok : ¬issue S cp ω) : key S *ᵥ read S c cp ω = commitment c o := by
  obtain ⟨certified, clear⟩ := recovered_clear S cp actual ok
  rw [read, certified]
  exact open_running S c clear

attribute [local instance] CheckpointOpening.finite

theorem issue_loss {ε : ℝ} (prem : S.Premises ε) :
    chance (issue S cp) ≤ queries * ε + chance cp.Miss + chance cp.Collision := by
  classical
  let failed := fun v : Option (Option (Outcome X)) =>
    ¬ ∀ a, v = some a → ∀ o, a = some o → S.Clear o
  have law : chance (fun ω => failed (cp.recovered ω)) ≤ queries * ε :=
    (cp.law failed).le.trans (S.sound prem cp.strategy queries)
  refine le_trans ?_ (add_le_add (add_le_add law (le_refl _)) (le_refl _))
  unfold chance
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro ω _
  by_cases h : issue S cp ω
  · rw [ite_eq_left h]
    rcases h with miss | collision | bad
    · rw [ite_eq_left miss]
      split <;> split <;> norm_num
    · rw [ite_eq_left collision]
      split <;> split <;> norm_num
    · rw [ite_eq_left (show failed (cp.recovered ω) from bad)]
      split <;> split <;> norm_num
  · rw [ite_eq_right h]
    positivity

end
end ProtogaLattice.Research.CycloRefresh.Checkpoint
