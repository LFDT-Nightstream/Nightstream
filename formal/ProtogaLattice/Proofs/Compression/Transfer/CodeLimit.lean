import ProtogaLattice.Proofs.Compression.Transfer.KernelOutput
import ProtogaLattice.Proofs.Compression.Akita.Registered.SmallKernel
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length
import ProtogaLattice.Proofs.Cost.TabulatedLiteral

/-! # Necessary description limits for hardness at a fixed key -/

namespace ProtogaLattice.Exec.IVC.Lane

open Compression.Game Protocols.IVC AdaptiveFoldGame ReplayWork ProtogaLattice.Math Finset
open scoped Classical BigOperators
set_option maxRecDepth 4096

namespace ReplayWork

noncomputable def literal (x : List Bool) : Program where
  bits := 0
  run _ _ := x
  time := Polynomial.X+2
  cert := ConstantOutput.certificate x

theorem literal_control (x : List Bool) : (literal x).control = 3*x.length+32 :=
  ConstantOutput.table_size x

theorem seed_length : seedInput.length = 256 := by
  rw [seedInput,seedBits_length]
  simp [ScheduledFile.pinnedSeed]

noncomputable def stored (published x : List Bool) : Solver where
  published := published
  prepare := literal []
  online := literal x

theorem stored_control (published x : List Bool) :
    (stored published x).control = 3*x.length+64 := by
  change (literal []).control + (literal x).control = _
  rw [literal_control,literal_control,List.length_nil]
  omega

theorem stored_cost (published x : List Bool) (r : (stored published x).Coins) :
    (stored published x).cost r = 3*x.length + 2*published.length + 324 := by
  change (literal []).control + 0 + (seedInput.length+2) + published.length + (literal x).control +
    0 + ((published ++ []).length+2) = _
  rw [literal_control,literal_control,seed_length,List.length_nil,List.append_nil]
  omega

theorem stored_limit {published : List Bool} {limit bits : ℕ} {win : List Bool → Prop}
    (hard : Solver.Hard published limit win (1/2^bits)) (x : List Bool) (wins : win x)
    (cheap : 3*x.length + 2*published.length + 324 < 2^bits) : limit < 3*x.length+64 := by
  by_contra! room
  have rate := hard (stored published x) ⟨rfl,(stored_control published x).trans_le room⟩
  have always : chance (fun r => win ((stored published x).output r)) = 1 := by
    change chance (fun _ : (stored published x).Coins => win x) = 1
    simp [chance,wins]
  rw [always,Solver.mean] at rate
  simp only [stored_cost,Fintype.expect_const,← div_eq_mul_one_div] at rate
  have price : (↑(3*x.length + 2*published.length + 324 : ℕ) : ℝ) < 2^bits := by
    exact_mod_cast cheap
  exact (not_lt_of_ge rate) ((div_lt_one (by positivity)).mpr price)

theorem fold_limit (a : Application) {published : List Bool} {limit bits : ℕ}
    (hard : Solver.Hard published limit
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed) (1/2^bits))
    (cheap : 6442451268 + 2*published.length < 2^bits) :
    limit < 6442451008 := by
  obtain ⟨v,valid⟩ := FixedSetupKernel.exists_break a ScheduledFile.pinnedSeed
  let x := seedBits (RqC.encodeVec (n:=2^19) (q:=Params.v1Modulus) (N:=64) v)
  have length : x.length = 2147483648 := by
    unfold x
    rw [seedBits_length,RqC.length_encodeVec]
    rfl
  have wins : keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed x :=
    ⟨v,vectorRoundtrip (by decide) _,(v1Break_eq a _ v).mp valid⟩
  have bound := stored_limit hard x wins (by omega)
  omega

end ReplayWork

namespace AkitaFamily

theorem small_limit {published : List Bool} {limit bits : ℕ} {budget : ℕ} {A : Matrix small}
    (loaded : Loaded small budget A)
    (rate : Target → ℝ) (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^bits)
    (hard : ∀ I, Solver.Hard published limit (wins I) (rate I))
    (cheap : 946500 + 2*published.length < 2^bits) : limit < 946240 := by
  let I : Target := ⟨small,small_mem⟩
  have le : rate I ≤ 1/2^bits :=
    (single_le_sum (f := rate) (fun i _ => nonneg i) (mem_univ I)).trans aggregate
  have one : Solver.Hard published limit (wins I) (1/2^bits) := by
    intro m ok
    exact (hard I m ok).trans (mul_le_mul_of_nonneg_left le
      ((show (0:ℝ) ≤ m.control + (m.published.length:ℝ) by positivity).trans m.control_le))
  obtain ⟨k⟩ := small_nonempty loaded
  let x := seedBits (RqC.encodeVec k.z)
  have length : x.length = 315392 := by
    unfold x
    rw [seedBits_length,RqC.length_encodeVec]
    rfl
  have bound := stored_limit one x ⟨k,vectorRoundtrip (by decide) _⟩ (by omega)
  omega

end AkitaFamily

end ProtogaLattice.Exec.IVC.Lane
