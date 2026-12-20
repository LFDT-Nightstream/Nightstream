import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSource
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialCoins

/-! # Consecutive random bits for every reached replay request -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointNestedBlock (Coin)
open Lazy (Source Word)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "coins" => Coins slack m N d
local notation "report" => Option (ReturnProof a seed)
variable (L : ℕ) (p : World)
local notation "tree" => requests a seed A slack m n N d L p
local notation "size" => reserve slack m d L
local notation "cc" => Equiv.refl (Coin slack)
local notation "pc" => Source.packetBits 1024 d

noncomputable def compact (B : ℕ) (t : Word B) : Option report :=
  (tree).consume cc pc B t

local notation "readBits" => compact a seed A slack m n N d L p
attribute [local irreducible] requests program Finset.expect result

theorem enough (t : Word size) : ∃ x, readBits size t = some x := by
  obtain ⟨x,h,_⟩ := Source.consume_total cc pc _ _ (requests_fit a seed A slack m n N d L p) t
  exact ⟨x,h⟩

theorem short_law (B : ℕ) (g : Option report → ℝ) :
    (𝔼 t, g (readBits B t)) =
      (tree).law u v (fun x i => if i ≤ B then g (some x) else g none) := by
  have h := Source.consume_law cc pc _ _ (Source.cap_fits u v (tree) B)
    (fun x => g x.join)
  simp only [Source.consume_cap,Option.join_some] at h
  exact h.trans (Source.cap_law u v g (tree) B)

theorem compact_law (g : report → ℝ) :
    (𝔼 t, g (readBits size t).join) =
      𝔼 b : Bits slack m, 𝔼 t : Retry.Tape coins n, g ((program a seed A slack m n N d L b t).run p) :=
  (Source.consume_law cc pc _ _ (requests_fit a seed A slack m n N d L p)
    (fun z => g z.join)).trans (requests_law a seed A slack m n N d L p g)

theorem compact_support (B : ℕ) (t : Word B) (x : report) (out : readBits B t = some x) :
    ∃ b : Bits slack m, ∃ z : Retry.Tape coins n, (program a seed A slack m n N d L b z).run p = x := by
  have hit : Lazy.Reachable x (tree) := by
    unfold compact at out
    generalize (tree) = q at out ⊢
    induction q generalizing B with
    | finish y => exact Option.some.inj out
    | coin next ih | packet next ih =>
      rw [Source.consume] at out
      split at out
      · exact ⟨_,ih _ _ _ out⟩
      · contradiction
  have pos := (Lazy.reach_law u v _ _).2 hit
  rw [requests_law] at pos
  by_contra found
  push Not at found
  simp only [indicator,found,ite_false,Fintype.expect_const,lt_self_iff_false] at pos

theorem compact_profile :
    2^158 < reserve 16 (2^142) 3 (2^147) ∧ reserve 16 (2^142) 3 (2^147) < 2^159 ∧
    2^157 * reserve 16 (2^142) 3 (2^147) < width 16 (2^142) (2^142) (2^20) 3 := by
  decide +kernel

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
