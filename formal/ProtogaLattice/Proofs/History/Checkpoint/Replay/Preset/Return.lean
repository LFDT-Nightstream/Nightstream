import ProtogaLattice.Proofs.History.Checkpoint.Replay.Setup.Fold

/-!
# Duplex re-entry into a preset permutation table
-/

namespace ProtogaLattice.Exec.IVC.CheckpointPresetReturn

open CheckpointPermutation CheckpointBlockExposure OracleComp OracleSpec RoK Finset
open scoped Classical
local notation "q" => Params.v1Modulus
abbrev History := List (Block × Block)
abbrev Capacity := Fin 4 → Fin q
attribute [local irreducible] Params.v1Modulus

def touches {α : Type} (p : Equiv.Perm Block) (A : _root_.OracleComp PermSpec α) (preset : History) : Prop :=
  ∃ e ∈ runLog (answers p) A, e.1 ∉ dom preset ∧ e.2.2 ∈ (dom preset).image Prod.snd

private theorem adjacent_capacity (p : Equiv.Perm Block) (pre : History) (x y : Block × Block)
    (tail : History) (base last : Block) (ds : List (Fin 12 → Fin q))
    (path : Duplex.Follows p base ds (pre ++ x :: y :: tail) last) : y.1.2 = x.2.2 := by
  induction pre generalizing base ds with
  | nil =>
    cases ds with
    | nil => contradiction
    | cons d ds =>
      cases ds with
      | nil => exact False.elim path.2.2
      | cons d' ds => exact (congrArg Prod.snd path.2.2.1 : y.1.2 = (x.2.1 + d', x.2.2).2)
  | cons e pre ih =>
    cases ds with
    | nil => contradiction
    | cons d ds => exact ih e.2 ds path.2.2

theorem of_duplex_crossing {α : Type} (p : Equiv.Perm Block) (A : _root_.OracleComp PermSpec α)
    (preset : History) (root : Capacity) (ops : List (SpongeOp (Fin q)))
    (pre tail : History) (x y : Block × Block)
    (chain : (RoK.Duplex.run (r := 12) root ops).trace p = pre ++ x :: y :: tail)
    (logged : ⟨x.1,x.2⟩ ∈ runLog (answers p) A) (outside : x.1 ∉ dom preset) (inside : y.1 ∈ dom preset) :
    touches p A preset := by
  have path := Duplex.follows_run (r := 12) p root ops
  rw [chain] at path
  exact ⟨⟨x.1,x.2⟩,logged,outside,mem_image.mpr ⟨y.1,inside,adjacent_capacity p pre x y tail _ _ _ path⟩⟩

private def targets (caps : Finset Capacity) (_ : History) (_ : PermQuery Block) : Finset Block :=
  univ.filter fun b => b.2 ∈ caps

private theorem hit_of_touch {α : Type} (p : Equiv.Perm Block) (caps : Finset Capacity)
    (A : _root_.OracleComp PermSpec α) (h : History)
    (hit : ∃ e ∈ runLog (answers p) A, e.1 ∉ dom h ∧ e.2.2 ∈ caps) :
    PermEscapes (targets caps) (forward A) h p := by
  induction A using OracleComp.inductionOn generalizing h with
  | pure a => simp [runLog_pure] at hit
  | query_bind x next ih =>
    rw [runLog_query_bind] at hit
    obtain ⟨e,mem,fresh,good⟩ := hit
    change (¬ PermQuery.Known h (.inl x) ∧ p x ∈ targets caps h (.inl x)) ∨ _
    rcases List.mem_cons.mp mem with eq | later
    · subst e
      exact .inl ⟨by simpa [PermQuery.Known,dom] using fresh,mem_filter.mpr ⟨mem_univ _,good⟩⟩
    · by_cases same : e.1 = x
      · have reply : e.2 = p x := by
          have recorded : (Sum.inl e.1, e.2) ∈ (forward (next (p x))).trace (PermQuery.answer p) := by
            rw [forward_trace]
            exact List.mem_map.mpr ⟨e,later,rfl⟩
          exact (RoK.OracleComp.eq_of_mem_trace recorded).trans (congrArg p same)
        exact .inl ⟨by simpa [PermQuery.Known,dom,same] using fresh,mem_filter.mpr ⟨mem_univ _,reply ▸ good⟩⟩
      · right
        apply ih (p x) ((x,p x)::h)
        exact ⟨e,later,by simpa [dom,same] using fresh,good⟩

theorem completions {α : Type} (preset : History) (ref : Equiv.Perm Block) (consistent : Agrees ref preset)
    (A : _root_.OracleComp PermSpec α) (N : ℕ) (budget : (forward A).QueryBound N) :
    ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ touches p A preset).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
    permEscapeSum (fun _ => ((dom preset).image Prod.snd).card * q^12) (Fintype.card Block) (dom preset).card N := by
  classical
  let caps := (dom preset).image Prod.snd
  have positive : 0 < (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card :=
    card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩
  apply (div_le_iff₀ (by exact_mod_cast positive)).mpr
  apply le_trans _ (card_permEscapes_le_of_agrees (targets caps) _ _ budget preset)
  · apply Nat.cast_le.mpr
    apply card_le_card
    intro p hp
    obtain ⟨ok,hit⟩ := (mem_filter.mp hp).2
    exact mem_filter.mpr ⟨mem_univ _,ok,hit_of_touch p caps A preset hit⟩
  · intro h t _
    change (univ.filter fun b : Block => b.2 ∈ caps).card ≤ _
    rw [card_filter_snd_mem]
    simp [caps,Nat.mul_comm]

open AdaptiveFoldGame CheckpointChosenApplication CheckpointHistoryReplay

theorem setup_experiment (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
    (preset : CheckpointPresetReturn.History) (ref : Equiv.Perm Block)
    (consistent : Agrees ref preset) (z : Kind14History.Seed) (allowance : ℕ)
    (history : CheckpointCheckedSeeded.Coins schedule attempts) (attack : Raw) (S : ℕ) (bounded : attack.QueryBound S) :
    let A := CheckpointSetupFold.experiment z allowance schedule cap attempts history attack
    let N := S + (S + ∑ j ∈ Finset.range 64, attempts j * cap j) + (allowance + 330)
    ((Finset.univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ CheckpointPresetReturn.touches p A preset).card : ℚ) /
      (Finset.univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
      permEscapeSum (fun _ => ((dom preset).image Prod.snd).card * Params.v1Modulus^12)
        (Fintype.card Block) (dom preset).card N :=
  CheckpointPresetReturn.completions preset ref consistent _ _
    (CheckpointSetupFold.experiment_calls z allowance schedule cap attempts history attack S bounded)
end ProtogaLattice.Exec.IVC.CheckpointPresetReturn
