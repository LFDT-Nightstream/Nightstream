import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaSlice
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StageMean

/-! # The first clean return to the same initial visit, with repeated gamma counted as failure -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open HistoryFoldCollision
open CheckpointInitialBlock (rawInput absorbedOps)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointRestoredInitial (withGamma)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (n : ℕ) (p : World) (t : Retry.Tape E n)

noncomputable def selected := paidKey a seed A (fun _ => True) (absorbedOps a seed)

noncomputable def retryAt (k : VisitKey) : Option E × ℕ :=
  if FreshProfile k.2 k.1 (profile p k.1) then
    distinctReturn (gammaAt k.1 p)
      (Retry.search (trial (fun q => reached (selected a seed A) q k) k.1 p) n t)
  else (none,0)

noncomputable def attempt : Option E × ℕ :=
  match selected a seed A p with
  | some k => retryAt a seed A n p t k
  | none => (none,0)

theorem hard_limit : (attempt a seed A n p t).2 ≤ n := by
  unfold attempt
  split
  · unfold retryAt
    split
    · exact HistoryRawWork.search_le _ n t
    · exact Nat.zero_le _
  · exact Nat.zero_le _

theorem select_iff (k : VisitKey) :
    selected a seed A p = some k ↔ ∃ r, result A (environment a seed p) = some r ∧
      ¬escape a seed A p ∧ visitKey a seed A p (rawInput a seed r.1 p) = k := by
  rw [selected,paidKey,Option.map_eq_some_iff]
  simp only [accepted_event,true_and]
  exact exists_congr fun _ => ⟨fun h => ⟨h.1.2,h.1.1,h.2⟩,fun h => ⟨⟨h.2.1,h.1⟩,h.2.2⟩⟩

theorem returned (g : E) (hit : (attempt a seed A n p t).1 = some g) :
    ∃ r, result A (environment a seed p) = some r ∧ ¬escape a seed A p ∧
      let x := rawInput a seed r.1 p
      let q := edit x p g
      ∃ s, result A (environment a seed q) = some s ∧ ¬escape a seed A q ∧
        RoK.Agrees q (visitKey a seed A p x).2 ∧ rawInput a seed s.1 q = x ∧
        visitKey a seed A q (rawInput a seed s.1 q) = visitKey a seed A p x ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) ∧
        (statement a seed r.1 = statement a seed s.1 ∨
          CheckpointTerminalRows.DigestCollision a seed r.1 s.1) := by
  unfold attempt at hit
  cases sel : selected a seed A p with
  | none => simp [sel] at hit
  | some k =>
    rw [sel] at hit
    change (retryAt a seed A n p t k).1 = _ at hit
    unfold retryAt at hit
    split at hit
    · rename_i good
      obtain ⟨r,one,clean,rfl⟩ := (select_iff a seed A p k).mp sel
      let x := rawInput a seed r.1 p
      let key := visitKey a seed A p x
      let q := edit x p g
      have read := Option.filter_eq_some_iff.mp hit
      have found : selected a seed A q = some key := of_decide_eq_true
        (CheckpointBlockChosen.search_read (trial (fun w => reached (selected a seed A) w key) x p) n t g read.1)
      obtain ⟨s,two,other,same⟩ := (select_iff a seed A q key).mp found
      have addr : rawInput a seed s.1 q = x := congrArg Prod.fst same
      refine ⟨r,one,clean,s,two,other,?_,addr,same,?_,visit_match a seed A p r q s one two clean other same.symm⟩
      · change RoK.Agrees q key.2
        rw [← same]
        exact visit_agrees a seed A q _ (visit_original a seed A q s two)
      · let base : CheckpointInitialResample.Completion key.2 x (profile p x) :=
          ⟨p,(retain a seed A p r one clean).1,rfl⟩
        change FreshProfile key.2 x (profile p x) at good
        have eq : q = (withGamma good base g).val := edit_eq good base g
        change let c := ch a seed (leafOracle a seed p) r.1
               let d := ch a seed (leafOracle a seed q) s.1
               d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g
        rw [eq] at addr ⊢
        have facts := CheckpointRestoredInitial.gamma_challenges good a seed base g r.1 s.1 rfl addr
        refine ⟨facts.2.1,facts.2.2.1,facts.2.2.2,?_⟩
        have prev : (ch a seed (leafOracle a seed p) r.1).γ = gammaAt x p :=
          (CheckpointRestoredInitial.file_challenges good a seed r.1 base rfl).2.2
        rw [prev]
        exact of_decide_eq_true read.2
    · contradiction

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
