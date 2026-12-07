import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.GroupDensity

/-!
# Size of a complete terminal extraction certificate

Akita Lemma 10.28 (ePrint 2026/1983).
A receipt is a distinct challenge tuple with a matching checked reply from the fixed function.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReceipts

open AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalUniform AkitaTerminalColumns
open AkitaTerminalCheck CompressedArgument RoK Finset Fintype

noncomputable def receiptSet (f : Fixed) (budget : ℕ) (C : Finset Ring) (p : ScalarPath) : Finset GroupPath := by
  classical
  exact (piFinset fun _ : Fin 5 => C).filter fun c =>
    ∃ u, f.reply p.1 p.2 c = some u ∧ u.Checked budget ∧ u.reply.challenges = c

theorem axis_count {α : Type*} (n : ℕ) (S : Finset (Fin n → α)) (live : S.Nonempty)
    (axes : ∀ i, ∃ u ∈ S, ∃ v ∈ S, u i ≠ v i ∧ ∀ j, j≠i → u j=v j) : n+1 ≤ S.card := by
  classical
  induction n with
  | zero => exact card_pos.mpr live
  | succ n ih =>
    let drop := fun (u : Fin (n+1) → α) (j : Fin n) => u j.succ
    obtain ⟨u,hu,v,hv,atZero,agree⟩ := axes 0
    have smaller : (S.image drop).card < S.card := by
      apply lt_of_le_of_ne card_image_le
      intro eqn
      have same := (card_image_iff.mp eqn) hu hv (funext (fun j => agree j.succ (Fin.succ_ne_zero j)))
      exact atZero (congrFun same 0)
    have lower := ih (S.image drop) (live.image _) (fun i => by
      obtain ⟨a,ha,b,hb,diff,outside⟩ := axes i.succ
      exact ⟨drop a,mem_image.mpr ⟨a,ha,rfl⟩,drop b,mem_image.mpr ⟨b,hb,rfl⟩,
        diff,fun j neq => outside j.succ (fun eqn => neq (Fin.succ_injective _ eqn))⟩)
    omega

theorem six_receipts (f : Fixed) (budget : ℕ) (C : Finset Ring) (p : ScalarPath) (leaf : AkitaTerminalSources.Family)
    (ok : Leaf f budget C p.1 p.2 leaf) : 6 ≤ (receiptSet f budget C p).card := by
  classical
  have left (k : Fin 5) : (leaf k).left.reply.challenges ∈ receiptSet f budget C p :=
    mem_filter.mpr ⟨mem_piFinset.mpr (fun i => (ok.allowed k i).1),_,ok.leftReply k,(ok.checked k).left,rfl⟩
  have right (k : Fin 5) : (leaf k).right.reply.challenges ∈ receiptSet f budget C p :=
    mem_filter.mpr ⟨mem_piFinset.mpr (fun i => (ok.allowed k i).2),_,ok.rightReply k,(ok.checked k).right,rfl⟩
  exact axis_count 5 _ ⟨_,left 0⟩ (fun k => ⟨_,left k,_,right k,(ok.checked k).different,(ok.checked k).outside⟩)

theorem two_receipts (f : Fixed) (budget : ℕ) (C : Finset Ring) (p : ScalarPath) (leaf : AkitaTerminalSources.Family)
    (ok : Leaf f budget C p.1 p.2 leaf) : 2 ≤ (receiptSet f budget C p).card :=
  (by decide : 2 ≤ 6).trans (six_receipts f budget C p leaf ok)

theorem full_receipt_bound (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) (ok : Extracted f budget S C) :
    516560652 ≤ ∑ p ∈ S ×ˢ paths S, (receiptSet f budget C p).card := by
  classical
  obtain ⟨eta,T,leaves,_,_,_,ne,inS,sizes,valid,_⟩ := ok
  let counts (e : E) := ∑ r ∈ paths S, (receiptSet f budget C (e,r)).card
  have countAt (k : Bool) : 6*3^16 ≤ counts (eta k) := by
    let desc := (T k).allPaths
    have subset : desc ⊆ paths S := by
      intro r mem
      exact mem_piFinset.mpr fun i => (sizes k i _).1 (((T k).mem_allPaths r).mp mem i)
    have size : desc.card = 3^16 := (T k).allPaths_card 3 (fun i pre => (sizes k i pre).2)
    calc
      6*3^16 = ∑ _ ∈ desc, 6 := by simp [size,Nat.mul_comm]
      _ ≤ ∑ r ∈ desc, (receiptSet f budget C (eta k,r)).card := by
        apply sum_le_sum
        intro r hr
        exact six_receipts _ _ _ _ _ (valid ⟨k,⟨r,((T k).mem_allPaths r).mp hr⟩⟩)
      _ ≤ counts (eta k) := sum_le_sum_of_subset subset
  rw [sum_product]
  have subset : ({eta false,eta true} : Finset E) ⊆ S := by
    intro e h
    rcases mem_insert.mp h with eqn | one
    · exact eqn ▸ inS false
    · exact mem_singleton.mp one ▸ inS true
  have sum := Finset.sum_le_sum_of_subset (f := counts) subset
  rw [sum_pair ne] at sum
  have lo := countAt false
  have hi := countAt true
  change 516560652 ≤ ∑ e ∈ S, counts e
  omega

theorem receipt_bound (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring) (ok : Extracted f budget S C) :
    172186884 ≤ ∑ p ∈ S ×ˢ paths S, (receiptSet f budget C p).card :=
  (by decide : 172186884 ≤ 516560652).trans (full_receipt_bound f budget S C ok)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReceipts
