import ProtogaLattice.Proofs.Compression.Akita.Pool.Shared.Table
import ProtogaLattice.Proofs.Security.Oracle.FilteredPoolCount
import ProtogaLattice.Proofs.Security.Oracle.Collision

/-!
# Expected number of independent raw pool messages up to a retry cap
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSharedPoolCost

open AkitaRecursiveGroups AkitaSharedPool Finset

theorem enough (g : Group) (n : ℕ) (m : Message g n) : (g.decodePool n m.toList).isSome ↔
    g.count ≤ ((split g n m).2.toList.filter (valid g.shell)).length := by
  let xs := (split g n m).2.toList
  let ys := xs.filterMap (decode g.shell)
  have size : ys.length = (xs.filter (valid g.shell)).length := by
    change (xs.filterMap (decode g.shell)).length = (xs.filter fun c => (decode g.shell c).isSome).length
    rw [List.length_filterMap_eq_countP,List.countP_eq_length_filter]
  constructor
  · intro ok
    have read := (decoded_message g n m _).mp (Option.eq_some_of_isSome ok)
    exact (show g.count ≤ ys.length by simpa only [Vector.length_toList] using read.length_le).trans_eq size
  · intro fit
    have room : g.count ≤ ys.length := fit.trans_eq size.symm
    let out : Vector Support g.count := ⟨(ys.take g.count).toArray,by simp [Nat.min_eq_left room]⟩
    exact Option.isSome_of_eq_some ((decoded_message g n m out).mpr (by simpa [out,ys,xs] using List.take_prefix g.count ys))

abbrev Filled (g : Group) (n : ℕ) :=
  {pool : Fin n → Code g.shell // g.count ≤ ((List.ofFn pool).filter (valid g.shell)).length}

theorem words_of_get {α : Type*} {n : ℕ} (v : Vector α n) : List.ofFn v.get = v.toList :=
  (Vector.toList_ofFn (f := v.get)).symm.trans (congrArg Vector.toList (asVector.apply_symm_apply v))

def acceptedEquiv (g : Group) (n : ℕ) : Success g n ≃ Padding g n × Filled g n where
  toFun m := ⟨(split g n m.val).1,⟨(split g n m.val).2.get,by
    rw [words_of_get]; exact (enough g n m.val).mp m.property⟩⟩
  invFun p := ⟨(split g n).symm (p.1,Vector.ofFn p.2.val), (enough g n _).mpr (by simpa only
    [Equiv.apply_symm_apply,Vector.toList_ofFn] using p.2.property)⟩
  left_inv m := Subtype.ext (by
    change (split g n).symm (((split g n m.val).1, Vector.ofFn ((split g n m.val).2.get))) = m.val
    rw [show Vector.ofFn ((split g n m.val).2.get) = (split g n m.val).2 from asVector.apply_symm_apply _]
    simp)
  right_inv p := Prod.ext (by simp) (Subtype.ext (by funext i; simp [Vector.get]))

noncomputable def successfulWords (s : Shell) (n k : ℕ) : ℕ :=
  RoK.FilteredPool.filled (2^s.width) (Nat.card (Symbol s)) n k

theorem success_count (g : Group) (n : ℕ) :
    Nat.card (Success g n) = 2^(8*g.messageBytes n-g.shell.width*n) * successfulWords g.shell n g.count := by
  classical
  have num := RoK.FilteredPool.filled_count (valid g.shell) n g.count
  have eqn : Nat.card (Filled g n) = successfulWords g.shell n g.count := by
    rw [Nat.card_eq_fintype_card,Fintype.card_subtype,successfulWords,Nat.card_eq_fintype_card,Fintype.card_subtype]
    exact num.trans (by simp [Code,valid]; rfl)
  rw [Nat.card_congr (acceptedEquiv g n),Nat.card_prod,eqn,Nat.card_fin]

def pass (g : Group) (n : ℕ) (w : Fin (256^(g.messageBytes n))) : Bool :=
  (g.decodePool n (((AkitaPooledBytes.wordEquiv _).symm w).toList)).isSome

theorem pass_count (g : Group) (n : ℕ) :
    (univ.filter fun w => pass g n w).card = Nat.card (Success g n) := by
  classical
  let transfer : Success g n ≃ {w // pass g n w} := (AkitaPooledBytes.wordEquiv (g.messageBytes n)).subtypeEquiv
    (p := fun m => (g.decodePool n m.toList).isSome) (q := fun w => pass g n w) (fun m => by simp [pass])
  rw [Nat.card_congr transfer,Nat.card_eq_fintype_card,Fintype.card_subtype]

def meanDraws (g : Group) (n cap : ℕ) : ℚ :=
  (∑ w : Fin cap → Fin (256^(g.messageBytes n)), (RoK.searchCost (fun x => pass g n x = true) w : ℕ) : ℕ) /
    ((256^(g.messageBytes n) : ℕ) : ℚ)^cap

theorem retry_cost (g : Group) (n cap : ℕ) (room : g.count ≤ n) (t : Vector (Symbol g.shell) g.count) :
    meanDraws g n cap ≤ ((256^(g.messageBytes n) : ℕ) : ℚ) / Nat.card (Success g n) := by
  classical
  let total := 256^(g.messageBytes n)
  have good : 0 < Nat.card (Success g n) := by
    let _ : Finite (Message g n) := Finite.of_injective _ (AkitaPooledBytes.wordEquiv _).injective
    obtain ⟨⟨x⟩,_⟩ := Nat.card_pos_iff.mp (fiber_pos g n room t)
    exact Nat.card_pos_iff.mpr ⟨⟨⟨x.val,Option.isSome_of_eq_some x.property⟩⟩,inferInstance⟩
  have bound := RoK.mul_sum_searchCost_le (fun x => pass g n x = true) (univ : Finset (Fin total)) cap
  rw [pass_count,Fintype.piFinset_univ,card_univ,Fintype.card_fin] at bound
  have h : (0 : ℚ) < total := by dsimp [total]; positivity
  unfold meanDraws
  rw [div_le_div_iff₀ (pow_pos h cap) (by exact_mod_cast good)]
  rw [Nat.mul_comm,pow_succ'] at bound
  exact_mod_cast bound

end ProtogaLattice.Exec.IVC.Lane.AkitaSharedPoolCost
