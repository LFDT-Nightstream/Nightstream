import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.OrbitLoss

/-!
# Reading work, pool and remaining bytes from one permutation trajectory
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolFields

open AkitaTerminalPool AkitaTerminalPoolOrbit RoK RoK.PermutationWalk Finset

abbrev Tape := Vector UInt8 (38*136)

def work (v : Tape) : Vector UInt8 8 := v.take 8

def message (v : Tape) : Raw :=
  ((v.drop 8).take 5112).cast (by rw [dimensions.2.2]; decide)

def unused (v : Tape) : Vector UInt8 48 := (v.drop (8+5112)).cast (by decide +kernel)

theorem fields_pack (v : Tape) : packed (work v) (message v) (unused v) = v := by
  apply Vector.toList_inj.mp
  rw [packed,cast_list,Vector.toList_append,Vector.toList_append]
  simp only [work,message,unused,cast_list,Vector.toList_take,Vector.toList_drop,List.append_assoc]
  rw [← List.drop_drop,List.take_append_drop,List.take_append_drop]

theorem unpack (w : Vector UInt8 8) (m : Raw) (u : Vector UInt8 48) :
    work (packed w m u) = w ∧ message (packed w m u) = m ∧ unused (packed w m u) = u := by
  refine ⟨Vector.toList_inj.mp ?_,Vector.toList_inj.mp ?_,Vector.toList_inj.mp ?_⟩
  · simp only [work,Vector.toList_take,packed,cast_list,Vector.toList_append,List.append_assoc]
    simpa only [Vector.length_toList] using List.take_left (l₁ := w.toList) (l₂ := m.toList++u.toList)
  · simpa only [message,cast_list,Vector.toList_take,Vector.toList_drop] using erase_work_tail w m u
  · simp only [unused,cast_list,Vector.toList_drop,packed,cast_list,Vector.toList_append]
    simpa only [List.length_append,Vector.length_toList,dimensions.2.2] using
      List.drop_left (l₁ := w.toList++m.toList) (l₂ := u.toList)

def tape (q : Equiv.Perm State) (x : State) : Tape := Vector.ofFn fun i =>
  ((outputs q x).get ⟨i.val/136,by have := i.isLt; omega⟩).1 ⟨i.val%136,Nat.mod_lt _ (by decide)⟩

set_option maxRecDepth 8192 in
theorem observed (q : Equiv.Perm State) (x : State) :
    let v := tape q x
    walk q x 38 = trace (profile q x) (work v) (unused v) (message v) := by
  dsimp only
  have listed : List.ofFn (outputs q x).get = walk q x 38 := by
    rw [AkitaSharedPoolCost.words_of_get]; simp [outputs,Vector.toList]
  rw [← listed,trace]
  apply congrArg List.ofFn
  funext i
  refine Prod.ext ?_ rfl
  funext j
  simp only [rates,fields_pack,tape,Vector.getElem_ofFn]
  apply congrArg₂ (fun (a : Fin 38) (b : Fin 136) => ((outputs q x).get a).1 b) <;> apply Fin.ext <;> have := j.isLt <;> dsimp only <;> omega

theorem realized_iff (h : History) (x : State) (cs : Fin 38 → Capacity) (w : Vector UInt8 8)
    (u : Vector UInt8 48) (m : Raw) (q : Equiv.Perm State) :
    Realizes h x cs w u m q ↔ Agrees q h ∧ profile q x = cs ∧ work (tape q x) = w ∧
      message (tape q x) = m ∧ unused (tape q x) = u := by
  constructor
  · rintro ⟨hold,walked⟩
    have eqn := (observed q x).symm.trans walked
    have states := List.ofFn_injective eqn
    have caps : profile q x = cs := funext fun i => congrArg Prod.snd (congrFun states i)
    have packedEq : tape q x = packed w m u := by
      apply Vector.ext
      intro i hi
      let row : Fin 38 := ⟨i/136,by omega⟩
      let j : Fin 136 := ⟨i%136,Nat.mod_lt _ (by decide)⟩
      have byte := congrFun (congrArg Prod.fst (congrFun states row)) j
      have offset : i/136*136+i%136=i := by omega
      simpa only [rates,fields_pack,row,j,offset] using byte
    rw [packedEq]
    exact ⟨hold,caps,(unpack w m u).1,(unpack w m u).2⟩
  · rintro ⟨old,rfl,rfl,rfl,rfl⟩
    exact ⟨old,observed q x⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolFields
