import ProtogaLattice.Proofs.Transcript.Duplex.Trace

/-! # Recovering sponge operations from the clear-rate blocks of a fixed schedule -/

namespace ProtogaLattice.RoK.Duplex.Layout

universe u

variable {F : Type*} [AddLeftCancelMonoid F] {r c : ℕ}

inductive Atom (F : Type*)
  | write (x : F)
  | mark
  | read

def atomShape : Atom F → Atom Unit
  | .write _ => .write ()
  | .mark => .mark
  | .read => .read

def cleared (s : DState F r c) : DState F r c :=
  ⟨clearRate s.block, 0, 0⟩

def stepAtom (s : DState F r c) : Atom F → Option (Fin r → F) × DState F r c
  | .write x =>
    if s.absorbPos = Fin.last r then
      (some s.block.1, addAt {cleared s with squeezePos := s.squeezePos} x)
    else (none, addAt s x)
  | .read =>
    if s.squeezePos = Fin.last r then (some s.block.1, (readAt (cleared s)).2)
    else (none, (readAt s).2)
  | .mark => (none,{s with squeezePos := Fin.last r})

def observed (s : DState F r c) : List (Atom F) → List (Fin r → F)
  | [] => [s.block.1]
  | x::xs =>
    let (head,t) := stepAtom s x
    head.toList ++ observed t xs

def firstRate (s : DState F r c) : List (Atom F) → (Fin r → F)
  | [] => s.block.1
  | x::xs =>
    let (head,t) := stepAtom s x
    head.getD (firstRate t xs)

theorem firstRate_eq (s : DState F r c) (xs : List (Atom F)) :
    (observed s xs).head? = some (firstRate s xs) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    simp only [observed,firstRate]
    cases h : stepAtom s a with
    | mk head t =>
      cases head <;> simp [ih]

theorem stable_slot (s : DState F r c) (xs : List (Atom F)) (i : Fin r)
    (before : i.val < s.absorbPos.val) : firstRate s xs i = s.block.1 i := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    cases a with
    | mark => exact ih _ before
    | read =>
      simp only [firstRate,stepAtom]
      split
      · rfl
      · unfold readAt
        split <;> exact ih _ before
    | write x =>
      simp only [firstRate,stepAtom]
      split
      · rfl
      · unfold addAt
        split
        next fits =>
          let j : Fin r := ⟨s.absorbPos.val,fits⟩
          have ne : i ≠ j := fun eq => (Nat.ne_of_lt before) (congrArg Fin.val eq)
          simp only [Option.getD_none]
          rw [ih _ (by simp; omega)]
          exact Function.update_of_ne ne _ _
        next _ => exact ih s before

theorem rate_write (s : DState F r c) (xs : List (Atom F)) (x : F) (room : s.absorbPos.val < r) :
    firstRate (addAt s x) xs ⟨s.absorbPos.val,room⟩ = s.block.1 ⟨s.absorbPos.val,room⟩ + x := by
  simp only [addAt,dite_eq_left room]
  rw [stable_slot _ _ _ (by simp)]
  exact Function.update_self _ _ _

theorem observed_inj (positive : 0 < r) (s : DState F r c) (xs ys : List (Atom F))
    (shape : xs.map atomShape = ys.map atomShape)
    (same : observed s xs = observed s ys) : xs = ys := by
  induction xs generalizing s ys with
  | nil => cases ys <;> simp_all
  | cons a xs ih =>
    cases ys with
    | nil => simp at shape
    | cons b ys =>
      obtain ⟨head,tail⟩ := List.cons.inj shape
      cases a <;> cases b <;> simp only [atomShape,reduceCtorEq] at head
      case mark.mark =>
        exact congrArg (List.cons .mark) (ih _ _ tail same)
      case read.read =>
        have eq : observed (stepAtom s .read).2 xs = observed (stepAtom s .read).2 ys :=
          List.append_cancel_left same
        exact congrArg (List.cons .read) (ih _ _ tail eq)
      case write.write x y =>
        have xy : x = y := by
          by_cases full : s.absorbPos = Fin.last r
          · have eq : observed (addAt {cleared s with squeezePos := s.squeezePos} x) xs =
                observed (addAt {cleared s with squeezePos := s.squeezePos} y) ys := by
              simp only [observed,stepAtom,full,ite_true,Option.toList_some,List.cons_append,List.nil_append] at same
              exact (List.cons.inj same).2
            let t := {cleared s with squeezePos := s.squeezePos}
            have room : t.absorbPos.val < r := positive
            have current := congrArg List.head? eq
            rw [firstRate_eq,firstRate_eq,Option.some.injEq] at current
            have atSlot := congrFun current ⟨t.absorbPos.val,room⟩
            rw [rate_write t xs x room,rate_write t ys y room] at atSlot
            exact add_left_cancel atSlot
          · have room : s.absorbPos.val < r := by
              have upper := s.absorbPos.isLt
              have avoid : s.absorbPos.val ≠ r := fun eq => full (Fin.ext eq)
              omega
            have eq : observed (addAt s x) xs = observed (addAt s y) ys := by
              simpa only [observed,stepAtom,ite_eq_right full,Option.toList_none,List.nil_append] using same
            have current := congrArg List.head? eq
            rw [firstRate_eq,firstRate_eq,Option.some.injEq] at current
            have atSlot := congrFun current ⟨s.absorbPos.val,room⟩
            rw [rate_write s xs x room,rate_write s ys y room] at atSlot
            exact add_left_cancel atSlot
        subst y
        have eq : observed (stepAtom s (.write x)).2 xs = observed (stepAtom s (.write x)).2 ys :=
          List.append_cancel_left same
        exact congrArg (List.cons (.write x)) (ih _ _ tail eq)


def atomProg (s : DState F r c) : Atom F → BlockComp F r c (DState F r c)
  | .write x => absorbOne s x
  | .mark => pure {s with squeezePos := Fin.last r}
  | .read => Prod.snd <$> squeezeOne s

def execAtoms (s : DState F r c) (xs : List (Atom F)) := xs.foldlM atomProg s

theorem atom_run (s : DState F r c) (a : Atom F) :
    (atomProg s a).run clearRate = (stepAtom s a).2 := by
  cases a with
  | mark => rfl
  | write => by_cases h : s.absorbPos = Fin.last r <;> simp [atomProg,stepAtom,absorbOne,cleared,h]; rfl
  | read => by_cases h : s.squeezePos = Fin.last r <;> simp [atomProg,stepAtom,squeezeOne,cleared,h]; rfl

theorem atom_trace (s : DState F r c) (a : Atom F) :
    ((atomProg s a).trace clearRate).map (fun e => e.1.1) = (stepAtom s a).1.toList := by
  cases a with
  | mark => rfl
  | write => by_cases h : s.absorbPos = Fin.last r <;> simp [atomProg,stepAtom,absorbOne,h]; rfl
  | read => by_cases h : s.squeezePos = Fin.last r <;> simp [atomProg,stepAtom,squeezeOne,h]; rfl

theorem observed_eq (s : DState F r c) (xs : List (Atom F)) :
    observed s xs = ((execAtoms s xs).trace clearRate).map (fun e => e.1.1) ++
      [((execAtoms s xs).run clearRate).block.1] := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    simp only [observed,execAtoms,List.foldlM_cons,OracleComp.bind_eq,OracleComp.trace_bind,OracleComp.run_bind,
      List.map_append,List.append_assoc,atom_run,atom_trace]
    exact congrArg ((stepAtom s a).1.toList ++ ·) (ih (stepAtom s a).2)

def compileOp : SpongeOp F → List (Atom F)
  | .absorb xs => xs.map Atom.write ++ [.mark]
  | .squeeze n => List.replicate n .read

def compile (ops : List (SpongeOp F)) := ops.flatMap compileOp

theorem bind_assoc_atom {T V : Type*} {α β γ : Type u} (P : OracleComp T V α) (f : α → OracleComp T V β)
    (g : β → OracleComp T V γ) : (P >>= f) >>= g = P >>= (fun x => f x >>= g) := by
  induction P with
  | pure => rfl
  | query _ _ ih =>
    change OracleComp.query _ _ = OracleComp.query _ _
    congr
    funext x
    exact ih x

theorem exec_write (s : DState F r c) (xs : List F) :
    execAtoms s (xs.map Atom.write) = xs.foldlM absorbOne s := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons,execAtoms,List.foldlM_cons,atomProg]
    exact congrArg (fun f => absorbOne s x >>= f) (funext ih)

theorem map_bind_atom {T V : Type*} {α β : Type u} (f : α → β) (x : OracleComp T V α) :
    f <$> x = (x >>= fun a => pure (f a)) := rfl

theorem exec_read (s : DState F r c) (n : ℕ) :
    execAtoms s (List.replicate n .read) = (fun x => x.2) <$> squeeze s n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [execAtoms,List.replicate_succ,List.foldlM_cons,atomProg,squeeze,
      map_bind_atom,bind_assoc_atom]
    exact congrArg (fun f => squeezeOne s >>= f) (funext fun a => ih a.2)

theorem fold_atom_append (s : DState F r c) (xs ys : List (Atom F)) :
    execAtoms s (xs++ys) = (execAtoms s xs >>= fun t => execAtoms t ys) := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    simp only [execAtoms,List.cons_append,List.foldlM_cons,bind_assoc_atom]
    exact congrArg (fun k => atomProg s a >>= k) (funext ih)

theorem exec_one (s : DState F r c) (op : SpongeOp F) :
    execAtoms s (compileOp op) = (fun x => x.1) <$> step (s,[]) op := by
  cases op with
  | absorb xs =>
    rw [compileOp,fold_atom_append,exec_write]
    simp only [step,absorb,map_bind_atom,bind_assoc_atom]
    rfl
  | squeeze n =>
    rw [compileOp,exec_read]
    simp only [step,map_bind_atom,bind_assoc_atom]
    rfl


theorem exec_ops (acc : DState F r c × List F) (ops : List (SpongeOp F)) :
    execAtoms acc.1 (compile ops) = (fun (p : DState F r c × List F) => p.1) <$> (ops.foldlM (step (F := F) (r := r) (c := c)) acc) := by
  induction ops generalizing acc with
  | nil => rfl
  | cons op ops ih =>
    unfold compile
    rw [List.flatMap_cons,fold_atom_append]
    change (execAtoms acc.1 (compileOp op) >>= fun t => execAtoms t (compile ops)) = _
    simp only [List.foldlM_cons,map_bind_atom,bind_assoc_atom]
    have head : execAtoms acc.1 (compileOp op) =
        (@Prod.fst (DState F r c) (List F)) <$> step acc op := by
      cases acc; cases op <;> exact exec_one _ _
    rw [head,map_bind_atom,bind_assoc_atom]
    exact congrArg (fun f => step acc op >>= f) (funext ih)

omit [AddLeftCancelMonoid F] in
theorem compile_shape (ops : List (SpongeOp F)) :
    (compile ops).map atomShape = compile (ops.map SpongeOp.erase) := by
  induction ops with
  | nil => rfl
  | cons a as ih =>
    change ((compileOp a ++ compile as).map atomShape) = compileOp a.erase ++ compile (as.map SpongeOp.erase)
    rw [List.map_append,ih]
    cases a <;> simp [compileOp,atomShape,SpongeOp.erase,List.map_map,Function.comp_def]

omit [AddLeftCancelMonoid F] in
theorem compileOp_length (a : SpongeOp F) :
    (compileOp a).length = (compileOp a.erase).length := by
  cases a <;> simp [compileOp,SpongeOp.erase]

omit [AddLeftCancelMonoid F] in
theorem compile_inj {xs ys : List (SpongeOp F)} (shape : xs.map SpongeOp.erase = ys.map SpongeOp.erase)
    (same : compile xs = compile ys) : xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all
  | cons a xs ih =>
    cases ys with
    | nil => simp at shape
    | cons b ys =>
      obtain ⟨head,tail⟩ := List.cons.inj shape
      have len : (compileOp a).length = (compileOp b).length :=
        (compileOp_length a).trans ((congrArg (fun t => (compileOp t).length) head).trans (compileOp_length b).symm)
      change compileOp a ++ compile xs = compileOp b ++ compile ys at same
      have split := List.append_inj same len
      refine congrArg₂ List.cons ?_ (ih tail split.2)
      cases a <;> cases b <;> simp only [SpongeOp.erase,reduceCtorEq] at head
      case absorb.absorb x y =>
        apply congrArg SpongeOp.absorb
        have eq : x.map Atom.write = y.map Atom.write := List.append_cancel_right split.1
        exact (List.map_injective_iff.mpr (fun _ _ => Atom.write.inj)) eq
      case squeeze.squeeze n m => exact congrArg SpongeOp.squeeze (SpongeOp.squeeze.inj head)

theorem blocks_inj_same_schedule (positive : 0 < r) (root : Fin c → F)
    {xs ys : List (SpongeOp F)} (shape : xs.map SpongeOp.erase = ys.map SpongeOp.erase)
    (same : blocks (r := r) root xs = blocks (r := r) root ys) : xs = ys := by
  apply compile_inj shape
  apply observed_inj positive (init root)
  · rw [compile_shape,compile_shape,shape]
  · rw [observed_eq,observed_eq,exec_ops (init root,[]) xs,exec_ops (init root,[]) ys]
    simpa only [blocks,run,OracleComp.trace_map,OracleComp.run_map] using same

end ProtogaLattice.RoK.Duplex.Layout
