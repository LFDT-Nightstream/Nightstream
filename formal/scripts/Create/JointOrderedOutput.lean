import scripts.Create.JointOrderedState

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open JointProgram
open Fin.CommRing
open private Builder Emit emit digest pack from scripts.Create.Joint
open private product orderedOutput from scripts.Create.JointOrdered
open private fresh valid split_run emit_iff bump Bits bitGates bitGates_iff emitRows emitRows_iff
  words_len publish publish_iff keeps_publish digest_sound from scripts.Create.JointLoweringProof
open private AuxRowsHold Chain Chain.mk Chain.next Chain.prev Chain.force Steps steps_emit steps_assert
  steps_list steps_bind steps_pure steps_digest steps_rows steps_publish from scripts.Create.JointComplete
open private value readBits pack_value from scripts.Create.JointRefinement
open private orderedState from scripts.Create.JointOrderedState

variable {z : Memory.Env} {a b : Builder} {onlyDefs : Bool}

private theorem steps_product (one : z 0 = 1) (x y : Linear) :
    Steps z onlyDefs (product x y) := by
  intro a b w run
  let g := Row.product x y (Lin.var (Builder.next a))
  have run' : ((emit g (some (Builder.next a))) >>= fun _ => pure (Lin.var (Builder.next a))).run
      (bump a) = .ok (w,b) := run
  obtain ⟨_,_,he,hp⟩ := split_run run'
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj hp)
  have p := steps_assert one _ _ he
  have prev := Chain.prev p
  refine Chain.mk ((Nat.le_succ _).trans (Chain.next p)) prev ?_
  intro _ n va db
  exact Chain.force (steps_emit (onlyDefs := true) one _ _ (fun _ => ⟨_,rfl,n⟩) he) rfl
    (n.trans (Nat.le_succ _)) va db

private theorem product_sound (one : z 0 = 1) (h : fresh z a) {x y out : Linear}
    (run : (product x y).run a = .ok (out,b)) :
    fresh z b ∧ (valid z b → valid z a ∧ out.eval z = x.eval z * y.eval z) := by
  let g := Row.product x y (Lin.var (Builder.next a))
  have run' : ((emit g (some (Builder.next a))) >>= fun _ => pure (Lin.var (Builder.next a))).run
      (bump a) = .ok (out,b) := run
  obtain ⟨_,_,he,hp⟩ := split_run run'
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj hp)
  obtain ⟨hb,eq⟩ := emit_iff one (show fresh z (bump a) from h) he
  rw [Row.product_holds] at eq
  exact ⟨hb,fun v => ⟨(eq.mp v).1,(eq.mp v).2.symm⟩⟩

private def complement (j : ℕ) : Linear := Lin.ofConst (natWord 1) - Lin.var j

private def products (bits : ℕ) (xs : List ℕ) (acc : Linear) : Emit Linear :=
  forIn xs acc fun i x => do pure (.yield (← product x (complement (bits + i))))

private theorem steps_products (one : z 0 = 1) (bits : ℕ) (xs : List ℕ) (acc : Linear) :
    Steps z onlyDefs (products bits xs acc) :=
  steps_list _ _ fun _ _ => steps_bind (steps_product one _ _) fun _ => steps_pure _

private theorem products_sound (one : z 0 = 1) (h : fresh z a) {bits : ℕ} {xs : List ℕ}
    {acc out : Linear} (run : (products bits xs acc).run a = .ok (out,b)) :
    fresh z b ∧ (valid z b → valid z a ∧
      out.eval z = acc.eval z * (xs.map fun i => 1 - z (bits+i)).prod) := by
  induction xs generalizing a acc with
  | nil =>
    simp only [products,List.forIn_nil,StateT.run_pure] at run
    obtain ⟨rfl,rfl⟩ := run
    exact ⟨h,by simp⟩
  | cons i xs ih =>
    simp only [products,List.forIn_cons,bind_assoc,pure_bind] at run
    obtain ⟨x,d,r,s⟩ := split_run run
    obtain ⟨hd,first⟩ := product_sound one h r
    obtain ⟨hb,rest⟩ := ih hd s
    refine ⟨hb,fun v => ?_⟩
    obtain ⟨vd,last⟩ := rest v
    obtain ⟨va,mid⟩ := first vd
    refine ⟨va,?_⟩
    simp only [last,mid,complement,Lin.eval_sub,Lin.eval_ofConst,natWord_one,Lin.eval_var,
      List.map_cons,List.prod_cons,mul_assoc]

private theorem zero_prod (xs : List F) (valid : ∀ x ∈ xs, IsBit x) :
    (xs.map fun x => 1 - x).prod = if ∀ x ∈ xs, x = 0 then 1 else 0 := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨bit,tail⟩ := List.forall_mem_cons.mp valid
    simp only [List.map_cons,List.prod_cons,ih tail,List.forall_mem_cons]
    rcases bit with h|h <;> simp [h]
    tauto

private theorem first_eval {bits : ℕ} (valid : Bits z bits 6) :
    (complement bits).eval z * ((List.range' 1 5).map fun i => 1 - z (bits+i)).prod =
      if value z bits 6 = 0 then 1 else 0 := by
  let xs := readBits z bits 6
  have good : ∀ i, IsBit (xs i) := fun i => valid _ i.isLt
  have zero : (∀ i, xs i = 0) ↔ value z bits 6 = 0 := by
    refine ⟨StepWitness.bitsNat_zero,fun h => ?_⟩
    have eq := Joint.canonical_bits good
    change bitsNat xs = 0 at h
    rw [h] at eq
    intro i
    rw [← eq]
    simp [natBits,bitWord]
  have eq := zero_prod (List.ofFn xs) (List.forall_mem_ofFn_iff.mpr good)
  simp only [List.forall_mem_ofFn_iff,zero] at eq
  simp only [complement,Lin.eval_sub,Lin.eval_ofConst,natWord_one,Lin.eval_var]
  exact eq

local instance : Inhabited Linear := ⟨0⟩

private def guards (xs : List ℕ) (prior initial before cont : Array Linear) (first : Linear) :
    Emit Unit :=
  forIn xs () fun i _ => do
    let (lhs,rhs) := selection prior[i]! cont[i]! (Lin.var (1 + i))
    emit (.product first lhs rhs)
    emit (.zeroProduct first (before[i]! - initial[i]!))
    pure (.yield ())

private theorem steps_guards (one : z 0 = 1) (xs : List ℕ)
    (prior initial before cont : Array Linear) (first : Linear) :
    Steps z false (guards xs prior initial before cont first) := by
  unfold guards
  refine steps_list _ _ fun _ _ => ?_
  exact steps_bind (steps_assert one _ _) fun _ =>
    steps_bind (steps_assert one _ _) fun _ => steps_pure _

private theorem guards_iff (one : z 0 = 1) (h : fresh z a) {xs : List ℕ}
    {prior initial before cont : Array Linear} {first : Linear}
    (run : (guards xs prior initial before cont first).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b ↔ valid z a ∧ ∀ i ∈ xs,
      first.eval z * (prior[i]!.eval z - cont[i]!.eval z) = z (1+i) - cont[i]!.eval z ∧
      (first.eval z = 0 ∨ before[i]!.eval z = initial[i]!.eval z)) := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  induction xs generalizing a with
  | nil =>
    simp only [guards,List.forIn_nil,StateT.run_pure] at run
    obtain ⟨_,rfl⟩ := run
    exact ⟨h,by simp⟩
  | cons i xs ih =>
    simp only [guards,List.forIn_cons,bind_assoc,pure_bind,selection] at run
    obtain ⟨_,d,r,s⟩ := split_run run
    obtain ⟨_,e,t,u⟩ := split_run s
    obtain ⟨hd,eqd⟩ := emit_iff one h r
    obtain ⟨he,eqe⟩ := emit_iff one hd t
    obtain ⟨hb,eqb⟩ := ih he u
    refine ⟨hb,?_⟩
    rw [eqb,eqe,eqd,Row.product_holds,Row.zeroProduct_holds]
    simp only [List.forall_mem_cons,Lin.eval_sub,Lin.eval_var,sub_eq_zero,and_assoc]

private def orderedEnd (start : ℕ) (initial terminal : Array Linear) : Emit Unit := do
  let out ← orderedOutput start initial terminal
  publish out

private def linkData (start : ℕ) (index : Linear) (boundary : Array Linear) :=
  linkWords (Endpoint.columns start 4) (Endpoint.columns (start + 4) 4) index boundary

private def linkStages (start : ℕ) (before after : Array Linear) : Emit Unit := do
  let bits := start + 8
  let index := pack bits 6
  emitRows (bitGates bits 6)
  let first ← products bits (List.range' 1 5) (complement bits)
  let cont ← digest Domain.link.tag (linkData start index before)
  guards (List.range 4) (Endpoint.columns start 4) (Endpoint.columns (start+4) 4) before cont first
  let out ← digest Domain.link.tag (linkData start (index + Lin.ofConst (natWord 1)) after)
  publish out

private theorem end_eq (start : ℕ) (before after : Array Linear) :
    orderedEnd start before after = linkStages start before after := by
  simp only [orderedEnd,orderedOutput,linkStages,Std.Legacy.Range.forIn_eq_forIn_range',
    bind_assoc]
  rfl

private theorem steps_orderedEnd (one : z 0 = 1) (start : ℕ) (initial terminal : Array Linear) :
    Steps z false (orderedEnd start initial terminal) := by
  rw [end_eq,linkStages]
  exact steps_bind (steps_rows one _) fun _ =>
    steps_bind (steps_products one _ _ _) fun _ =>
    steps_bind (steps_digest one _ _) fun _ =>
    steps_bind (steps_guards one _ _ _ _ _ _) fun _ =>
    steps_bind (steps_digest one _ _) fun _ => steps_publish one _

private def rootAt (z : Memory.Env) (start : ℕ) : Joint.Endpoints.Root :=
  fun i => z (start + i.val)

private theorem to_root (xs : Array Linear) (len : xs.size = 4) :
    ∃ x : Joint.Endpoints.Root, Endpoint.words z xs = List.ofFn x := by
  refine ⟨fun i => xs[i.val]!.eval z,?_⟩
  apply List.ext_getElem (by simp [Endpoint.words,len])
  intro i hi hj
  have lt : i < xs.size := by simpa [Endpoint.words] using hi
  simp only [Endpoint.words,List.getElem_map,Array.getElem_toList,List.getElem_ofFn,
    getElem!_pos xs i lt]

private theorem eval_at {xs : Array Linear} {x : Joint.Endpoints.Root}
    (eq : Endpoint.words z xs = List.ofFn x) (i : Fin 4) :
    xs[i.val]!.eval z = x i := by
  have len : xs.size = 4 := by rw [← words_len z,eq,List.length_ofFn]
  have lt : i.val < xs.size := by rw [len]; exact i.isLt
  have entry := congrArg (fun vs : List F => vs.getD i.val 0) eq
  rw [List.getD_eq_getElem _ _ (by simp [Endpoint.words,lt]), List.getD_eq_getElem _ _ (by simp)] at entry
  rw [getElem!_pos xs i.val lt]
  simpa only [Endpoint.words,List.getElem_map,Array.getElem_toList,List.getElem_ofFn] using entry

private theorem link_eval {start k : ℕ} {index : Linear} {xs : Array Linear}
    {x : Joint.Endpoints.Root} (eq : Endpoint.words z xs = List.ofFn x)
    (idx : index.eval z = natWord k) :
    Joint.digest Domain.link.tag (Endpoint.words z (linkData start index xs)) =
      List.ofFn (Joint.Ordered.link (rootAt z start) (rootAt z (start+4)) k x) := by
  rw [linkData,linkWords,Endpoint.words_append,Endpoint.words_append,Endpoint.words_append,
    Endpoint.words_columns,Endpoint.words_columns,eq,Joint.Ordered.link,Endpoint.digest_words]
  have e : Endpoint.words z #[index] = [natWord k] := by simp [Endpoint.words,idx]
  rw [e]
  rfl

private theorem selection_iff {start k : ℕ} {first : Linear} {before cont : Array Linear}
    {x : Joint.Endpoints.Root} (left : Endpoint.words z before = List.ofFn x)
    (flag : first.eval z = if k = 0 then 1 else 0)
    (hashed : Endpoint.words z cont =
      List.ofFn (Joint.Ordered.link (rootAt z start) (rootAt z (start+4)) k x)) :
    (∀ i ∈ List.range 4,
      first.eval z * ((Endpoint.columns start 4)[i]!.eval z - cont[i]!.eval z) =
        z (1+i) - cont[i]!.eval z ∧
      (first.eval z = 0 ∨ before[i]!.eval z = (Endpoint.columns (start+4) 4)[i]!.eval z)) ↔
    (k = 0 → x = rootAt z (start+4)) ∧
      rootAt z 1 = Joint.Ordered.input (rootAt z start) (rootAt z (start+4)) k x := by
  have fin (p : ℕ → Prop) : (∀ i ∈ List.range 4, p i) ↔ ∀ i : Fin 4, p i.val :=
    ⟨fun h i => h _ (List.mem_range.mpr i.isLt),fun h i hi => h ⟨i,List.mem_range.mp hi⟩⟩
  rw [fin]
  simp only [eval_at (Endpoint.words_columns z start 4),
    eval_at (Endpoint.words_columns z (start+4) 4),eval_at left,eval_at hashed,flag]
  by_cases h : k = 0
  · have ne : (1 : F) ≠ 0 := by decide
    simp only [h,Joint.Ordered.input,ite_true,one_mul,sub_left_inj,ne,false_or,
      true_implies,funext_iff,rootAt,forall_and]
    exact and_comm.trans (and_congr Iff.rfl (forall_congr' fun _ => eq_comm))
  · simp only [h,Joint.Ordered.input,ite_false,zero_mul,true_or,and_true,
      false_implies,true_and,funext_iff,rootAt]
    exact forall_congr' fun _ => eq_comm.trans sub_eq_zero

private theorem pack_next {bits : ℕ} (good : Bits z bits 6) :
    (pack bits 6 + Lin.ofConst (natWord 1)).eval z = natWord (value z bits 6 + 1) := by
  rw [Lin.eval_add,Lin.eval_ofConst,pack_value good,natWord_add]

private theorem orderedEnd_sound (one : z 0 = 1) (h : fresh z a)
    {start : ℕ} {initial terminal : Array Linear}
    (run : (orderedEnd start initial terminal).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b → valid z a ∧ (initial.size = 4 → terminal.size = 4 →
      orderedState z start (Endpoint.words z initial) (Endpoint.words z terminal))) := by
  rw [end_eq,linkStages] at run
  obtain ⟨_,b₁,r₁,run⟩ := split_run run
  obtain ⟨first,b₂,r₂,run⟩ := split_run run
  obtain ⟨cont,b₃,r₃,run⟩ := split_run run
  obtain ⟨_,b₄,r₄,run⟩ := split_run run
  obtain ⟨out,b₅,r₅,r₆⟩ := split_run run
  obtain ⟨h₁,_,_,s₁⟩ := emitRows_iff one h r₁
  obtain ⟨h₂,s₂⟩ := products_sound one h₁ r₂
  obtain ⟨h₃,_,s₃⟩ := digest_sound one h₂ r₃
  obtain ⟨h₄,s₄⟩ := guards_iff one h₃ r₄
  obtain ⟨h₅,_,s₅⟩ := digest_sound one h₄ r₅
  obtain ⟨hb,published⟩ := keeps_publish one out r₆ h₅
  refine ⟨hb,fun ok => ?_⟩
  obtain ⟨v₄,final⟩ := s₅ (published ok)
  obtain ⟨v₃,rows⟩ := s₄.mp v₄
  obtain ⟨v₂,hashed⟩ := s₃ v₃
  obtain ⟨v₁,flag⟩ := s₂ v₂
  rw [bitGates_iff] at s₁
  obtain ⟨va,bits⟩ := s₁.mp v₁
  refine ⟨va,fun len₁ len₂ => ?_⟩
  obtain ⟨x,left⟩ := to_root (z := z) initial len₁
  obtain ⟨y,right⟩ := to_root (z := z) terminal len₂
  rw [link_eval left (pack_value bits)] at hashed
  rw [link_eval right (pack_next bits)] at final
  obtain ⟨startEq,input⟩ := (selection_iff left (flag.trans (first_eval bits)) hashed).mp rows
  have len : out.size = 4 := by rw [← words_len z,final,List.length_ofFn]
  have output := ((publish_iff one h₅ len r₆).2.2.mp ok).2
  rw [Endpoint.words_columns,final] at output
  exact ⟨bits,x,y,left,right,startEq,input,List.ofFn_injective output⟩

private theorem orderedEnd_complete (one : z 0 = 1) (h : fresh z a)
    {start : ℕ} {initial terminal : Array Linear}
    (run : (orderedEnd start initial terminal).run a = .ok ((),b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    (state : orderedState z start (Endpoint.words z initial) (Endpoint.words z terminal)) :
    valid z b := by
  rw [end_eq,linkStages] at run
  obtain ⟨_,b₁,r₁,run⟩ := split_run run
  obtain ⟨first,b₂,r₂,run⟩ := split_run run
  obtain ⟨cont,b₃,r₃,run⟩ := split_run run
  obtain ⟨_,b₄,r₄,run⟩ := split_run run
  obtain ⟨out,b₅,r₅,r₆⟩ := split_run run
  obtain ⟨bits,x,y,left,right,startEq,input,output⟩ := state
  have p₁ := steps_rows one _ r₁
  have p₂ := steps_products (onlyDefs := true) one _ _ _ r₂
  have p₃ := steps_digest (onlyDefs := true) one _ _ r₃
  have p₄ := steps_guards one _ _ _ _ _ _ r₄
  have p₅ := steps_digest (onlyDefs := true) one _ _ r₅
  have d₅ := Chain.prev (steps_publish one _ r₆) d
  have d₃ := Chain.prev p₄ (Chain.prev p₅ d₅)
  have n₁ := base.trans (Chain.next p₁)
  have n₂ := n₁.trans (Chain.next p₂)
  have n₄ := (n₂.trans (Chain.next p₃)).trans (Chain.next p₄)
  obtain ⟨h₁,_,_,s₁⟩ := emitRows_iff one h r₁
  rw [bitGates_iff] at s₁
  have v₁ := s₁.mpr ⟨v,bits⟩
  have v₂ := Chain.force p₂ rfl n₁ v₁ (Chain.prev p₃ d₃)
  have v₃ := Chain.force p₃ rfl n₂ v₂ d₃
  obtain ⟨h₂,s₂⟩ := products_sound one h₁ r₂
  obtain ⟨h₃,_,s₃⟩ := digest_sound one h₂ r₃
  obtain ⟨h₄,s₄⟩ := guards_iff one h₃ r₄
  have hashed := (s₃ v₃).2.trans (link_eval left (pack_value bits))
  have flag := (s₂ v₂).2.trans (first_eval bits)
  have rows := (selection_iff left flag hashed).mpr ⟨startEq,input⟩
  have v₄ := s₄.mpr ⟨v₃,rows⟩
  have v₅ := Chain.force p₅ rfl n₄ v₄ d₅
  obtain ⟨h₅,_,s₅⟩ := digest_sound one h₄ r₅
  have final := (s₅ v₅).2.trans (link_eval right (pack_next bits))
  have len : out.size = 4 := by rw [← words_len z,final,List.length_ofFn]
  refine (publish_iff one h₅ len r₆).2.2.mpr ⟨v₅,?_⟩
  rw [Endpoint.words_columns,final,output]
  rfl

#audit_axioms CreateHistory.JointCircuit.Lowering.steps_orderedEnd private_in scripts.Create.JointOrderedOutput
#audit_axioms CreateHistory.JointCircuit.Lowering.orderedEnd_sound private_in scripts.Create.JointOrderedOutput
#audit_axioms CreateHistory.JointCircuit.Lowering.orderedEnd_complete private_in scripts.Create.JointOrderedOutput

end CreateHistory.JointCircuit.Lowering
