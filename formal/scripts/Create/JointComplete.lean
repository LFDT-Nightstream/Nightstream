import scripts.Create.JointReady

namespace CreateHistory.JointCircuit.Lowering

open private Ready Wired Solved from scripts.Create.JointReady
open ProtogaLattice.Exec Circuit Memory
open private Builder Emit emit digest bindValue takeBits operations
  routeRows boundary pack var const from scripts.Create.Joint
open private height equation append_dot fresh valid split_run emit_iff bind_iff bump
  digest_sound boundary_sound run_get emitRows emitRows_iff
  Bits takeBits_iff ramForms ram_iff publish startRows publish_iff startRows_iff beginStep
  endStep stages build_eq StateRelation count_eq words_len boundary_len
  Batch readSlot readSlot_sound accesses slots_sound next_range ramTarget Indexed stampStep
  ops_sound Wires wireValue attach attach_sound switchStep Reads
  Bounded Permutes route_sound targetStep next_value stream_values evalAll initialBuilder initial_fresh
  matrices_iff extract_build route_sizes ram_length
  from scripts.Create.JointLoweringProof

variable {z : Memory.Env} {a b c : Builder} {onlyDefs : Bool}

private def AuxRowsHold (z : Memory.Env) (b : Builder) : Prop :=
  ∀ i j, (Builder.defines b)[i]? = some (some j) → 9 ≤ j →
    equation z (Builder.a b) (Builder.b b) (Builder.c b) (Builder.s b) i

private structure Chain (z : Memory.Env) (onlyDefs : Bool) (a b : Builder) : Prop where
  next : Builder.next a ≤ Builder.next b
  prev : AuxRowsHold z b → AuxRowsHold z a
  force : onlyDefs = true → 9 ≤ Builder.next a → valid z a → AuxRowsHold z b → valid z b

private theorem Chain.refl : Chain z onlyDefs a a := ⟨le_rfl,id,fun _ _ v _ => v⟩

private theorem Chain.trans (p : Chain z onlyDefs a b) (q : Chain z onlyDefs b c) :
    Chain z onlyDefs a c :=
  ⟨p.next.trans q.next,p.prev ∘ q.prev,
    fun t n v d => q.force t (n.trans p.next) (p.force t n v (q.prev d)) d⟩

private def Steps {α : Type} (z : Memory.Env) (onlyDefs : Bool) (p : Emit α) : Prop :=
  ∀ {a b : Builder} {x}, p.run a = .ok (x,b) → Chain z onlyDefs a b

private theorem steps_pure {α : Type} (x : α) : Steps z onlyDefs (pure x) := by
  intro a b y run
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
  exact .refl

private theorem steps_get : Steps z onlyDefs (get : Emit Builder) := by
  intro a b y run
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
  exact .refl

private theorem steps_bind {α β : Type} {p : Emit α} {k : α → Emit β}
    (h : Steps z onlyDefs p) (t : ∀ x, Steps z onlyDefs (k x)) : Steps z onlyDefs (p >>= k) := by
  intro a b x run
  obtain ⟨y,c,f,g⟩ := split_run run
  exact (h f).trans (t y g)

private theorem steps_list {α β : Type} (xs : List α) (ini : β)
    {step : α → β → Emit (ForInStep β)} (hs : ∀ x s, Steps z onlyDefs (step x s)) :
    Steps z onlyDefs (forIn xs ini step) := by
  induction xs generalizing ini with
  | nil => rw [List.forIn_nil]; exact steps_pure _
  | cons x xs ih =>
    rw [List.forIn_cons]
    apply steps_bind (hs _ _)
    intro s
    cases s
    · exact steps_pure _
    · exact ih _

private theorem steps_map {α β : Type} (xs : List α) {f : α → Emit β}
    (h : ∀ x, Steps z onlyDefs (f x)) : Steps z onlyDefs (xs.mapM f) := by
  induction xs with
  | nil => rw [List.mapM_nil]; exact steps_pure _
  | cons x xs ih =>
    rw [List.mapM_cons]
    exact steps_bind (h x) (fun _ => steps_bind ih (fun _ => steps_pure _))

private theorem steps_emit (one : z 0 = 1) (g : Gate) (col : Option ℕ)
    (forced : onlyDefs = true → ∃ j, col = some j ∧ 9 ≤ j) : Steps z onlyDefs (emit g col) := by
  intro a b x run
  rw [emit, StateT.run_modify] at run
  obtain ⟨_,rfl⟩ := run
  refine ⟨le_rfl,?_,?_⟩
  · intro sol i j defn large
    obtain ⟨lt,cell⟩ := Array.getElem?_eq_some_iff.mp defn
    have eq := sol i j (by rw [Array.getElem?_push_lt lt]; exact congrArg some cell) large
    simpa only [equation, append_dot one, ite_eq_right (Nat.ne_of_gt lt), add_zero] using eq
  · intro yes _ v sol i hi
    simp only [height, Array.size_push] at hi
    rcases Nat.lt_succ_iff_lt_or_eq.mp hi with lt|rfl
    · simpa only [equation, append_dot one, ite_eq_right (Nat.ne_of_gt lt), add_zero] using v i lt
    · obtain ⟨j,rfl,large⟩ := forced yes
      exact sol _ _ (by simp) large

private theorem steps_assert (one : z 0 = 1) (g : Gate) (col : Option ℕ) :
    Steps z false (emit g col) := steps_emit one _ _ (by simp)

private theorem steps_value (one : z 0 = 1) (f : Linear) (pw : Bool) :
    Steps z onlyDefs (bindValue f pw) := by
  intro a b x run
  let g := if pw then Row.pow7 f (var (Builder.next a))
    else Row.product f (const 1) (var (Builder.next a))
  have run' : ((emit g (some (Builder.next a))) >>= fun _ => pure (var (Builder.next a))).run
      (bump a) = .ok (x,b) := run
  obtain ⟨_,_,he,hp⟩ := split_run run'
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj hp)
  have p := steps_assert one _ _ he
  refine ⟨(Nat.le_succ _).trans p.next, p.prev,?_⟩
  intro _ n va db
  exact (steps_emit (onlyDefs := true) one _ _ (fun _ => ⟨_,rfl,n⟩) he).force rfl
    (n.trans (Nat.le_succ _)) va db

private theorem steps_digest (one : z 0 = 1) (tag : ℕ) (xs : Array Linear) :
    Steps z onlyDefs (digest tag xs) := by
  simp only [digest, Std.Legacy.Range.forIn_eq_forIn_range']
  refine steps_bind (steps_list _ _ ?_) (fun _ => steps_pure _)
  intro i state
  refine steps_bind steps_get (fun _ => steps_bind (steps_list _ _ ?_) (fun _ => steps_pure _))
  intro x _
  simp only [discard, LawfulFunctor.map_const, Function.comp_apply, bind_map_left]
  exact steps_bind (steps_value one _ _) (fun _ => steps_pure _)

private theorem steps_boundary (one : z 0 = 1) (m : Transition) (header ram state : Array Linear) :
    Steps z onlyDefs (boundary m header ram state) := by
  rw [boundary]
  split
  · exact steps_bind (steps_digest one _ _) (fun _ => steps_digest one _ _)
  · rw [pure_bind]; exact steps_digest one _ _

private theorem steps_rows (one : z 0 = 1) (rows : List Gate) :
    Steps z false (emitRows rows) := by
  unfold emitRows
  exact steps_list _ _ (fun _ _ => steps_bind (steps_assert one _ _) (fun _ => steps_pure _))

private theorem steps_bits (one : z 0 = 1) (n : ℕ) : Steps z false (takeBits n) := by
  intro a b y run
  rw [takeBits,run_get] at run
  obtain ⟨_,d,loop,rest⟩ := split_run run
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at loop
  have p := steps_list (z := z) (onlyDefs := false) _ _
    (step := fun j _ => do emit (.bit (var j)); pure (.yield ()))
    (fun _ _ => steps_bind (steps_assert one _ _) (fun _ => steps_pure _)) loop
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj rest)
  exact ⟨p.next,p.prev,by simp⟩

private theorem steps_ram (one : z 0 = 1) (n : ℕ) :
    Steps z false ((Array.range n).mapM (fun _ => takeBits 32)) := by
  rw [Array.mapM_eq_mapM_toList,← bind_pure_comp]
  exact steps_bind (steps_map _ (fun _ => steps_bits one _)) (fun _ => steps_pure _)

private theorem steps_begin (one : z 0 = 1) (m : Transition) (out : Array Linear) :
    Steps z false (beginStep m out) := by
  rw [beginStep]
  split
  · simp only [startRows,← Array.forIn_toList]
    refine steps_bind (steps_list _ _ ?_) (fun _ => steps_pure _)
    intro i s
    split
    · exact steps_pure _
    · exact steps_bind (steps_assert one _ _) (fun _ => steps_pure _)
  · exact steps_pure _

private theorem steps_publish (one : z 0 = 1) (out : Array Linear) :
    Steps z false (publish out) := by
  simp only [publish,← Array.forIn_toList]
  refine steps_bind (steps_list _ _ ?_) (fun _ => steps_pure _)
  intro i s
  split
  · exact steps_pure _
  · exact steps_bind (steps_assert one _ _) (fun _ => steps_pure _)

private theorem steps_end (one : z 0 = 1) (l : Layout) (sw : ℕ) (initial terminal : Array Linear) :
    Steps z false (endStep l sw initial terminal) := by
  rw [endStep]
  split
  · exact steps_bind (steps_digest one _ _) (fun _ => steps_publish one _)
  · exact steps_publish one _

private theorem steps_readSlot (one : z 0 = 1) (l : Layout) (i : ℕ) (s : Batch) :
    Steps z false (readSlot l i s) := by
  intro a b st run
  rw [readSlot,run_get] at run
  obtain ⟨_,d,slot,run⟩ := split_run run
  have p := steps_rows one _ slot
  obtain ⟨_,e,inc,run⟩ := split_run run
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj inc)
  split at run
  · obtain ⟨_,e,bound,fin⟩ := split_run run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    have q := steps_value (onlyDefs := false) one _ _ bound
    exact ⟨p.next.trans q.next,p.prev ∘ q.prev,by simp⟩
  · rw [pure_bind] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨p.next,p.prev,by simp⟩

private theorem steps_stamp (one : z 0 = 1) (l : Layout) (v : Linear) (u : Indexed (Array Linear)) :
    Steps z false (stampStep l v u) := by
  rw [stampStep]
  split
  · exact steps_pure _
  · exact steps_bind (steps_bits one _) (fun _ => steps_pure _)

private theorem steps_ops (one : z 0 = 1) (l : Layout) (rom ram : Array Linear) :
    Steps z false (operations l rom ram) := by
  intro a b out run
  rw [operations] at run
  obtain ⟨s,d,slots,rest⟩ := split_run run
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at slots
  have p := steps_list _ _ (steps_readSlot one l) slots
  obtain ⟨last,e,final,stampLoop⟩ := split_run rest
  obtain ⟨t,f,stamps,done⟩ := split_run stampLoop
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  rw [← Array.forIn_toList] at stamps
  exact (p.trans (steps_ram one _ final)).trans (steps_list _ _ (steps_stamp one l) stamps)

private theorem steps_attach (one : z 0 = 1) (f : Linear) : Steps z onlyDefs (attach f) := by
  rw [attach]
  exact steps_bind (steps_value one _ _) (fun _ => steps_pure _)

private theorem steps_switch (one : z 0 = 1) (start : ℕ) (sw : Switch) (s : Indexed Wires) :
    Steps z false (switchStep start sw s) := by
  rw [switchStep]
  split
  · exact steps_pure _
  · refine steps_bind (steps_assert one _ _) (fun _ => ?_)
    dsimp only
    split
    · exact steps_bind (steps_value one _ _) (fun _ => steps_pure _)
    · exact steps_pure _

private theorem steps_targets (one : z 0 = 1) (w : Wires) (i : ℕ) (s : Subarray Linear) :
    Steps z false (targetStep w i s) := by
  rw [targetStep]
  split
  · exact steps_pure _
  · exact steps_bind (steps_assert one _ _) (fun _ => steps_pure _)

private theorem steps_route (one : z 0 = 1) (r : Routing) (start : ℕ) (src dst : Array Linear) :
    Steps z false (routeRows r start src dst) := by
  intro a b out run
  rw [routeRows] at run
  obtain ⟨w,d,initial,run⟩ := split_run run
  rw [Array.mapM_eq_mapM_toList,← bind_pure_comp] at initial
  obtain ⟨ws,e,loop,done⟩ := split_run initial
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  obtain ⟨t,f,switches,rest⟩ := split_run run
  obtain ⟨u,g,targets,last⟩ := split_run rest
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj last)
  rw [← Array.forIn_toList] at switches targets
  exact ((steps_map _ (onlyDefs := false) (steps_attach one) loop).trans
    (steps_list _ _ (steps_switch one start) switches)).trans
    (steps_list _ _ (steps_targets one t.1) targets)

private theorem readSlot_complete (one : z 0 = 1) (h : fresh z a) {l : Layout} {s : Batch}
    {i : ℕ} {step : ForInStep Batch} (run : (readSlot l i s).run a = .ok (step,b))
    (n : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    (rows : RowsHold z ((Slot.columns l.geometry (Builder.bit a)).rows s.2.2)) :
    valid z b := by
  rw [readSlot,run_get] at run
  obtain ⟨_,c,slot,run⟩ := split_run run
  obtain ⟨_,_,next,eq⟩ := emitRows_iff one h slot
  have good := eq.mpr ⟨v,rows⟩
  obtain ⟨_,e,inc,run⟩ := split_run run
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj inc)
  split at run
  · obtain ⟨_,e,bound,fin⟩ := split_run run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    exact (steps_value (onlyDefs := true) one _ _ bound).force rfl (next.symm ▸ n) good d
  · rw [pure_bind] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact good

private theorem slots_complete (one : z 0 = 1) (h : fresh z a) {l : Layout}
    {s t : Batch} {i n : ℕ} (size : i+n = l.slots)
    (run : (forIn (List.range' i n) s (readSlot l)).run a = .ok (t,b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    {k : ℕ} (clock : s.2.2.eval z = natWord k)
    (checked : Joint.Checked l.geometry k (accesses z l (Builder.bit a) k n)) : valid z b := by
  induction n generalizing i a s k with
  | zero =>
    rw [List.range'_zero,List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact v
  | succ n ih =>
    rw [List.range'_succ,List.forIn_cons] at run
    obtain ⟨st,c,step,tail⟩ := split_run run
    obtain ⟨prior,rfl,hc,bits,val⟩ := readSlot_sound one h step
    rw [accesses,Joint.Checked] at checked
    let op := Slot.columns l.geometry (Builder.bit a)
    let next : Batch :=
      (s.1.push (op.record JointProgram.source),s.2.1.push (op.record JointProgram.target),prior)
    have rows := (Slot.rows_iff op z s.2.2 k clock).mpr checked.2.1
    have part := steps_list (List.range' (i+1) n) next (steps_readSlot one l) tail
    have good := readSlot_complete one h step base v (part.prev d) rows
    cases n with
    | zero =>
      rw [List.range'_zero] at tail
      change (forIn ([] : List ℕ) next (readSlot l)).run c = .ok (t,b) at tail
      rw [List.forIn_nil] at tail
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj tail)
      exact good
    | succ n =>
      have advance := ((val good).2.2 (by omega)).trans (Slot.next_count op z s.2.2 clock rows)
      apply ih hc (s := next) (i := i+1) (by omega) tail
        (base.trans (steps_readSlot one _ _ _ step).next) good advance
      rw [bits]
      exact checked.2.2

private theorem stamps_complete (one : z 0 = 1) (h : fresh z a) {l : Layout} {xs : List Linear}
    {s : Array Linear} {t : Indexed (Array Linear)} {i n : ℕ} (size : i + xs.length = n)
    (run : (forIn xs (s,[i:n]) (stampStep l)).run a = .ok (t,b))
    (v : valid z a) (bits : Bits z (Builder.bit a) (xs.length*l.stampWidth)) : valid z b := by
  induction xs generalizing a s i with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact v
  | cons x xs ih =>
    rw [List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    simp only [stampStep,next_range i n (by simp at size; omega)] at step
    obtain ⟨stamp,e,col,fin⟩ := split_run step
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,pos,rfl,val⟩ := takeBits_iff one h col
    rw [List.length_cons,Nat.succ_mul] at bits
    have good := val.mpr ⟨v,fun j hj => bits j (by omega)⟩
    apply ih he (s := s.push (ramTarget l i x (pack (Builder.bit a) l.stampWidth)))
      (i := i+1) (by simp at size; omega) tail good
    rw [pos]
    intro j hj
    rw [Nat.add_assoc]
    exact bits _ (by omega)

private theorem ops_complete (one : z 0 = 1) (h : fresh z a) {l : Layout} {rom ram : Array Linear}
    {out : Array Linear × Array Linear × Array Linear}
    (run : (operations l rom ram).run a = .ok (out,b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    (slotsOk : Joint.Checked l.geometry 0 (accesses z l (Builder.bit a) 0 l.slots))
    (ramOk : Bits z (Builder.bit a+l.slots*l.slotWidth) (l.ram*32))
    (stampsOk : Bits z (Builder.bit a+l.slots*l.slotWidth+l.ram*32) (l.ram*l.stampWidth)) :
    valid z b := by
  rw [operations] at run
  obtain ⟨s,c,slots,rest⟩ := split_run run
  simp only [Std.Legacy.Range.forIn_eq_forIn_range',Std.Legacy.Range.size,Nat.sub_zero,
    Nat.add_sub_cancel,Nat.div_one] at slots
  let initial : Batch := (rom ++ ram.mapIdx (fun i v =>
    v + Lin.ofConst (natWord (l.rom+i)*l.stride)),#[],0)
  obtain ⟨hc,pos,_,_,_⟩ := slots_sound one h (l := l) (i := 0) (n := l.slots)
    (s := initial) (by omega) slots
  obtain ⟨last,e,final,stampLoop⟩ := split_run rest
  obtain ⟨he,bit,mem,good⟩ := ram_iff one hc final
  obtain ⟨t,f,stamps,done⟩ := split_run stampLoop
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  rw [← Array.forIn_toList] at stamps
  have back := (steps_list _ _ (steps_stamp one l) stamps).prev d
  have vc := slots_complete one h (l := l) (i := 0) (n := l.slots) (s := initial)
    (by omega) slots base v ((steps_ram one _ final).prev back) (k := 0)
    (by simp [initial,natWord_zero]) slotsOk
  rw [pos] at good bit
  apply stamps_complete one he (s := s.2.1) (l := l) (i := 0) (n := last.size)
    (by simp) stamps (good.mpr ⟨vc,ramOk⟩)
  rwa [bit,mem,ram_length]

private abbrev linearDefault : Inhabited Linear := ⟨0⟩
attribute [local instance] linearDefault

private theorem pair_cases {x y u v : F} (p : [x,y].Perm [u,v]) :
    (x = u ∧ y = v) ∨ (x = v ∧ y = u) := by
  have mem : x ∈ [u,v] := p.subset (by simp)
  simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl|rfl
  · exact Or.inl ⟨rfl,List.singleton_perm_singleton.mp ((List.perm_cons _).mp p)⟩
  · exact Or.inr ⟨rfl,List.singleton_perm_singleton.mp
      ((List.perm_cons _).mp (p.trans (List.Perm.swap _ _ _)))⟩

private theorem reads_push {wire : ℕ → F} {w : Wires} {x : Linear × ℕ}
    (read : Reads wire z w) (eq : wire w.size = x.1.eval z) : Reads wire z (w.push x) := by
  intro j lt
  rw [wireValue,getElem!_pos (w.push x) j lt]
  rw [Array.size_push] at lt
  rcases Nat.lt_succ_iff_lt_or_eq.mp lt with hj|rfl
  · rw [Array.getElem_push_lt hj,read j hj,wireValue,getElem!_pos w j hj]
  · rw [Array.getElem_push_eq]
    exact eq

private theorem switch_complete (one : z 0 = 1) (h : fresh z a) {sw : Switch} {w : Wires}
    {i n start : ℕ} {st : ForInStep (Indexed Wires)} (lt : i < n)
    (run : (switchStep start sw (w,[i:n])).run a = .ok (st,b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    {wire : ℕ → F} (read : Reads wire z w) (left : sw.first < w.size) (right : sw.second < w.size)
    (sel : z (start+i) = wire w.size)
    (pair : [wire w.size,wire (w.size+1)].Perm [wire sw.first,wire sw.second]) :
    ∃ u : Wires, st = .yield (u,[i+1:n]) ∧ fresh z b ∧ valid z b ∧
      Reads wire z u ∧ u.size = w.size+2 := by
  simp only [switchStep,next_range i n lt] at run
  obtain ⟨_,c,gate,rest⟩ := split_run run
  obtain ⟨hc,guard⟩ := emit_iff one h gate
  let a₀ := w[sw.first]!.1
  let b₀ := w[sw.second]!.1
  let x := var (start+i)
  let y := JointProgram.switchOther a₀ b₀ x
  have ex : wire w.size = x.eval z := by simp [x,var,sel]
  rw [read _ left,read _ right,ex] at pair
  have perm : (x.eval z = a₀.eval z ∧ wire (w.size+1) = b₀.eval z) ∨
      (x.eval z = b₀.eval z ∧ wire (w.size+1) = a₀.eval z) := pair_cases pair
  have ey : wire (w.size+1) = y.eval z := by
    rcases perm with ⟨eq,other⟩|⟨eq,other⟩ <;>
      simp [y,JointProgram.switchOther,Lin.eval_add,Lin.eval_sub,eq,other]
  have good : valid z c := by
    apply guard.mpr
    refine ⟨v,(Slot.switch_iff a₀ b₀ x z).mpr ?_⟩
    rw [ey] at perm
    exact perm
  have readx := reads_push (x := (x,1)) read ex
  split at rest
  · obtain ⟨f,e,defn,fin⟩ := split_run rest
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,_,_,rfl,eq⟩ := bind_iff one hc defn
    have large := base.trans (steps_assert one _ _ gate).next
    have good' := (steps_value (onlyDefs := true) one _ _ defn).force rfl large good d
    refine ⟨_,rfl,he,good',reads_push readx ?_,by simp⟩
    rw [Array.size_push,ey,Lin.eval_var]
    exact (eq.mp good').2
  · obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj rest)
    refine ⟨_,rfl,hc,good,reads_push readx ?_,by simp⟩
    rw [Array.size_push]
    exact ey

private theorem switches_complete (one : z 0 = 1) (h : fresh z a) {xs : List Switch} {w : Wires}
    {i n start : ℕ} {t : Indexed Wires} (size : i + xs.length = n)
    (run : (forIn xs (w,[i:n]) (switchStep start)).run a = .ok (t,b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    {wire : ℕ → F} (read : Reads wire z w) (bounds : Bounded w.size xs)
    (perms : Permutes wire w.size xs)
    (sel : ∀ j < xs.length, z (start + (i+j)) = wire (w.size + 2*j)) :
    fresh z b ∧ valid z b ∧ Reads wire z t.1 ∧ t.1.size = w.size+2*xs.length := by
  induction xs generalizing a w i with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h,v,read,by simp⟩
  | cons sw xs ih =>
    rw [List.forIn_cons] at run
    obtain ⟨st,c,step,tail⟩ := split_run run
    have back : AuxRowsHold z c := by
      cases st with
      | done u =>
        obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj tail)
        exact d
      | yield u => exact (steps_list xs u (steps_switch one start) tail).prev d
    have p := perms 0
    have q := bounds 0
    have s := sel 0 (by simp)
    simp only [Fin.val_zero,Fin.getElem_fin,List.getElem_cons_zero,Nat.mul_zero,Nat.add_zero] at p q s
    obtain ⟨u,rfl,hc,vc,rd,len⟩ :=
      switch_complete one h (by simp at size; omega) step base v back read q.1 q.2 s p
    have next := base.trans (steps_switch one _ _ _ step).next
    have shifts (j : ℕ) : w.size + 2*(j+1) = u.size+2*j := by omega
    have bound : Bounded u.size xs := by
      intro j
      have q := bounds j.succ
      simp only [Fin.getElem_fin,Fin.val_succ,List.getElem_cons_succ,shifts] at q
      exact q
    have perm : Permutes wire u.size xs := by
      intro j
      have q := perms j.succ
      simp only [Fin.getElem_fin,Fin.val_succ,List.getElem_cons_succ,shifts] at q
      exact q
    have s' (j : ℕ) (lt : j < xs.length) :
        z (start+(i+1+j)) = wire (u.size+2*j) := by
      rw [← shifts j, show i+1+j = i+(j+1) by omega]
      exact sel _ (by simp [lt])
    obtain ⟨hb,vb,rt,sz⟩ :=
      ih hc (w := u) (i := i+1) (by simp at size; omega) tail next vc rd bound perm s'
    exact ⟨hb,vb,rt,by simp only [List.length_cons]; omega⟩

private theorem targets_complete (one : z 0 = 1) (h : fresh z a) {w : Wires}
    {xs : List ℕ} {s t : Subarray Linear}
    (run : (forIn xs s (targetStep w)).run a = .ok (t,b))
    (v : valid z a) (eq : xs.map (wireValue z w) = evalAll z s.toList) : valid z b := by
  induction xs generalizing a s with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact v
  | cons i xs ih =>
    have len := congrArg List.length eq
    simp only [evalAll,List.length_map,List.length_cons] at len
    obtain ⟨x,u,next,seq⟩ := next_value s (by omega)
    rw [List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    rw [targetStep,next] at step
    obtain ⟨_,e,emitRow,fin⟩ := split_run step
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,val⟩ := emit_iff one h emitRow
    rw [seq,evalAll,List.map_cons,List.map_cons,List.cons.injEq] at eq
    exact ih he tail (val.mpr ⟨v,(Row.output_holds ..).mpr eq.1⟩) eq.2

private theorem reads_of_values {w : Wires} {wire : ℕ → F}
    (eq : (List.range w.size).map wire = w.toList.map fun x => x.1.eval z) :
    Reads wire z w := by
  intro i hi
  have lt : i < ((List.range w.size).map wire).length := by simpa
  have same := congrArg (fun l : List F => l[i]?) eq
  simp only [List.getElem?_eq_getElem lt,List.getElem_map,List.getElem_range] at same
  have rt : i < (w.toList.map fun x => x.1.eval z).length := by simpa using hi
  rw [List.getElem?_eq_getElem rt,List.getElem_map,Array.getElem_toList] at same
  rw [wireValue,getElem!_pos w i hi]
  exact Option.some.inj same

private theorem route_complete (one : z 0 = 1) (h : fresh z a)
    {r : Routing} {start : ℕ} {src dst : Array Linear}
    (run : (routeRows r start src dst).run a = .ok ((),b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b)
    (checked : r.validate src.size dst.size)
    {wire : ℕ → F} (wired : Wired r (Endpoint.words z src) (Endpoint.words z dst) wire)
    (sel : ∀ i < r.switches.size, z (start+i) = wire (src.size+2*i)) : valid z b := by
  rw [routeRows] at run
  obtain ⟨w,c,initial,run⟩ := split_run run
  rw [Array.mapM_eq_mapM_toList,← bind_pure_comp] at initial
  obtain ⟨ws,e,loop,done⟩ := split_run initial
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  obtain ⟨he,init⟩ := attach_sound one h loop
  obtain ⟨t,f,switches,rest⟩ := split_run run
  obtain ⟨u,g,targets,last⟩ := split_run rest
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj last)
  rw [← Array.forIn_toList] at switches targets
  have df := (steps_list _ _ (steps_targets one t.1) targets).prev d
  have de := (steps_list _ _ (steps_switch one start) switches).prev df
  have chain := steps_map _ (onlyDefs := true) (steps_attach one) loop
  have ve := chain.force rfl base v de
  obtain ⟨_,values⟩ := init ve
  obtain ⟨inputs,perms,outputs⟩ := wired
  rw [words_len] at inputs perms
  have len : ws.toArray.size = src.size := by
    rw [List.size_toArray,← List.length_map (f := fun x : Linear × ℕ => x.1.eval z),values]
    exact words_len z src
  have reads : Reads wire z ws.toArray := by
    apply reads_of_values
    rw [len,inputs,List.toList_toArray,values]
    rfl
  simp only [Routing.validate, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    List.mem_finRange, forall_const, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨_,bounds⟩,indices⟩,_⟩ := checked
  have bound : Bounded ws.toArray.size r.switches.toList := by
    rw [len]
    intro j
    simpa only [Fin.getElem_fin,Array.getElem_toList] using bounds ⟨j.val,by simp⟩
  have perm : Permutes wire ws.toArray.size r.switches.toList := by
    rw [len]
    intro j
    simpa only [Fin.getElem_fin,Array.getElem_toList] using perms ⟨j.val,by simp⟩
  obtain ⟨hf,vf,rt,sz⟩ := switches_complete one he (w := ws.toArray) (i := 0)
    (n := r.switches.size) (start := start) (by simp) switches (base.trans chain.next)
    ve df reads bound perm (by simpa [len] using sel)
  rw [len,Array.length_toList] at sz
  apply targets_complete one hf (w := t.1) targets vf
  · rw [stream_values]
    refine Eq.trans ?_ outputs
    exact List.map_congr_left fun i hi => (rt i (by rw [sz]; exact indices i hi)).symm

private theorem begin_complete (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {initial : Array Linear} {sw : ℕ} {terminal : List F}
    (run : (beginStep l.mode initial).run a = .ok ((),b)) (v : valid z a)
    (len : initial.size = 4)
    (state : StateRelation z l sw (Endpoint.words z initial) terminal) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧ valid z b := by
  rw [beginStep] at run
  split at run
  · rename_i yes
    have no : ¬(l.mode == .history) = true := by simpa using yes
    rw [StateRelation,ite_eq_right no] at state
    obtain ⟨hb,pos,eq⟩ := startRows_iff one h len run
    exact ⟨hb,pos,eq.mpr ⟨v,state.1⟩⟩
  · obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h,rfl,v⟩

private theorem end_complete (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {initial terminal : Array Linear} {sw : ℕ}
    (run : (endStep l sw initial terminal).run a = .ok ((),b))
    (base : 9 ≤ Builder.next a) (v : valid z a) (d : AuxRowsHold z b) (len : terminal.size = 4)
    (state : StateRelation z l sw (Endpoint.words z initial) (Endpoint.words z terminal)) :
    valid z b := by
  rw [endStep] at run
  split at run
  · rename_i yes
    obtain ⟨out,c,hash,write⟩ := split_run run
    have dc := (steps_publish one _ write).prev d
    have vc := (steps_digest (onlyDefs := true) one _ _ hash).force rfl base v dc
    obtain ⟨hc,_,step⟩ := digest_sound one h hash
    obtain ⟨_,value⟩ := step vc
    have width : out.size = 4 := by rw [← words_len z,value,Joint.digest_length]
    apply (publish_iff one hc width write).2.2.mpr
    rw [StateRelation,ite_eq_left yes] at state
    rw [value,JointProgram.historyWords,Endpoint.words_append,Endpoint.words_append,
      Endpoint.words_append]
    exact ⟨vc,state⟩
  · rename_i no
    rw [StateRelation,ite_eq_right no] at state
    exact (publish_iff one h len run).2.2.mpr ⟨v,state.2⟩

private theorem complete {l : Layout} {app : Fragment} {data : Vector ℕ l.rom}
    {r : Registration} {z : Memory.Env} (ok : register l app data = .ok r)
    (routed : Native.checkRouting l = true) (one : z 0 = 1)
    (ready : Ready z l app data) (aux : Solved z r) : Satisfies z r := by
  obtain ⟨b,run,cells,defs⟩ := extract_build ok
  apply (matrices_iff cells defs).mpr
  have db : AuxRowsHold z b := by simpa [Solved,AuxRowsHold,cells,defs] using aux
  let route := routingPlan l.slots l.rom l.ram
  let a := initialBuilder l route
  have h : fresh z a := initial_fresh ..
  have base : 9 ≤ Builder.next a := by
    simp [a,initialBuilder,Layout.switchCol,Layout.auxCol,Layout.stateCol,Nat.add_assoc]
  have v : valid z a := by simp [a,initialBuilder,valid,height]
  rw [build_eq,stages] at run
  obtain ⟨ram,b₁,r₁,run⟩ := split_run run
  obtain ⟨initial,b₂,r₂,run⟩ := split_run run
  obtain ⟨_,b₃,r₃,run⟩ := split_run run
  obtain ⟨⟨sources,targets,last⟩,b₄,r₄,run⟩ := split_run run
  obtain ⟨_,_,count,run⟩ := split_run run
  obtain rfl := count_eq count
  obtain ⟨_,b₅,r₅,run⟩ := split_run run
  obtain ⟨_,b₆,r₆,run⟩ := split_run run
  obtain ⟨terminal,b₇,r₇,r₈⟩ := split_run run
  have p₁ := steps_ram one _ r₁
  have p₂ := steps_boundary (onlyDefs := true) one _ _ _ _ r₂
  have p₃ := steps_begin one _ _ r₃
  have p₄ := steps_ops one _ _ _ r₄
  have p₅ := steps_route one _ _ _ _ r₅
  have p₆ := steps_rows one _ r₆
  have p₇ := steps_boundary (onlyDefs := true) one _ _ _ _ r₇
  have p₈ := steps_end one _ _ _ _ r₈
  have d₇ := p₈.prev db
  have d₅ := p₆.prev (p₇.prev d₇)
  have d₄ := p₅.prev d₅
  have d₂ := p₃.prev (p₄.prev d₄)
  have n₁ := base.trans p₁.next
  have n₃ := (n₁.trans p₂.next).trans p₃.next
  have n₄ := n₃.trans p₄.next
  have n₆ := (n₄.trans p₅.next).trans p₆.next
  obtain ⟨h₁,pos₁,mem₁,s₁⟩ := ram_iff one h r₁
  obtain ⟨h₂,pos₂,s₂⟩ := boundary_sound one h₁ r₂
  have init : (ramForms 9 l.ram).toArray = ram := by
    rw [show ramForms 9 l.ram = ram.toList from mem₁.symm,Array.toArray_toList]
  have checked := route_sizes l data routed
  dsimp only [Ready] at ready
  dsimp only at checked
  rw [init] at ready checked
  obtain ⟨rows,bits,ops,fin,stamps,⟨wire,wired,sel⟩,state⟩ := ready
  have v₁ := s₁.mpr ⟨v,bits⟩
  have v₂ := p₂.force rfl n₁ v₁ d₂
  have first := (s₂ v₂).2
  have len₁ : initial.size = 4 := by rw [← words_len z,first,boundary_len]
  rw [← first] at state
  obtain ⟨h₃,pos₃,v₃⟩ := begin_complete one h₂ r₃ v₂ len₁ state
  have pos : Builder.bit b₃ = 9+l.ram*32 := pos₃.trans (pos₂.trans pos₁)
  obtain ⟨h₄,mem₂,src,dst,_⟩ := ops_sound one h₃ r₄
  have v₄ := ops_complete one h₃ r₄ n₃ v₃ d₄ (by rwa [pos]) (by rwa [pos]) (by rwa [pos])
  rw [pos] at mem₂ src dst
  have term : (ramForms (9+l.ram*32+l.slots*l.slotWidth) l.ram).toArray = last := by
    rw [← mem₂,Array.toArray_toList]
  rw [term] at checked wired state
  rw [← src,← dst,Array.length_toList,Array.length_toList] at checked
  rw [← src,← dst] at wired
  rw [← src,Array.length_toList] at sel
  have v₅ := route_complete one h₄ r₅ n₄ v₄ d₅ checked wired sel
  have h₅ := (route_sound one h₄ r₅).1
  obtain ⟨h₆,_,_,s₆⟩ := emitRows_iff one h₅ r₆
  have v₆ := s₆.mpr ⟨v₅,rows⟩
  have v₇ := p₇.force rfl n₆ v₆ d₇
  obtain ⟨h₇,_,s₇⟩ := boundary_sound one h₆ r₇
  have final := (s₇ v₇).2
  have len₂ : terminal.size = 4 := by rw [← words_len z,final,boundary_len]
  rw [← final] at state
  exact end_complete one h₇ r₈ (n₆.trans p₇.next) v₇ db len₂ state

end CreateHistory.JointCircuit.Lowering
