import scripts.Create.JointNative
import scripts.Create.JointSparseProof
import scripts.Create.JointEndpointProof
import scripts.Create.JointSlotProof

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open private Builder Emit lower build emit digest bindValue appendCells takeBits operations
  routeRows boundary pack var const checkGeometry from scripts.Create.Joint

private abbrev height (b : Builder) := (Builder.defines b).size

private def dot (z : Memory.Env) (cells : Array Cell) (i : ℕ) : F :=
  (cells.toList.map fun c => if c.row = i then natWord c.value * z c.col else 0).sum

private def equation (z : Memory.Env) (a b c s : Array Cell) (i : ℕ) : Prop :=
  dot z a i * dot z b i + dot z s i ^ 7 = dot z c i

def Satisfies (z : Memory.Env) (r : Registration) : Prop :=
  ∃ a b c s, r.cells = #[a,b,c,s] ∧ ∀ i < r.defines.size, equation z a b c s i

private def valid (z : Memory.Env) (b : Builder) : Prop :=
  ∀ i < height b, equation z (Builder.a b) (Builder.b b) (Builder.c b) (Builder.s b) i

private def emptyTail (z : Memory.Env) (b : Builder) : Prop :=
  ∀ i, height b ≤ i → dot z (Builder.a b) i = 0 ∧ dot z (Builder.b b) i = 0 ∧
    dot z (Builder.c b) i = 0 ∧ dot z (Builder.s b) i = 0

private def fresh (z : Memory.Env) (b : Builder) : Prop :=
  emptyTail z b ∧ (valid z b ↔ RowsHold z (Builder.gates b).out)

variable {z : Memory.Env} {a b c : Builder}

private theorem append_dot (one : z 0 = 1) (cs : Array Cell) (n : ℕ) (f : Linear) (i : ℕ) :
    dot z (appendCells cs n f) i = dot z cs i + if n = i then f.eval z else 0 := by
  obtain ⟨suffix,eq,rows,_,eval⟩ := appendCells_correct cs n f
  simp only [dot,eq,List.map_append,List.sum_append]
  congr 1
  by_cases same : n = i
  · rw [ite_eq_left same, ← eval z one]
    congr 1
    exact List.map_congr_left fun x hx => ite_eq_left ((rows x hx).1.trans same)
  · rw [ite_eq_right same, List.sum_eq_zero]
    intro x hx
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hx
    exact ite_eq_right (by rw [(rows t ht).1]; exact same)

private theorem append_iff (one : z 0 = 1) (h : emptyTail z a) {g : Gate} {col : Option ℕ}
    (run : (emit g col).run a = .ok ((),b)) :
    emptyTail z b ∧ (valid z b ↔ valid z a ∧ g.Holds z) := by
  simp only [emit, StateT.run_modify] at run
  obtain ⟨_,rfl⟩ := run
  constructor
  · intro i gt
    simp only [height,Array.size_push] at gt
    have ne : height a ≠ i := Nat.ne_of_lt gt
    simpa only [append_dot one, show (Builder.defines a).size ≠ i from ne, ↓reduceIte,
      add_zero] using h i (Nat.le_of_lt gt)
  ·
    simp only [valid, height, Array.size_push, Nat.forall_lt_succ_right, equation,
      append_dot one, Row.Holds]
    apply and_congr
    · refine forall_congr' fun i => forall_congr' fun lt => ?_
      simp only [ite_eq_right (Nat.ne_of_gt lt), add_zero]
    · obtain ⟨ha,hb,hc,hs⟩ := h (height a) le_rfl
      simp only [height] at ha hb hc hs
      simp only [ha,hb,hc,hs, ↓reduceIte,zero_add]

private theorem emit_iff (one : z 0 = 1) (h : fresh z a) {g : Gate} {col : Option ℕ}
    (run : (emit g col).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b ↔ valid z a ∧ g.Holds z) := by
  obtain ⟨tail,eq⟩ := append_iff one h.1 run
  refine ⟨⟨tail, ?_⟩, eq⟩
  rw [eq, h.2]
  simp only [emit, StateT.run_modify] at run
  obtain ⟨_,rfl⟩ := run
  simp only [Erased.out_mk,rowsHold_append,rowsHold_cons,rowsHold_nil,and_true]

private theorem split_run {α β : Type} {m : Emit α} {k : α → Emit β} {x : β}
    (h : (m >>= k).run a = .ok (x,c)) :
    ∃ y b, m.run a = .ok (y,b) ∧ (k y).run b = .ok (x,c) := by
  rw [StateT.run_bind] at h
  cases eq : m.run a with
  | error e => rw [eq] at h; contradiction
  | ok p =>
    rcases p with ⟨y,b⟩
    rw [eq] at h
    exact ⟨y, b, rfl, h⟩

private def bump (b : Builder) :=
  Builder.mk (Builder.next b + 1) (Builder.bit b) (Builder.defines b)
    (Builder.a b) (Builder.b b) (Builder.c b) (Builder.s b) (Builder.gates b)

private theorem bind_iff (one : z 0 = 1) (h : fresh z a)
    {f y : Linear} {pw : Bool} (run : (bindValue f pw).run a = .ok (y,b)) :
    fresh z b ∧ Builder.next b = Builder.next a + 1 ∧ Builder.bit b = Builder.bit a ∧
    y = Lin.var (Builder.next a) ∧ (valid z b ↔ valid z a ∧
      (if pw then f.eval z ^ 7 else f.eval z) = z (Builder.next a)) := by
  let g := if pw then Row.pow7 f (var (Builder.next a))
    else Row.product f (const 1) (var (Builder.next a))
  let b' := bump a
  have run' : ((emit g (some (Builder.next a))) >>= fun _ => pure (var (Builder.next a))).run b' =
      .ok (y,b) := run
  obtain ⟨_,_,he,hp⟩ := split_run run'
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj hp)
  have same := emit_iff one (show fresh z b' from h) he
  simp only [emit, StateT.run_modify] at he
  obtain ⟨_,rfl⟩ := he
  refine ⟨same.1,rfl,rfl,rfl,?_⟩
  rw [same.2]
  change valid z a ∧ g.Holds z ↔ _
  cases pw <;> simp [g, Row.pow7_holds, Row.product_holds, var, const, Lin.eval_var, Lin.eval_ofConst, natWord_one]

private def powers (xs : List Linear) : Emit Unit :=
  forIn xs () fun x _ => do discard (bindValue x true); pure (.yield ())

private def sboxes (xs : List Linear) (n : ℕ) : List Gate :=
  (List.range xs.length).map fun j => sboxRow (xs.getD j 0) (n + j)

private theorem sboxes_cons (x : Linear) (xs : List Linear) (n : ℕ) :
    sboxes (x :: xs) n = (sboxRow x n) :: sboxes xs (n+1) := by
  simp only [sboxes, List.length_cons, List.range_succ_eq_map, List.map_cons, List.map_map,
    Function.comp_def, List.getD_cons_zero, add_zero]
  congr 1
  apply List.map_congr_left
  intro j _
  simp [List.getD, Nat.succ_eq_add_one, add_assoc, add_comm 1 j]

private theorem powers_iff (one : z 0 = 1) (h : fresh z a)
    {xs : List Linear} (run : (powers xs).run a = .ok ((),b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b ↔ valid z a ∧ RowsHold z (sboxes xs (Builder.next a))) := by
  induction xs generalizing a with
  | nil =>
    simp only [powers, List.forIn_nil, StateT.run_pure] at run
    obtain ⟨_,rfl⟩ := run
    simpa [sboxes] using h
  | cons x xs ih =>
    simp only [powers, List.forIn_cons, discard, LawfulFunctor.map_const, Function.comp_apply, bind_map_left, bind_assoc, pure_bind] at run
    obtain ⟨_,d,first,tail⟩ := split_run run
    obtain ⟨hd,next,same,_,step⟩ := bind_iff one h first
    obtain ⟨hb,bits,rest⟩ := ih hd tail
    refine ⟨hb,bits.trans same,?_⟩
    rw [rest,step,next,sboxes_cons,rowsHold_cons,and_assoc]
    simp [sboxRow,Row.pow7_holds,Lin.eval_var]


private abbrev evalAll (z : Memory.Env) (xs : List Linear) := xs.map fun f => f.eval z

private def mix (xs : Array Linear) (offset : ℕ) (state : List Linear) :=
  let chunk := xs.extract offset (offset + 12)
  (List.range 16).map fun j => state.getD j 0 + chunk[j]?.getD 0

private def chunkWords (z : Memory.Env) (xs : Array Linear) (offset : ℕ) :=
  ((evalAll z xs.toList).drop offset).take 12

private theorem getD_eval (xs : List Linear) (i : ℕ) :
    (xs.getD i 0).eval z = (evalAll z xs).getD i 0 := by
  exact (List.getD_map xs 0 (n := i) (fun x => x.eval z)).symm.trans
    (by rw [Lin.eval_zero])

private theorem mix_eval (xs : Array Linear) (i : ℕ) (state : List Linear) :
    ProtogaLattice.Exec.Poseidon2.permute ProtogaLattice.Exec.Poseidon2.v1
      (evalAll z (mix xs i state)) =
      Memory.Poseidon2.absorbBlock (evalAll z state) (chunkWords z xs i) := by
  congr 1
  unfold evalAll mix Memory.Poseidon2.width
  rw [List.map_map]
  apply List.map_congr_left
  intro j _
  simp only [Function.comp_apply, Lin.eval_add, getD_eval]
  congr 1
  rw [← Array.getElem?_toList, ← List.getD_eq_getElem?_getD, getD_eval]
  simp only [evalAll, chunkWords, Array.toList_extract, List.extract_eq_take_drop,
    Nat.add_sub_cancel_left, List.map_take, List.map_drop]

private def absorbStep (xs : Array Linear) (i : ℕ) (state : List Linear) :
    Emit (ForInStep (List Linear)) := do
  let run := permRun ProtogaLattice.Exec.Poseidon2.v1 (mix xs i state) (Builder.next (← get))
  powers run.inputs
  return .yield run.forms

private theorem run_get {α : Type} (f : Builder → Emit α) (a : Builder) :
    (get >>= f).run a = (f a).run a := rfl

private theorem absorb_sound (one : z 0 = 1) (h : fresh z a)
    (xs : Array Linear) (offsets : List ℕ) {state out : List Linear}
    (run : (forIn offsets state (absorbStep xs)).run a = .ok (out,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b → valid z a ∧ evalAll z out =
      (offsets.map (chunkWords z xs)).foldl Memory.Poseidon2.absorbBlock (evalAll z state)) := by
  induction offsets generalizing a state with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h,rfl, fun ok => ⟨ok,rfl⟩⟩
  | cons i is ih =>
    rw [List.forIn_cons] at run
    let step := permRun ProtogaLattice.Exec.Poseidon2.v1 (mix xs i state) (Builder.next a)
    obtain ⟨res,d,first,tail⟩ := split_run run
    rw [absorbStep,run_get] at first
    obtain ⟨_,w,powersRun,endRun⟩ := split_run first
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj endRun)
    obtain ⟨hd,same,eq⟩ := powers_iff one h powersRun
    obtain ⟨hb,bits,rest⟩ := ih (state := step.forms) hd tail
    refine ⟨hb,bits.trans same,fun ok => ?_⟩
    obtain ⟨mid,ev⟩ := rest ok
    obtain ⟨start,sat⟩ := eq.mp mid
    have holds : RowsHold z (permRows ProtogaLattice.Exec.Poseidon2.v1 (mix xs i state)
        (Builder.next a)) := sat
    have next : evalAll z step.forms = _ := (perm_sound rfl holds).trans (mix_eval xs i state)
    exact ⟨start, by rw [ev,next]; rfl⟩

private theorem offsets_eq (n : ℕ) :
    List.range' 0 n 12 = (List.range n).map (fun i => i * 12) := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  simp [List.getElem_range',mul_comm]

private theorem digest_sound (one : z 0 = 1) (h : fresh z a) {tag : ℕ} {xs out : Array Linear}
    (run : (digest tag xs).run a = .ok (out,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b → valid z a ∧ Endpoint.words z out =
      Joint.digest tag (Endpoint.words z xs)) := by
  unfold digest at run
  obtain ⟨last,d,loop,fin⟩ := split_run run
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
  rw [Std.Legacy.Range.forIn_eq_forIn_range'] at loop
  obtain ⟨hb,same,holds⟩ := absorb_sound one h xs _ (state :=
    (Joint.initial tag xs.size).map Lin.ofConst) loop
  refine ⟨hb,same,fun ok => ?_⟩
  obtain ⟨ha,eq⟩ := holds ok
  refine ⟨ha,?_⟩
  change (evalAll z ((last.take 4).toArray.toList)) = _
  rw [List.toList_toArray, show evalAll z (last.take 4) =
    (evalAll z last).take 4 by simp [evalAll],eq]
  simp only [Joint.digest, Endpoint.words, Memory.Transcript.absorb, Joint.initial,
    List.length_map, Array.length_toList, Memory.Poseidon2.rate, Std.Legacy.Range.size,
    Nat.sub_zero, offsets_eq, List.map_map, Function.comp_def, chunkWords, evalAll, Lin.eval_ofConst]
  erw [List.map_id]

private def boundaryHash (mode : Transition) (header ram state : List F) : List F :=
  let image := if mode == .committedBoundary then Joint.digest JointProgram.Domain.ram.tag ram else ram
  Joint.digest mode.boundaryDomain.tag (header ++ image ++ state)

private theorem boundary_sound (one : z 0 = 1) (h : fresh z a) {m : Transition}
    {header ram state out : Array Linear}
    (run : (boundary m header ram state).run a = .ok (out,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b → valid z a ∧ Endpoint.words z out =
      boundaryHash m (Endpoint.words z header) (Endpoint.words z ram) (Endpoint.words z state)) := by
  rw [boundary] at run
  split at run
  · rename_i yes
    obtain ⟨payload,d,inner,outer⟩ := split_run run
    obtain ⟨hd,same,mid⟩ := digest_sound one h inner
    obtain ⟨hb,bits,final⟩ := digest_sound one hd outer
    refine ⟨hb,bits.trans same,fun ok => ?_⟩
    obtain ⟨good,eq⟩ := final ok
    obtain ⟨ha,pl⟩ := mid good
    refine ⟨ha,?_⟩
    rw [eq,JointProgram.boundaryWords,Endpoint.words_append,Endpoint.words_append,pl,
      boundaryHash,ite_eq_left yes]
  · rename_i no
    simp only [pure_bind] at run
    obtain ⟨hb,bits,final⟩ := digest_sound one h run
    refine ⟨hb,bits,fun ok => ?_⟩
    obtain ⟨good,eq⟩ := final ok
    refine ⟨good,?_⟩
    rw [eq,JointProgram.boundaryWords,Endpoint.words_append,Endpoint.words_append,
      boundaryHash,ite_eq_right no]

private def Keeps {α : Type} (z : Memory.Env) (p : Emit α) : Prop :=
  ∀ {a b : Builder} {x}, p.run a = .ok (x,b) → fresh z a →
    fresh z b ∧ (valid z b → valid z a)

private theorem keeps_bind {α β : Type} {p : Emit α} {k : α → Emit β}
    (h : Keeps z p) (t : ∀ x, Keeps z (k x)) : Keeps z (p >>= k) := by
  intro a b x run ha
  obtain ⟨y,c,f,g⟩ := split_run run
  obtain ⟨hc,pc⟩ := h f ha
  obtain ⟨hb,pb⟩ := t y g hc
  exact ⟨hb,pc ∘ pb⟩

private theorem keeps_pure {α : Type} (x : α) : Keeps z (pure x) := by
  intro a b y run h
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
  exact ⟨h,id⟩

private theorem keeps_emit (one : z 0 = 1) (g : Gate) (col : Option ℕ) : Keeps z (emit g col) := by
  intro a b x run h
  obtain ⟨hb,ev⟩ := emit_iff one h run
  exact ⟨hb,fun ok => (ev.mp ok).1⟩

private theorem keeps_list {α β : Type} (xs : List α) (ini : β)
    {step : α → β → Emit (ForInStep β)} (hs : ∀ x s, Keeps z (step x s)) :
    Keeps z (forIn xs ini step) := by
  induction xs generalizing ini with
  | nil => rw [List.forIn_nil]; exact keeps_pure _
  | cons x xs ih =>
    rw [List.forIn_cons]
    apply keeps_bind (hs _ _)
    intro s
    cases s
    · exact keeps_pure _
    · exact ih _

private def emitRows (rows : List Gate) : Emit Unit :=
  forIn rows () fun row _ => do emit row; pure (.yield ())

private theorem emitRows_iff (one : z 0 = 1) (h : fresh z a) {rows : List Gate}
    (run : (emitRows rows).run a = .ok ((),b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧ Builder.next b = Builder.next a ∧
      (valid z b ↔ valid z a ∧ RowsHold z rows) := by
  induction rows generalizing a with
  | nil =>
    simp only [emitRows, List.forIn_nil, StateT.run_pure] at run
    obtain ⟨_,rfl⟩ := run
    exact ⟨h,rfl,rfl,by simp⟩
  | cons x xs ih =>
    simp only [emitRows,List.forIn_cons,bind_assoc,pure_bind] at run
    obtain ⟨_,d,first,tail⟩ := split_run run
    obtain ⟨hd,step⟩ := emit_iff one h first
    obtain ⟨hb,bits,next,rest⟩ := ih hd tail
    refine ⟨hb, ?_, ?_, by rw [rest,step,rowsHold_cons,and_assoc]⟩
    all_goals
      rw [emit,StateT.run_modify] at first
      obtain ⟨_,rfl⟩ := first
      assumption

private def Bits (z : Memory.Env) (start n : ℕ) : Prop :=
  ∀ i < n, IsBit (z (start+i))

private def bitGates (start n : ℕ) : List Gate :=
  (List.range' start n).map fun j => Row.bit (var j)

private theorem bitGates_iff (start n : ℕ) :
    RowsHold z (bitGates start n) ↔ Bits z start n := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  simp [RowsHold,bitGates,List.range'_eq_map_range,Row.bit_holds,Bits,IsBit,var]

private theorem takeBits_iff (one : z 0 = 1) (h : fresh z a) {n : ℕ} {f : Linear}
    (run : (takeBits n).run a = .ok (f,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a + n ∧ f = pack (Builder.bit a) n ∧
      (valid z b ↔ valid z a ∧ Bits z (Builder.bit a) n) := by
  rw [takeBits,run_get] at run
  obtain ⟨_,d,loop,rest⟩ := split_run run
  have eq : (emitRows (bitGates (Builder.bit a) n)).run a = .ok ((),d) := by
    simp only [Std.Legacy.Range.forIn_eq_forIn_range',Std.Legacy.Range.size,
      Nat.add_sub_cancel_left,Nat.add_sub_cancel,Nat.div_one] at loop
    rw [emitRows,bitGates,List.forIn_map]
    exact loop
  obtain ⟨hd,_,_,ev⟩ := emitRows_iff one h eq
  rw [bitGates_iff] at ev
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj rest)
  exact ⟨hd,rfl,rfl,ev⟩

private def ramForms (start : ℕ) : ℕ → List Linear
  | 0 => []
  | n+1 => pack start 32 :: ramForms (start+32) n

private theorem ramList_iff (one : z 0 = 1) (h : fresh z a) {xs : List ℕ} {out : List Linear}
    (run : (xs.mapM (fun _ => takeBits 32)).run a = .ok (out,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a + xs.length * 32 ∧
      out = ramForms (Builder.bit a) xs.length ∧
      (valid z b ↔ valid z a ∧ Bits z (Builder.bit a) (xs.length * 32)) := by
  induction xs generalizing a out with
  | nil =>
    rw [List.mapM_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    simp [h,ramForms,Bits]
  | cons x xs ih =>
    rw [List.mapM_cons] at run
    obtain ⟨f,d,first,rest⟩ := split_run run
    obtain ⟨ys,e,tail,last⟩ := split_run rest
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj last)
    obtain ⟨hd,next,entry,eq⟩ := takeBits_iff one h first
    obtain ⟨he,advance,cells,all⟩ := ih hd tail
    refine ⟨he,by rw [advance,next,List.length_cons]; omega,
      by rw [entry,cells,next,List.length_cons,ramForms],?_⟩
    rw [all,eq,next,List.length_cons,and_assoc]
    apply and_congr_right
    intro _
    constructor
    · rintro ⟨lo,hi⟩ i lt
      by_cases low : i < 32
      · exact lo i low
      rw [show Builder.bit a + i = Builder.bit a + 32 + (i-32) by omega]
      exact hi _ (by omega)
    · intro bits
      exact ⟨fun i hi => bits i (by omega),fun j hj => by
        rw [Nat.add_assoc]; exact bits _ (by omega)⟩

private theorem ram_iff (one : z 0 = 1) (h : fresh z a) {n : ℕ} {out : Array Linear}
    (run : ((Array.range n).mapM (fun _ => takeBits 32)).run a = .ok (out,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a + n * 32 ∧
      out.toList = ramForms (Builder.bit a) n ∧
      (valid z b ↔ valid z a ∧ Bits z (Builder.bit a) (n * 32)) := by
  rw [Array.mapM_eq_mapM_toList,← bind_pure_comp] at run
  obtain ⟨xs,d,loop,fin⟩ := split_run run
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
  simpa only [Array.length_toList,Array.size_range,List.toList_toArray]
    using ramList_iff one h loop

private def publish (out : Array Linear) : Emit Unit := do
  for f in out, i in [:4] do emit (.output (var (5+i)) f) (some (5+i))

private def startRows (out : Array Linear) : Emit Unit := do
  for w in Endpoint.columns 1 4, f in out do emit (.output w f)

private theorem four (out : Array Linear) (eq : out.size = 4) :
    ∃ x y u v, out = #[x,y,u,v] := by
  refine ⟨out[0]'(by omega),out[1]'(by omega),out[2]'(by omega),out[3]'(by omega),?_⟩
  apply Array.ext (by simp [eq])
  intro i hi hj
  rw [eq] at hi
  interval_cases i <;> rfl

private def outputs (j : ℕ) (write : ℕ → Option ℕ) (x y u v : Linear) : Emit Unit := do
  emit (.output (var j) x) (write j)
  emit (.output (var (j + 1)) y) (write (j + 1))
  emit (.output (var (j + 2)) u) (write (j + 2))
  emit (.output (var (j + 3)) v) (write (j + 3))

private theorem cols_four (j : ℕ) :
    Endpoint.columns j 4 = #[var j, var (j+1),var (j+2),var (j+3)] := by
  apply Array.ext (by simp [Endpoint.columns])
  intro i hi hj
  simp only [Endpoint.columns, Array.size_map,Array.size_range] at hi
  interval_cases i <;> simp [Endpoint.columns,var]

private theorem emit_bits {g : Gate} {col : Option ℕ}
    (run : (emit g col).run a = .ok ((),b)) : Builder.bit b = Builder.bit a := by
  rw [emit, StateT.run_modify] at run
  obtain ⟨_,rfl⟩ := run
  rfl

private theorem outputs_iff (one : z 0 = 1) (h : fresh z a)
    {j : ℕ} {write : ℕ → Option ℕ} {x y u v : Linear}
    (run : (outputs j write x y u v).run a = .ok ((),b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b ↔ valid z a ∧ Endpoint.words z (Endpoint.columns j 4) =
      Endpoint.words z #[x,y,u,v]) := by
  unfold outputs at run
  obtain ⟨_,d,rx,r⟩ := split_run run
  obtain ⟨_,e,ry,r⟩ := split_run r
  obtain ⟨_,f,ru,rv⟩ := split_run r
  obtain ⟨hd,ex⟩ := emit_iff one h rx
  obtain ⟨he,ey⟩ := emit_iff one hd ry
  obtain ⟨hf,eu⟩ := emit_iff one he ru
  obtain ⟨hb,ev⟩ := emit_iff one hf rv
  refine ⟨hb,(emit_bits rv).trans ((emit_bits ru).trans ((emit_bits ry).trans (emit_bits rx))),?_⟩
  rw [ev,eu,ey,ex]
  rw [cols_four]
  simp [Endpoint.words,Row.output_holds,and_assoc]

private theorem publish_iff (one : z 0 = 1) (h : fresh z a) {out : Array Linear}
    (len : out.size = 4) (run : (publish out).run a = .ok ((),b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b ↔ valid z a ∧ Endpoint.words z (Endpoint.columns 5 4) =
      Endpoint.words z out) := by
  obtain ⟨x,y,u,v,rfl⟩ := four out len
  have exp : publish #[x,y,u,v] = outputs 5 some x y u v := by
    rfl
  rw [exp] at run
  exact outputs_iff one h run

private theorem startRows_iff (one : z 0 = 1) (h : fresh z a) {out : Array Linear}
    (len : out.size = 4) (run : (startRows out).run a = .ok ((),b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a ∧
      (valid z b ↔ valid z a ∧ Endpoint.words z (Endpoint.columns 1 4) =
      Endpoint.words z out) := by
  obtain ⟨x,y,u,v,rfl⟩ := four out len
  have exp : startRows #[x,y,u,v] = outputs 1 (fun _ => none) x y u v := by
    rw [startRows,cols_four]
    rfl
  rw [exp] at run
  exact outputs_iff one h run

private theorem keeps_startRows (one : z 0 = 1) (out : Array Linear) :
    Keeps z (startRows out) := by
  simp only [startRows,← Array.forIn_toList]
  refine keeps_bind (keeps_list _ _ ?_) (fun _ => keeps_pure _)
  intro i s
  split
  · exact keeps_pure _
  · exact keeps_bind (keeps_emit one _ _) (fun _ => keeps_pure _)

private theorem keeps_publish (one : z 0 = 1) (out : Array Linear) :
    Keeps z (publish out) := by
  simp only [publish,← Array.forIn_toList]
  refine keeps_bind (keeps_list _ _ ?_) (fun _ => keeps_pure _)
  intro i s
  split
  · exact keeps_pure _
  · exact keeps_bind (keeps_emit one _ _) (fun _ => keeps_pure _)

private def beginStep (m : Transition) (initial : Array Linear) : Emit Unit :=
  if m != .history then startRows initial else pure ()

private def endStep (l : Layout) (sw : ℕ) (initial terminal : Array Linear) : Emit Unit := do
  if l.mode == .history then
    let tx := Endpoint.columns (l.switchCol + sw) l.mode.txWords
    let res ← digest JointProgram.Domain.history.tag (JointProgram.historyWords
      (Endpoint.columns 1 4) tx initial terminal)
    publish res
  else publish terminal

private def checkCount (l : Layout) : Emit Unit := do
  unless (Builder.bit (← get)) == l.stateCol do throw "incorrect memory bit count"

private def stages (l : Layout) (app : Fragment) (route : Routing) (img : Image Linear) :
    Emit Unit := do
  let ram ← (Array.range l.ram).mapM fun _ => takeBits 32
  let initial ← boundary l.mode img.header ram (Endpoint.columns l.stateCol l.width)
  beginStep l.mode initial
  let (sources,targets,last) ← operations l img.sources ram
  checkCount l
  routeRows route l.switchCol sources targets
  emitRows app.gates.toList
  let terminal ← boundary l.mode img.header last app.output
  endStep l route.switches.size initial terminal

private theorem sequence_if {α β : Type} (c : Prop) [Decidable c] (a b : Emit α)
    (f : α → Emit β) : ((if c then a else b) >>= f) =
      if c then (a >>= f) else (b >>= f) := by
  split <;> rfl

private theorem build_eq (l : Layout) (app : Fragment) (route : Routing) (img : Image Linear) :
    build l app route img = stages l app route img := by
  by_cases h : l.mode = .history <;>
    simp only [build, stages, checkCount,beginStep, endStep, startRows, publish, emitRows,
      Endpoint.columns, var, Array.forIn_toList, h, bne_iff_ne, beq_iff_eq, Ne,
      not_true_eq_false, not_false_eq_true, ↓reduceIte, bind_assoc, pure_bind, sequence_if] <;> rfl

private def rootWords (z : Memory.Env) (start : ℕ) :=
  Endpoint.words z (Endpoint.columns start 4)

private def StateRelation (z : Memory.Env) (l : Layout) (sw : ℕ)
    (initial terminal : List F) : Prop :=
  if l.mode == .history then
    rootWords z 5 = Joint.digest JointProgram.Domain.history.tag (rootWords z 1 ++
      Endpoint.words z (Endpoint.columns (l.switchCol + sw) l.mode.txWords) ++ initial ++ terminal)
  else rootWords z 1 = initial ∧ rootWords z 5 = terminal

private theorem begin_sound (one : z 0 = 1) (h : fresh z a)
    {m : Transition} {initial : Array Linear} (run : (beginStep m initial).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b → valid z a ∧
      (initial.size = 4 → Builder.bit b = Builder.bit a ∧ (m ≠ .history → rootWords z 1 = Endpoint.words z initial))) := by
  rw [beginStep] at run
  split at run
  · obtain ⟨hb,prev⟩ := keeps_startRows one _ run h
    exact ⟨hb,fun ok => ⟨prev ok,fun len => ⟨(startRows_iff one h len run).2.1,
      fun _ => ((startRows_iff one h len run).2.2.mp ok).2⟩⟩⟩
  · rename_i no
    obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h,fun ok => ⟨ok,fun _ => ⟨rfl,fun ne => False.elim (no (bne_iff_ne.mpr ne))⟩⟩⟩

private theorem fresh_end (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {sw : ℕ} {initial terminal : Array Linear}
    (run : (endStep l sw initial terminal).run a = .ok ((),b)) : fresh z b := by
  rw [endStep] at run
  split at run
  · obtain ⟨out,d,hash,write⟩ := split_run run
    exact (keeps_publish one out write (digest_sound one h hash).1).1
  · exact (keeps_publish one terminal run h).1

private theorem end_sound (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {sw : ℕ} {initial terminal : Array Linear}
    (run : (endStep l sw initial terminal).run a = .ok ((),b)) (ok : valid z b) :
    valid z a ∧ (terminal.size = 4 → (l.mode ≠ .history →
      rootWords z 1 = Endpoint.words z initial) →
      StateRelation z l sw (Endpoint.words z initial) (Endpoint.words z terminal)) := by
  rw [endStep] at run
  split at run
  · rename_i yes
    obtain ⟨out,d,hash,write⟩ := split_run run
    obtain ⟨hd,_,step⟩ := digest_sound one h hash
    have middle := (keeps_publish one _ write hd).2 ok
    obtain ⟨start,value⟩ := step middle
    have len : out.size = 4 := by
      simpa [Endpoint.words] using (congrArg List.length value).trans (Joint.digest_length _ _)
    refine ⟨start,fun _ _ => ?_⟩
    have eq := ((publish_iff one hd len write).2.2.mp ok).2
    rw [value,JointProgram.historyWords,Endpoint.words_append, Endpoint.words_append,
      Endpoint.words_append] at eq
    rw [StateRelation,ite_eq_left yes]
    exact eq
  · rename_i no
    refine ⟨(keeps_publish one _ run h).2 ok,fun len first => ?_⟩
    rw [StateRelation,ite_eq_right no]
    exact ⟨first (fun e => no (beq_iff_eq.mpr e)),((publish_iff one h len run).2.2.mp ok).2⟩

private theorem count_eq {l : Layout} (run : (checkCount l).run a = .ok ((),b)) : a = b := by
  rw [checkCount,run_get] at run
  split at run
  · exact (Prod.mk.inj (Except.ok.inj run)).2
  · contradiction

private theorem words_len (z : Memory.Env) (xs : Array Linear) :
    (Endpoint.words z xs).length = xs.size := by simp [Endpoint.words]

private theorem boundary_len {m : Transition} {header ram state : List F} :
    (boundaryHash m header ram state).length = 4 := Joint.digest_length _ _

private abbrev Batch := Array Linear × Array Linear × Linear

private def readSlot (l : Layout) (i : ℕ) (s : Batch) : Emit (ForInStep Batch) := do
  let op := Slot.columns l.geometry (Builder.bit (← get))
  emitRows (op.rows s.2.2)
  modify fun b => Builder.mk (Builder.next b) (Builder.bit b + l.slotWidth) (Builder.defines b)
    (Builder.a b) (Builder.b b) (Builder.c b) (Builder.s b) (Builder.gates b)
  let src := s.1.push (op.record JointProgram.source)
  let dst := s.2.1.push (op.record JointProgram.target)
  let prior ← if i + 1 < l.slots then bindValue (s.2.2 + var op.active) else pure s.2.2
  return .yield (src,dst,prior)

private def accesses (z : Memory.Env) (l : Layout) (start k : ℕ) : ℕ → List (Joint.Access l.geometry)
  | 0 => []
  | n+1 =>
    let bits := (Slot.columns l.geometry start).values z
    (bits,natWord k) :: accesses z l (start+l.slotWidth) (Joint.advance k bits.decode) n

private def records (l : Layout) (r : JointProgram.Record) (start : ℕ) : ℕ → List Linear
  | 0 => []
  | n+1 => (Slot.columns l.geometry start).record r :: records l r (start+l.slotWidth) n

private theorem readSlot_sound (one : z 0 = 1) (h : fresh z a) {l : Layout} {s : Batch}
    {i : ℕ} {step : ForInStep Batch} (run : (readSlot l i s).run a = .ok (step,b)) :
    let op := Slot.columns l.geometry (Builder.bit a)
    ∃ prior, step = .yield (s.1.push (op.record JointProgram.source),
       s.2.1.push (op.record JointProgram.target),prior) ∧
      fresh z b ∧ Builder.bit b = Builder.bit a + l.slotWidth ∧
      (valid z b → valid z a ∧ RowsHold z (op.rows s.2.2) ∧
       (i+1 < l.slots → prior.eval z = (s.2.2 + var op.active).eval z)) := by
  intro op
  rw [readSlot,run_get] at run
  obtain ⟨_,d,slot,run⟩ := split_run run
  obtain ⟨hd,bit,_,eq⟩ := emitRows_iff one h slot
  obtain ⟨_,e,inc,run⟩ := split_run run
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj inc)
  split at run
  · obtain ⟨prior,e,bound,fin⟩ := split_run run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,_,width,val,defn⟩ := bind_iff one (z := z) (by exact hd) bound
    refine ⟨prior,rfl,he,width.trans (congrArg (· + l.slotWidth) bit),fun ok => ?_⟩
    obtain ⟨hv,v⟩ := defn.mp ok
    obtain ⟨ha,hs⟩ := eq.mp hv
    exact ⟨ha,hs,fun _ => by rw [val,Lin.eval_var]; exact v.symm⟩
  · rename_i no
    rw [pure_bind] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨_,rfl,hd,congrArg (· + l.slotWidth) bit,fun ok =>
      ⟨(eq.mp ok).1,(eq.mp ok).2,fun yes => (no yes).elim⟩⟩

private theorem slots_sound (one : z 0 = 1) (h : fresh z a) {l : Layout}
    {s t : Batch} {i n : ℕ} (size : i+n = l.slots)
    (run : (forIn (List.range' i n) s (readSlot l)).run a = .ok (t,b)) :
    fresh z b ∧ Builder.bit b = Builder.bit a + n*l.slotWidth ∧
      t.1.toList = s.1.toList ++ records l JointProgram.source (Builder.bit a) n ∧
      t.2.1.toList = s.2.1.toList ++ records l JointProgram.target (Builder.bit a) n ∧
      (valid z b → valid z a ∧ ∀ k, s.2.2.eval z = natWord k →
       Joint.Checked l.geometry k (accesses z l (Builder.bit a) k n)) := by
  induction n generalizing i a s with
  | zero =>
    rw [List.range'_zero,List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    simp [h,records,accesses,Joint.Checked]
  | succ n ih =>
    rw [List.range'_succ,List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    obtain ⟨prior,rfl,hd,bits,val⟩ := readSlot_sound one h step
    let op := Slot.columns l.geometry (Builder.bit a)
    obtain ⟨hb,pos,src,dst,rest⟩ := ih hd (s :=
      (s.1.push (op.record JointProgram.source),s.2.1.push (op.record JointProgram.target),prior))
      (i := i+1) (by omega) tail
    refine ⟨hb,by rw [pos,bits,Nat.succ_mul]; omega,?_,?_,fun ok => ?_⟩
    · rw [src,bits,records,Array.toList_push,List.append_assoc]; rfl
    · rw [dst,bits,records,Array.toList_push,List.append_assoc]; rfl
    obtain ⟨good,next⟩ := rest ok
    obtain ⟨ha,rows,eq⟩ := val good
    refine ⟨ha,fun k clock => ?_⟩
    rw [accesses,Joint.Checked]
    refine ⟨rfl,(Slot.rows_iff op z s.2.2 k clock).mp rows,?_⟩
    cases n with
    | zero => trivial
    | succ n =>
      rw [← bits]
      exact next _ ((eq (by omega)).trans (Slot.next_count op z s.2.2 clock rows))

private theorem next_range (i n : ℕ) (h : i < n) :
    Std.Stream.next? ([i:n] : Std.Legacy.Range) = some (i, [i+1:n]) := by
  change (if i < n then some (i,[i+1:n]) else none) = _
  rw [ite_eq_left h]

private def ramSource (l : Layout) (i : ℕ) (v : Linear) : Linear :=
  v + Lin.ofConst (natWord (l.rom + i) * l.stride)

private def ramTarget (l : Layout) (i : ℕ) (v stamp : Linear) : Linear :=
  ramSource l i (v + Lin.smul (natWord (2^32)) stamp)

private def stampForms (l : Layout) (start i : ℕ) : List Linear → List Linear
  | [] => []
  | v::vs => ramTarget l i v (pack start l.stampWidth) ::
     stampForms l (start+l.stampWidth) (i+1) vs

private abbrev Indexed (α : Type) := α × Std.Legacy.Range

private def stampStep (l : Layout) (v : Linear) (s : Indexed (Array Linear)) :
    Emit (ForInStep (Indexed (Array Linear))) :=
  match Std.Stream.next? s.2 with
  | none => pure (.done s)
  | some (i,r) => do
    let stamp ← takeBits l.stampWidth
    return .yield (s.1.push (ramTarget l i v stamp),r)

private theorem stamps_sound (one : z 0 = 1) (h : fresh z a) {l : Layout} {xs : List Linear}
    {s : Array Linear} {t : Indexed (Array Linear)} {i n : ℕ} (size : i + xs.length = n)
    (run : (forIn xs (s,[i:n]) (stampStep l)).run a = .ok (t,b)) :
    fresh z b ∧ t.1.toList = s.toList ++ stampForms l (Builder.bit a) i xs ∧
    (valid z b → valid z a ∧ Bits z (Builder.bit a) (xs.length*l.stampWidth)) := by
  induction xs generalizing a s i with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    simp [h,stampForms,Bits]
  | cons x xs ih =>
    rw [List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    simp only [stampStep,next_range i n (by simp at size; omega)] at step
    obtain ⟨stamp,e,col,fin⟩ := split_run step
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,pos,rfl,val⟩ := takeBits_iff one h col
    obtain ⟨hb,seq,rest⟩ := ih he (s := s.push (ramTarget l i x (pack (Builder.bit a) l.stampWidth)))
      (i := i+1) (by simp at size; omega) tail
    refine ⟨hb,by rw [seq,pos,stampForms,Array.toList_push,List.append_assoc]; rfl,fun ok => ?_⟩
    obtain ⟨good,high⟩ := rest ok
    obtain ⟨prev,low⟩ := val.mp good
    refine ⟨prev,fun j hj => ?_⟩
    by_cases lt : j < l.stampWidth
    · exact low j lt
    rw [List.length_cons,Nat.succ_mul] at hj
    rw [pos] at high
    rw [show Builder.bit a+j = Builder.bit a+l.stampWidth+(j-l.stampWidth) by omega]
    exact high _ (by omega)

private def srcForms (l : Layout) (rom ram : Array Linear) (start : ℕ) :=
  (rom ++ ram.mapIdx (ramSource l)).toList ++ records l JointProgram.source start l.slots

private def dstForms (l : Layout) (last : Array Linear) (start : ℕ) :=
  records l JointProgram.target start l.slots ++
    stampForms l (start+l.slots*l.slotWidth+l.ram*32) 0 last.toList

private theorem ops_sound (one : z 0 = 1) (h : fresh z a) {l : Layout} {rom ram : Array Linear}
    {out : Array Linear × Array Linear × Array Linear}
    (run : (operations l rom ram).run a = .ok (out,b)) :
    fresh z b ∧ out.2.2.toList = ramForms (Builder.bit a+l.slots*l.slotWidth) l.ram ∧
      out.1.toList = srcForms l rom ram (Builder.bit a) ∧
      out.2.1.toList = dstForms l out.2.2 (Builder.bit a) ∧
      (valid z b → valid z a ∧ Joint.Checked l.geometry 0 (accesses z l (Builder.bit a) 0 l.slots) ∧
       Bits z (Builder.bit a+l.slots*l.slotWidth) (l.ram*32) ∧
       Bits z (Builder.bit a+l.slots*l.slotWidth+l.ram*32) (l.ram*l.stampWidth)) := by
  rw [operations] at run
  obtain ⟨s,d,slots,rest⟩ := split_run run
  simp only [Std.Legacy.Range.forIn_eq_forIn_range',Std.Legacy.Range.size,Nat.sub_zero,
    Nat.add_sub_cancel,Nat.div_one] at slots
  let initial : Batch := (rom ++ ram.mapIdx (fun i v =>
    v + Lin.ofConst (natWord (l.rom+i)*l.stride)),#[],0)
  obtain ⟨hd,pos,src,dst,check⟩ := slots_sound one h (l := l) (i := 0) (n := l.slots)
    (s := initial) (by omega) slots
  obtain ⟨last,e,final,stampLoop⟩ := split_run rest
  obtain ⟨he,bit,mem,good⟩ := ram_iff one hd final
  obtain ⟨t,f,stamps,done⟩ := split_run stampLoop
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  rw [← Array.forIn_toList] at stamps
  obtain ⟨hf,seq,rest⟩ := stamps_sound one he (s := s.2.1) (l := l) (i := 0) (n := last.size)
    (by simp) stamps
  have len : last.toList.length = l.ram := by
    rw [mem]
    generalize Builder.bit d = p
    generalize l.ram = n
    induction n generalizing p with
    | zero => rfl
    | succ n ih => simp only [ramForms,List.length_cons,ih]
  rw [pos] at mem good bit
  rw [bit,len] at rest
  rw [bit,dst] at seq
  refine ⟨hf,mem,src,seq,fun ok => ?_⟩
  obtain ⟨v,st⟩ := rest ok
  obtain ⟨w,fin⟩ := good.mp v
  obtain ⟨prev,checked⟩ := check w
  exact ⟨prev,checked 0 (by simp [initial,natWord_zero]),fin,st⟩

local instance : Inhabited Linear := ⟨0⟩

private abbrev Wires := Array (Linear × ℕ)
private def wireValue (z : Memory.Env) (ws : Wires) (j : ℕ) : F := ws[j]!.1.eval z

private def attach (f : Linear) : Emit (Linear × ℕ) := do
  return (← bindValue f,1)

private theorem attach_sound (one : z 0 = 1) (h : fresh z a) {xs : List Linear} {ys : List (Linear × ℕ)}
    (run : (xs.mapM attach).run a = .ok (ys,b)) :
    fresh z b ∧ (valid z b → valid z a ∧ (ys.map fun v => v.1.eval z) = evalAll z xs) := by
  induction xs generalizing ys a with
  | nil =>
    rw [List.mapM_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h, fun good => ⟨good,rfl⟩⟩
  | cons x xs ih =>
    rw [List.mapM_cons] at run
    obtain ⟨v,d,step,run⟩ := split_run run
    obtain ⟨tail,e,rest,fin⟩ := split_run run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    rw [attach] at step
    obtain ⟨f,c,defn,rc⟩ := split_run step
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj rc)
    obtain ⟨hd,_,_,rfl,eq⟩ := bind_iff one h defn
    obtain ⟨hb,sound⟩ := ih hd rest
    refine ⟨hb,fun ok => ?_⟩
    obtain ⟨prev,vals⟩ := sound ok
    obtain ⟨ha,expr⟩ := eq.mp prev
    refine ⟨ha,?_⟩
    rw [List.map_cons,vals,Lin.eval_var]
    exact congrArg (· :: evalAll z xs) expr.symm

private def switchStep (start : ℕ) (sw : Switch) (s : Indexed Wires) :
    Emit (ForInStep (Indexed Wires)) :=
  match Std.Stream.next? s.2 with
  | none => pure (.done s)
  | some (i,rest) => do
    let (a,na) := s.1[sw.first]!
    let (b,nb) := s.1[sw.second]!
    let x := var (start+i)
    let (u,v) := JointProgram.switchGuard a b x
    emit (.zeroProduct u v)
    let y := JointProgram.switchOther a b x
    let count := na+nb+1
    let w := s.1.push (x,1)
    if sw.rightLive && count > JointProgram.routeTermCap then
      return .yield (w.push (← bindValue y,1),rest)
    else return .yield (w.push (y,count),rest)

private theorem switch_sound (one : z 0 = 1) (h : fresh z a) {sw : Switch} {w : Wires}
    {i n start : ℕ} {st : ForInStep (Indexed Wires)} (lt : i < n)
    (run : (switchStep start sw (w,[i:n])).run a = .ok (st,b)) :
    ∃ x y, st = .yield ((w.push x).push y,[i+1:n]) ∧ fresh z b ∧
      (valid z b → valid z a ∧
       [x.1.eval z,y.1.eval z].Perm [wireValue z w sw.first,wireValue z w sw.second]) := by
  simp only [switchStep,next_range i n lt] at run
  obtain ⟨_,d,gate,rest⟩ := split_run run
  obtain ⟨hd,guard⟩ := emit_iff one h gate
  let a₀ := w[sw.first]!.1
  let b₀ := w[sw.second]!.1
  let x := var (start+i)
  let y := JointProgram.switchOther a₀ b₀ x
  have step (ok : valid z d) :
      valid z a ∧ [x.eval z,y.eval z].Perm [wireValue z w sw.first,wireValue z w sw.second] := by
    obtain ⟨prev,eq⟩ := guard.mp ok
    refine ⟨prev,?_⟩
    rcases (Slot.switch_iff a₀ b₀ x z).mp eq with (⟨p,q⟩|⟨p,q⟩)
    · rw [p,show y.eval z = _ from q]
      exact List.Perm.refl _
    · rw [p,show y.eval z = _ from q]
      exact List.Perm.swap _ _ _
  split at rest
  · obtain ⟨f,e,defn,fin⟩ := split_run rest
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,_,_,rfl,eq⟩ := bind_iff one hd defn
    refine ⟨_,_,rfl,he,fun ok => ?_⟩
    obtain ⟨v,eval⟩ := eq.mp ok
    rw [Lin.eval_var, ← eval]
    exact step v
  · obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj rest)
    exact ⟨_,_,rfl,hd,step⟩

private def Reads (wire : ℕ → F) (z : Memory.Env) (ws : Wires) : Prop :=
  ∀ i < ws.size, wire i = wireValue z ws i

private theorem push_reads {wire : ℕ → F} {x : Linear × ℕ} {ws : Wires}
    (r : Reads wire z (ws.push x)) : Reads wire z ws ∧ wire ws.size = x.1.eval z := by
  constructor
  · intro i hi
    have lt : i < (ws.push x).size := by simp; omega
    rw [r i lt,wireValue,wireValue,getElem!_pos (ws.push x) _ lt,getElem!_pos ws _ hi,Array.getElem_push_lt hi]
  · have lt : ws.size < (ws.push x).size := by simp
    rw [r _ lt,wireValue,getElem!_pos (ws.push x) _ lt,Array.getElem_push_eq]

private def Bounded (n : ℕ) (xs : List Switch) : Prop :=
  ∀ i : Fin xs.length, xs[i].first < n+2*i.val ∧ xs[i].second < n+2*i.val

private def Permutes (wire : ℕ → F) (n : ℕ) (xs : List Switch) : Prop :=
  ∀ i : Fin xs.length, [wire (n+2*i.val), wire (n+2*i.val+1)].Perm
    [wire xs[i].first, wire xs[i].second]

private theorem switches_sound (one : z 0 = 1) (h : fresh z a) {xs : List Switch} {w : Wires}
    {i n start : ℕ} {t : Indexed Wires} (size : i + xs.length = n)
    (run : (forIn xs (w,[i:n]) (switchStep start)).run a = .ok (t,b)) :
    fresh z b ∧ (valid z b → valid z a ∧ (Bounded w.size xs → ∀ wire, Reads wire z t.1 →
      Reads wire z w ∧ Permutes wire w.size xs)) := by
  induction xs generalizing a w i with
  | nil =>
    rw [List.forIn_nil] at run
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj run)
    exact ⟨h,fun v => ⟨v,fun _ _ r => ⟨r,fun j => Fin.elim0 j⟩⟩⟩
  | cons sw xs ih =>
    rw [List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    obtain ⟨x,y,rfl,hd,validStep⟩ := switch_sound one h (by simp at size; omega) step
    obtain ⟨hb,rest⟩ := ih hd (w := (w.push x).push y) (i := i+1) (by simp at size; omega) tail
    refine ⟨hb,fun ok => ?_⟩
    obtain ⟨v,perm⟩ := rest ok
    obtain ⟨prev,pair⟩ := validStep v
    refine ⟨prev,fun bounds wire read => ?_⟩
    have bound : Bounded ((w.push x).push y).size xs := by
      intro j
      have q := bounds j.succ
      simp only [Fin.getElem_fin,Fin.val_succ,List.getElem_cons_succ] at q ⊢
      simp only [Array.size_push]
      omega
    obtain ⟨rd,p⟩ := perm bound wire read
    obtain ⟨rd,ey⟩ := push_reads rd
    obtain ⟨rd,ex⟩ := push_reads rd
    refine ⟨rd,?_⟩
    intro j
    cases j using Fin.cases with
    | zero =>
      have q := bounds 0
      simp only [Fin.val_zero,Fin.getElem_fin,List.getElem_cons_zero,Nat.mul_zero,Nat.add_zero] at q ⊢
      rw [Array.size_push] at ey
      rw [ex,ey,rd _ q.1,rd _ q.2]
      exact pair
    | succ j =>
      have q := p j
      simp only [Fin.getElem_fin,Fin.val_succ,List.getElem_cons_succ,Array.size_push] at q ⊢
      rw [show w.size+2*(j.val+1) = w.size+1+1+2*j.val by omega]
      exact q

private theorem read_sources {w : Wires} {wire : ℕ → F} (r : Reads wire z w) :
    (List.range w.size).map wire = w.toList.map fun x => x.1.eval z := by
  apply List.ext_getElem (by simp)
  intro i hi _
  have lt : i < w.size := by simpa using hi
  rw [List.getElem_map,List.getElem_map,List.getElem_range,Array.getElem_toList,r i lt,
    wireValue,getElem!_pos w _ lt]

private def targetStep (w : Wires) (i : ℕ) (s : Subarray Linear) :
    Emit (ForInStep (Subarray Linear)) :=
  match Std.Stream.next? s with
  | none => pure (.done s)
  | some (target,rest) => do
    emit (.output w[i]!.1 target)
    return .yield rest

private theorem next_value (s : Subarray Linear) (pos : 0 < s.toList.length) :
    ∃ x t, Std.Stream.next? s = some (x,t) ∧ s.toList = x::t.toList := by
  have lt : s.start < s.stop := by
    rw [Subarray.length_toList, Subarray.size_eq] at pos
    omega
  simp only [Std.Stream.next?,lt,↓reduceDIte,Option.some.injEq,
    Prod.mk.injEq]
  refine ⟨_,_,⟨rfl,rfl⟩,?_⟩
  rw [Subarray.toList_eq,Subarray.toList_eq]
  change (s.array.extract s.start s.stop).toList = _ ::
    (s.array.extract (s.start+1) s.stop).toList
  rw [Array.toList_extract,Array.toList_extract,List.extract_eq_take_drop,List.extract_eq_take_drop]
  rw [List.drop_eq_getElem_cons (show s.start < s.array.toList.length by
    rw [Array.length_toList];exact lt.trans_le s.stop_le_array_size)]
  rw [show s.stop-s.start = (s.stop-(s.start+1))+1 by omega,List.take_succ_cons]
  rfl

private theorem targets_sound (one : z 0 = 1) (h : fresh z a) {w : Wires}
    {xs : List ℕ} {s t : Subarray Linear}
    (run : (forIn xs s (targetStep w)).run a = .ok (t,b)) :
    fresh z b ∧ (valid z b → valid z a ∧
      (xs.length = s.toList.length → xs.map (wireValue z w) = evalAll z s.toList)) := by
  have keeps : Keeps z (forIn xs s (targetStep w)) := by
    apply keeps_list
    intro i u
    rw [targetStep]
    split
    · exact keeps_pure _
    · exact keeps_bind (keeps_emit one _ _) (fun _ => keeps_pure _)
  obtain ⟨hb,prev⟩ := keeps run h
  refine ⟨hb,fun ok => ⟨prev ok,fun len => ?_⟩⟩
  clear keeps prev hb
  induction xs generalizing a s with
  | nil => rw [List.eq_nil_of_length_eq_zero len.symm]; rfl
  | cons i xs ih =>
    rw [List.length_cons] at len
    obtain ⟨x,u,next,seq⟩ := next_value s (by omega)
    rw [List.forIn_cons] at run
    obtain ⟨st,d,step,tail⟩ := split_run run
    rw [targetStep,next] at step
    obtain ⟨_,e,emitRow,fin⟩ := split_run step
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj fin)
    obtain ⟨he,eq⟩ := emit_iff one h emitRow
    have good : valid z e := by
      have k : Keeps z (forIn xs u (targetStep w)) := by
        apply keeps_list
        intro j y
        rw [targetStep]
        split
        · exact keeps_pure _
        · exact keeps_bind (keeps_emit one _ _) (fun _ => keeps_pure _)
      exact (k tail he).2 ok
    have row := (eq.mp good).2
    rw [Row.output_holds] at row
    rw [seq,List.length_cons] at len
    rw [seq,List.map_cons,ih he tail (by omega : xs.length = u.toList.length)]
    exact congrArg (· :: evalAll z u.toList) row

private theorem stream_values (a : Array Linear) :
    (Std.toStream a : Subarray Linear).toList = a.toList := by
  change a[*...*].toList = a.toList
  simp

private theorem route_sound (one : z 0 = 1) (h : fresh z a)
    {r : Routing} {start : ℕ} {src dst : Array Linear}
    (run : (routeRows r start src dst).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b → valid z a ∧ (r.validate src.size dst.size →
      (Endpoint.words z dst : Multiset F) ≤ Endpoint.words z src)) := by
  rw [routeRows] at run
  obtain ⟨w,d,initial,run⟩ := split_run run
  rw [Array.mapM_eq_mapM_toList,← bind_pure_comp] at initial
  obtain ⟨ws,e,loop,done⟩ := split_run initial
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Except.ok.inj done)
  obtain ⟨he,init⟩ := attach_sound one h loop
  obtain ⟨t,f,switches,rest⟩ := split_run run
  rw [← Array.forIn_toList] at switches
  obtain ⟨hf,perm⟩ := switches_sound one he (w := ws.toArray) (i := 0) (n := r.switches.size)
    (start := start) (by simp) switches
  obtain ⟨u,g,targets,last⟩ := split_run rest
  obtain ⟨_,rfl⟩ := Prod.mk.inj (Except.ok.inj last)
  rw [← Array.forIn_toList] at targets
  obtain ⟨hg,outputs⟩ := targets_sound one hf (w := t.1) targets
  refine ⟨hg,fun ok => ?_⟩
  obtain ⟨vf,result⟩ := outputs ok
  obtain ⟨ve,sound⟩ := perm vf
  obtain ⟨va,values⟩ := init ve
  refine ⟨va,fun validate => ?_⟩
  apply Routing.covers (r := r) (by simpa only [words_len] using validate)
  intro bounds width _
  rw [stream_values] at result
  rw [words_len] at width
  have len : ws.toArray.size = (Endpoint.words z src).length := by
    rw [List.size_toArray,← List.length_map (f := fun x : Linear × ℕ => x.1.eval z),values]
    rfl
  have checked : Bounded ws.toArray.size r.switches.toList := by
    rw [len]
    intro j
    simpa only [Fin.getElem_fin,Array.getElem_toList] using
      bounds ⟨j.val,by simp⟩
  obtain ⟨read,step⟩ := sound checked (wireValue z t.1) (fun _ _ => rfl)
  refine ⟨wireValue z t.1,?_,?_,result (by simp [width])⟩
  · rw [← len,read_sources read,List.toList_toArray,values]
    rfl
  · rw [← len]
    intro j
    simpa only [Fin.getElem_fin,Array.getElem_toList] using
      step ⟨j.val,by simp⟩

private def equations (z : Memory.Env) (l : Layout) (app : Fragment) (route : Routing)
    (img : Image Linear) (start : ℕ) : Prop :=
  let first := (ramForms start l.ram).toArray
  let ops := start + l.ram*32
  let fin := ops + l.slots*l.slotWidth
  let last := (ramForms fin l.ram).toArray
  let src := srcForms l img.sources first ops
  let dst := dstForms l last ops
  RowsHold z app.gates.toList ∧
  Bits z start (l.ram*32) ∧
  Joint.Checked l.geometry 0 (accesses z l ops 0 l.slots) ∧
  Bits z fin (l.ram*32) ∧
  Bits z (fin + l.ram*32) (l.ram*l.stampWidth) ∧
  (route.validate src.length dst.length →
    (evalAll z dst : Multiset F) ≤ evalAll z src) ∧
  StateRelation z l route.switches.size
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z first)
      (Endpoint.words z (Endpoint.columns l.stateCol l.width)))
    (boundaryHash l.mode (Endpoint.words z img.header) (Endpoint.words z last)
      (Endpoint.words z app.output))

private theorem stages_sound (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {app : Fragment} {route : Routing} {img : Image Linear}
    (run : (build l app route img).run a = .ok ((),b)) :
    fresh z b ∧ (valid z b → equations z l app route img (Builder.bit a)) := by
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
  obtain ⟨h₁,pos₁,mem₁,s₁⟩ := ram_iff one h r₁
  obtain ⟨h₂,pos₂,s₂⟩ := boundary_sound one h₁ r₂
  obtain ⟨h₃,s₃⟩ := begin_sound one h₂ r₃
  obtain ⟨h₄,mem₂,src,dst,s₄⟩ := ops_sound one h₃ r₄
  obtain ⟨h₅,s₅⟩ := route_sound one h₄ r₅
  obtain ⟨h₆,_,_,s₆⟩ := emitRows_iff one h₅ r₆
  obtain ⟨h₇,_,s₇⟩ := boundary_sound one h₆ r₇
  refine ⟨fresh_end one h₇ r₈,fun ok => ?_⟩
  obtain ⟨v₇,s₈⟩ := end_sound one h₇ r₈ ok
  obtain ⟨v₆,final⟩ := s₇ v₇
  obtain ⟨v₅,rows⟩ := s₆.mp v₆
  obtain ⟨v₄,perm⟩ := s₅ v₅
  obtain ⟨v₃,ops,fin,stamps⟩ := s₄ v₄
  obtain ⟨v₂,start⟩ := s₃ v₃
  obtain ⟨v₁,first⟩ := s₂ v₂
  have len₁ : initial.size = 4 := by rw [← words_len z,first,boundary_len]
  have len₂ : terminal.size = 4 := by rw [← words_len z,final,boundary_len]
  obtain ⟨pos₃,beginning⟩ := start len₁
  have pos := pos₃.trans (pos₂.trans pos₁)
  rw [pos] at mem₂ src dst ops fin stamps
  have init : (ramForms (Builder.bit a) l.ram).toArray = ram := by
    rw [← mem₁,Array.toArray_toList]
  have term : (ramForms (Builder.bit a + l.ram*32+l.slots*l.slotWidth) l.ram).toArray = last := by
    rw [← mem₂,Array.toArray_toList]
  dsimp only [equations]
  rw [init,term]
  refine ⟨rows,(s₁.mp v₁).2,ops,fin,stamps,?_,first ▸ final ▸ s₈ len₂ beginning⟩
  rw [← src,← dst,Array.length_toList,Array.length_toList]
  exact perm

private theorem keeps_build (one : z 0 = 1) (h : fresh z a)
    {l : Layout} {app : Fragment} {route : Routing} {img : Image Linear}
    (run : (build l app route img).run a = .ok ((),b)) : fresh z b :=
  (stages_sound one h run).1

def Relates (z : Memory.Env) (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) : Prop :=
  equations z l app (routingPlan l.slots l.rom l.ram) (concrete l rom) 9

private def initialBuilder (l : Layout) (route : Routing) : Builder :=
  Builder.mk (l.switchCol + route.switches.size + l.mode.txWords) 9 #[] #[] #[] #[] #[] (Erased.mk [])

def Emits (l : Layout) (app : Fragment) (rom : Vector ℕ l.rom) (rows : List Gate) : Prop :=
  let route := routingPlan l.slots l.rom l.ram
  ∃ b, (build l app route (concrete l rom)).run (initialBuilder l route) = .ok ((),b) ∧
    (Builder.gates b).out = rows

private theorem initial_fresh (l : Layout) (route : Routing) : fresh z (initialBuilder l route) := by
  simp [fresh, emptyTail, valid, initialBuilder, height, dot, rowsHold_nil]

private theorem matrices_iff {r : Registration}
    (cells : r.cells = #[Builder.a b,Builder.b b,Builder.c b,Builder.s b])
    (defs : r.defines = Builder.defines b) : Satisfies z r ↔ valid z b := by
  simp [Satisfies,cells,defs,valid,height]

private theorem extract_build {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {r : Registration} (ok : register l app rom = .ok r) :
    let route := routingPlan l.slots l.rom l.ram
    ∃ b, (build l app route (concrete l rom)).run (initialBuilder l route) = .ok ((),b) ∧
      r.cells = #[Builder.a b,Builder.b b,Builder.c b,Builder.s b] ∧ r.defines = Builder.defines b := by
  unfold register at ok
  cases hg : checkGeometry l rom with
  | error e => rw [hg] at ok; contradiction
  | ok _ =>
    rw [hg] at ok
    change lower l app (concrete l rom) = .ok r at ok
    unfold lower at ok
    dsimp only at ok
    split at ok <;> try contradiction
    split at ok <;> try contradiction
    let route := routingPlan l.slots l.rom l.ram
    cases hb : (build l app route (concrete l rom)).run (initialBuilder l route) with
    | error e => simp [route,initialBuilder] at hb; rw [hb] at ok; contradiction
    | ok pair =>
      obtain ⟨_,b⟩ := pair
      refine ⟨b,hb,?_⟩
      simp [route,initialBuilder] at hb
      rw [hb] at ok
      simp [Bind.bind, Except.bind] at ok
      split at ok <;> try contradiction
      cases ok
      exact ⟨rfl,rfl⟩

theorem register_iff {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {r : Registration} (ok : register l app rom = .ok r) :
    ∃ rows, Emits l app rom rows ∧
      ∀ z : Memory.Env, z 0 = 1 → (Satisfies z r ↔ RowsHold z rows) := by
  obtain ⟨b,run,cells,defs⟩ := extract_build ok
  refine ⟨_,⟨b,run,rfl⟩,fun env one => ?_⟩
  exact (matrices_iff cells defs).trans (keeps_build one (initial_fresh ..) run).2

#audit_axioms CreateHistory.JointCircuit.Lowering.register_iff

theorem validated_iff {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {prior inputs assignment : Array ℕ} {data trace : ByteArray} {r : Registration}
    (ok : Native.validate l app rom prior inputs data trace = some (r,assignment)) :
    ∃ rows, Emits l app rom rows ∧
      ∀ z : Memory.Env, z 0 = 1 → (Satisfies z r ↔ RowsHold z rows) :=
  register_iff ((Native.validate_iff ..).mp ok).2.2.1

#audit_axioms CreateHistory.JointCircuit.Lowering.validated_iff

theorem register_sound {l : Layout} {app : Fragment} {rom : Vector ℕ l.rom}
    {r : Registration} (ok : register l app rom = .ok r)
    (one : z 0 = 1) (sat : Satisfies z r) : Relates z l app rom := by
  obtain ⟨b,run,cells,defs⟩ := extract_build ok
  exact (stages_sound one (initial_fresh ..) run).2 ((matrices_iff cells defs).mp sat)

#audit_axioms CreateHistory.JointCircuit.Lowering.register_sound

private theorem ram_length (start n : ℕ) : (ramForms start n).length = n := by
  induction n generalizing start <;> simp_all [ramForms]

private theorem records_length (l : Layout) (r : JointProgram.Record) (start n : ℕ) :
    (records l r start n).length = n := by
  induction n generalizing start <;> simp_all [records]

private theorem stamp_length (l : Layout) (start i : ℕ) (xs : List Linear) :
    (stampForms l start i xs).length = xs.length := by
  induction xs generalizing start i <;> simp_all [stampForms]

private theorem route_sizes (l : Layout) (rom : Vector ℕ l.rom)
    (ok : Native.checkRouting l = true) :
    let ops := 9 + l.ram*32
    let first := (ramForms 9 l.ram).toArray
    let last := (ramForms (ops+l.slots*l.slotWidth) l.ram).toArray
    (routingPlan l.slots l.rom l.ram).validate
      (srcForms l (concrete l rom).sources first ops).length (dstForms l last ops).length = true := by
  simpa [Native.checkRouting,Nat.add_assoc,srcForms,dstForms,concrete,stamp_length,records_length,ram_length] using ok

end CreateHistory.JointCircuit.Lowering
