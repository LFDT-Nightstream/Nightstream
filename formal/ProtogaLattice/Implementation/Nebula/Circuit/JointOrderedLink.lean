import ProtogaLattice.Implementation.Nebula.Circuit.JointOrdered

/-! # DR-041. Six-bit step offsets and the two ordered links -/

namespace ProtogaLattice.Exec.Memory.Joint.Ordered

open Endpoints
open Fin.CommRing

private def allZero : List Expr → Expr
  | [] => 1
  | b :: bs => (1 - b) * allZero bs

private theorem allZero_eval (v : Env) (es : List Expr)
    (bits : ∀ x ∈ es.map (Expr.eval v), IsBit x) :
    (allZero es).eval v = if ∀ x ∈ es.map (Expr.eval v), x = 0 then 1 else 0 := by
  induction es with
  | nil => simp [allZero]
  | cons b bs ih =>
    obtain ⟨bit,tail⟩ := List.forall_mem_cons.mp bits
    simp only [allZero,Expr.eval_hmul,Expr.eval_sub,Expr.eval_one,ih tail,List.map_cons,
      List.forall_mem_cons]
    rcases bit with h|h <;> simp [h]
    tauto

private def bits := vars 6 8

private def offset (v : Env) : ℕ := bitsNat (segment 6 8 v)

private theorem offset_lt (v : Env) : offset v < 64 := bitsNat_lt _

private theorem first_eval (v : Env) (valid : ∀ i, IsBit (segment 6 8 v i)) :
    (allZero bits).eval v = if offset v = 0 then 1 else 0 := by
  have all : ∀ x ∈ bits.map (Expr.eval v), IsBit x := by
    rw [bits,vars_eval,List.forall_mem_ofFn_iff]
    exact valid
  rw [allZero_eval v bits all,bits,vars_eval]
  have zero : (∀ i, segment 6 8 v i = 0) ↔ offset v = 0 := by
    refine ⟨StepWitness.bitsNat_zero,fun h => ?_⟩
    have eq := canonical_bits valid
    unfold offset at h
    rw [h] at eq
    intro i
    rw [← eq]
    simp [natBits,bitWord]
  simp only [List.forall_mem_ofFn_iff,zero]

private def stepLink (last : Bool) : HashCheck :=
  let index := Expr.chunk bits
  ⟨0x50474c52414d07, vars 4 0 ++ vars 4 4 ++ [if last then index + 1 else index] ++
    vars 4 (if last then 23 else 19), fun i => if last then 5 + i.val else 9 + (14 + i.val)⟩

private def gate : List Expr :=
  (List.finRange 4).map fun i =>
    Expr.var 18 * (Expr.var (19 + i.val) - Expr.var (4 + i.val))

variable (n : ℕ)

private def bundle (n : ℕ) : Bundle :=
  ⟨27+n,bits.map bitRow ++ [Expr.var 18 - allZero bits] ++ gate,[stepLink false,stepLink true]⟩

private theorem targets :
    ∀ h ∈ (bundle n).hashes, ∀ k, h.target k < 9 + (bundle n).count := by
  intro h hh k
  simp only [bundle,List.mem_cons,List.not_mem_nil,or_false] at hh
  rcases hh with rfl|rfl <;> simp only [stepLink,bundle,Bool.false_eq_true,ite_true,ite_false] <;> omega

private theorem gate_iff (v : Env) (first : v 18 = if offset v = 0 then 1 else 0) :
    ConstraintsHold v gate ↔ (offset v = 0 → segment 4 19 v = segment 4 4 v) := by
  rw [gate,hold_finRange_map]
  by_cases h : offset v = 0 <;>
    simp only [Expr.eval_hmul,Expr.eval_sub,Expr.eval_var,first,h,ite_true,ite_false,
      one_mul,zero_mul,sub_eq_zero,funext_iff,Endpoints.segment,true_implies,false_implies,implies_true]

private theorem holds_iff (z z' : Root) (v : Env) :
    (bundle n).Holds z z' v ↔
      (∀ i, IsBit (segment 6 8 v i)) ∧
      v 18 = (if offset v = 0 then 1 else 0) ∧
      (offset v = 0 → segment 4 19 v = segment 4 4 v) ∧
      link (segment 4 0 v) (segment 4 4 v) (offset v) (segment 4 19 v) = segment 4 14 v ∧
      link (segment 4 0 v) (segment 4 4 v) (offset v + 1) (segment 4 23 v) = z' := by
  rw [checks]
  simp only [bundle,hold_append,hold_bits,hold_single,eval_sub_eq_zero,Expr.eval_var,
    List.forall_mem_cons,List.not_mem_nil,false_implies,implies_true,and_true,and_assoc]
  rw [show bits.map (Expr.eval v) = List.ofFn (segment 6 8 v) from vars_eval ..,
    List.forall_mem_ofFn_iff]
  refine and_congr_right fun good => ?_
  rw [first_eval v good]
  refine and_congr_right fun first => ?_
  rw [gate_iff v first]
  have packed : (Expr.chunk bits).eval v = natWord (offset v) := by
    rw [Expr.eval_chunk,bits,vars_eval]
    exact bitsWord_eq good
  simp only [check,stepLink,Bool.false_eq_true,ite_false,ite_true,List.map_append,List.map_cons,
    List.map_nil,vars_eval,Expr.eval_hadd,Expr.eval_one,packed,
    check_private (show 14 + 4 ≤ 27+n by omega),MemoryApp.startEnv_next,
    link,words,natWord_add]
  rfl


private def select : List (Circuit.Row fieldModulus) :=
  List.ofFn fun i : Fin 4 =>
    let cont := Circuit.Lin.var (9 + (14 + i.val))
    Circuit.Row.product (.var (9 + 18)) (.var (9 + i.val) - cont) (.var (1 + i.val) - cont)

private def checked (b : Bundle) : Circuit.Block fieldModulus 4 :=
  ⟨b.block.k,select ++ b.block.rows⟩

private abbrev LinkWitness (b : Bundle) := Fin (4 + b.block.k) → F

variable {n} {b : Bundle}

private def values (ω : LinkWitness b) : Env := b.values ω

private theorem wire (b : Bundle) (z : Root) (ω : Fin (4 + b.block.k) → F)
    {j : ℕ} (h : j < b.count) :
    b.block.env z ω (9 + j) = b.values ω j := by
  have eq := b.block.env_witness z ω ⟨4+j, by simp only [Bundle.block]; omega⟩
  rw [show 1 + 4 + (4+j) = 9 + j by omega] at eq
  rw [eq,Bundle.values,dite_eq_left h]

private theorem select_iff (b : Bundle) (bound : 27 ≤ b.count)
    (z : Root) (ω : Fin (4 + b.block.k) → F) :
    Circuit.RowsHold (b.block.env z ω) select ↔
      (let v := b.values ω
       ∀ i : Fin 4, v 18 * (v i.val - v (14 + i.val)) = z i - v (14 + i.val)) := by
  rw [select,Circuit.RowsHold,List.forall_mem_ofFn_iff]
  refine forall_congr' fun i => ?_
  rw [Circuit.Row.product_holds,Circuit.Lin.eval_sub,Circuit.Lin.eval_sub,Circuit.Lin.eval_var,
    Circuit.Lin.eval_var,Circuit.Lin.eval_var,Circuit.Lin.eval_var,Circuit.Block.env_state,
    wire b z ω (show 18 < b.count by omega),wire b z ω (show i.val < b.count by omega),
    wire b z ω (show 14 + i.val < b.count by omega)]

private theorem valid_iff (b : Bundle) (bound : 27 ≤ b.count)
    (z : Root) (ω : Fin (4 + b.block.k) → F) :
    (checked b).valid z ω ↔
      (let v := b.values ω
       ∀ i : Fin 4, v 18 * (v i.val - v (14 + i.val)) = z i - v (14 + i.val)) ∧
      b.block.valid z ω := by
  change Circuit.RowsHold (b.block.env z ω) (select ++ b.block.rows) ↔ _
  rw [Circuit.rowsHold_append]
  exact and_congr (select_iff b bound z ω) Iff.rfl

private def prior (ω : LinkWitness b) : Root := segment 4 0 (values ω)
private def initial (ω : LinkWitness b) : Root := segment 4 4 (values ω)
private def before (ω : LinkWitness b) : Root := segment 4 19 (values ω)
private def after (ω : LinkWitness b) : Root := segment 4 23 (values ω)

private theorem select_sound (v : Env) (z : Root)
    (selected : ∀ i : Fin 4, v 18 * (v i.val - v (14 + i.val)) = z i - v (14 + i.val))
    (first : v 18 = if offset v = 0 then 1 else 0)
    (cont : link (segment 4 0 v) (segment 4 4 v) (offset v) (segment 4 19 v) = segment 4 14 v) :
    z = input (segment 4 0 v) (segment 4 4 v) (offset v) (segment 4 19 v) := by
  rw [input,cont]
  funext i
  have row := selected i
  rw [first] at row
  by_cases eq : offset v = 0
  · rw [ite_eq_left eq,one_mul,sub_left_inj] at row
    simpa only [eq,ite_true,Endpoints.segment,Nat.zero_add] using row.symm
  · rw [ite_eq_right eq,zero_mul,eq_comm,sub_eq_zero] at row
    rw [ite_eq_right eq]
    exact row

private theorem links_sound (eq : b = bundle n) {z : Root} {ω : LinkWitness b} (valid : (checked b).valid z ω) :
    let k := offset (values ω)
    (k = 0 → before ω = initial ω) ∧
    z = input (prior ω) (initial ω) k (before ω) ∧
    (checked b).step z ω = link (prior ω) (initial ω) (k + 1) (after ω) := by
  obtain ⟨selected,sat⟩ := (valid_iff b (by rw [eq]; exact Nat.le_add_right 27 n) z ω).mp valid
  have chk : (bundle n).Holds z ((checked b).step z ω) (values ω) := by
    rw [← eq]
    exact b.sound (eq.symm ▸ targets n) sat
  obtain ⟨_,first,start,cont,out⟩ :=
    (holds_iff n z ((checked b).step z ω) (values ω)).mp chk
  exact ⟨start,select_sound _ z selected first cont,out.symm⟩

private def payload (n : ℕ) (ω : LinkWitness b) : Fin (4 + n) → F := segment (4+n) 23 (values ω)

private theorem segment_tail {m k : ℕ} (xs : Fin m → F) (v : Env) (i : ℕ) :
    segment k (m+i) (prepend xs v) = segment k i v := by
  rw [segment_rest,rest_prepend]

private theorem links_complete (eqb : b = bundle n) (P A B : Root) (k : ℕ) (lt : k < 64) (start : k = 0 → B = A)
    (data : Fin (4+n) → F) :
    let z := input P A k B
    ∃ ω : LinkWitness b, (checked b).valid z ω ∧
      (checked b).step z ω = link P A (k+1) (fun i => data (Fin.castAdd n i)) ∧
      before ω = B ∧ payload n ω = data := by
  let cont := link P A k B
  let first : Fin 1 → F := fun _ => if k = 0 then 1 else 0
  let v := prepend P (prepend A (prepend (natBits 6 k) (prepend cont (prepend first
    (prepend B (prepend data (fun _ => 0)))))))
  have hP : segment 4 0 v = P := segment_prepend ..
  have hA : segment 4 4 v = A := segment_at ..
  have hBits : segment 6 8 v = natBits 6 k := by
    rw [show 8 = 4+4 from rfl]
    unfold v
    rw [segment_tail,segment_at]
  have hCont : segment 4 14 v = cont := by
    unfold v
    rw [show 14 = 4+(4+6) from rfl,segment_tail,segment_tail,segment_at]
  have hFirst : v 18 = if k = 0 then 1 else 0 := by
    have eq : segment 1 18 v = first := by
      unfold v
      rw [show 18 = 4+(4+(6+4)) from rfl,segment_tail,segment_tail,segment_tail,segment_at]
    exact congrFun eq 0
  have hB : segment 4 19 v = B := by
    unfold v
    rw [show 19 = 4+(4+(6+(4+1))) from rfl,segment_tail,segment_tail,segment_tail,
      segment_tail,segment_at]
  have hData : segment (4+n) 23 v = data := by
    unfold v
    rw [show 23 = 4+(4+(6+(4+(1+4)))) from rfl,segment_tail,segment_tail,segment_tail,
      segment_tail,segment_tail,segment_at]
  have hLast : segment 4 23 v = fun i => data (Fin.castAdd n i) :=
    funext fun i => congrFun hData (Fin.castAdd n i)
  have hOffset : offset v = k := by rw [offset,hBits,bitsNat_natBits lt]
  let z := input P A k B
  have sat : (bundle n).Holds z (link P A (k+1) (fun i => data (Fin.castAdd n i))) v := by
    rw [holds_iff,hOffset,hP,hA,hBits,hB,hCont,hLast]
    exact ⟨fun _ => bitWord_isBit _,hFirst,start,rfl,rfl⟩
  have zero : ∀ i, (bundle n).count ≤ i → v i = 0 := by
    have size : (bundle n).count = 4+(4+(6+(4+(1+(4+((4+n)+0)))))) := by
      simp only [bundle]; omega
    rw [size]
    exact prepend_zero P (prepend_zero A (prepend_zero _ (prepend_zero cont (prepend_zero first
      (prepend_zero B (prepend_zero data (fun _ _ => rfl)))))))
  have hz : ∀ i, b.count ≤ i → v i = 0 := by rw [eqb]; exact zero
  have hs : b.Holds z (link P A (k+1) (fun i => data (Fin.castAdd n i))) v := by
    rw [eqb]; exact sat
  obtain ⟨ω,valid,out,eq⟩ := b.complete (eqb.symm ▸ targets n) hz hs
  refine ⟨ω,(valid_iff b (by rw [eqb]; exact Nat.le_add_right 27 n) z ω).mpr ⟨?_,valid⟩,out,?_⟩
  · rw [eq]
    intro current i
    unfold current
    have p : v i.val = P i := by simpa only [Endpoints.segment,Nat.zero_add] using congrFun hP i
    have c : v (14+i.val) = cont i := congrFun hCont i
    rw [hFirst,p,c]
    by_cases h : k = 0 <;> simp [h,z,input,cont]
  · unfold before payload values
    rw [eq]
    exact ⟨hB,hData⟩

open ProtogaLattice.Protocols.Memory

private def attach (b : Bundle) (B : Circuit.Block fieldModulus 4) : Circuit.Block fieldModulus 4 :=
  ⟨b.block.k,(checked b).rows ++ B.rows.map (Circuit.Row.place B.width (27 + ·))⟩

private theorem attach_iff (B : Circuit.Block fieldModulus 4) (size : b.count = 27 + B.k)
    (z : Root) (ω : LinkWitness b) :
    (attach b B).valid z ω ↔
      (checked b).valid z ω ∧ B.valid (before ω) (payload B.k ω) := by
  change Circuit.RowsHold (b.block.env z ω) ((checked b).rows ++ _) ↔ _
  rw [Circuit.rowsHold_append,B.rowsHold_place_iff]
  refine and_congr_right fun _ => ?_
  have first : (fun j : Fin 4 => b.block.env z ω (27 + (1 + j.val))) = before ω := by
    funext j
    rw [show 27 + (1 + j.val) = 9 + (19 + j.val) by omega,
      wire b z ω (show 19 + j.val < b.count by omega)]
    rfl
  have rest : (fun j : Fin (4+B.k) => b.block.env z ω (27 + (1 + 4 + j.val))) =
      payload B.k ω := by
    funext j
    rw [show 27 + (1 + 4 + j.val) = 9 + (23 + j.val) by omega,
      wire b z ω (show 23 + j.val < b.count by omega)]
    rfl
  rw [first,rest]

private theorem attach_sound (B : Circuit.Block fieldModulus 4) (eq : b = bundle B.k)
    {z : Root} {ω : LinkWitness b} (valid : (attach b B).valid z ω) :
    let k := offset (values ω)
    k < 64 ∧ B.valid (before ω) (payload B.k ω) ∧
    (k = 0 → before ω = initial ω) ∧
    z = input (prior ω) (initial ω) k (before ω) ∧
    (attach b B).step z ω = link (prior ω) (initial ω) (k + 1)
      (B.step (before ω) (payload B.k ω)) := by
  obtain ⟨sat,inner⟩ := (attach_iff B (by rw [eq]; rfl) z ω).mp valid
  exact ⟨offset_lt _,inner,links_sound eq sat⟩

private theorem attach_complete (B : Circuit.Block fieldModulus 4) (eq : b = bundle B.k)
    (P A x : Root) (k : ℕ) (lt : k < 64) (start : k = 0 → x = A) {data : Fin (4+B.k) → F}
    (sat : B.valid x data) :
    let z := input P A k x
    ∃ ω : LinkWitness b, (attach b B).valid z ω ∧
      (attach b B).step z ω = link P A (k+1) (B.step x data) ∧ payload B.k ω = data := by
  obtain ⟨ω,valid,out,hx,hd⟩ := links_complete eq P A x k lt start data
  refine ⟨ω,(attach_iff B (by rw [eq]; rfl) _ ω).mpr ⟨valid,?_⟩,out,hd⟩
  rw [hx,hd]
  exact sat

variable {p : Geometry} (prog : Program) (rom : Rom p)

def block : Circuit.Block fieldModulus 4 :=
  let B := Committed.block prog rom
  attach (bundle B.k) B

abbrev Witness := Fin (4 + (block prog rom).k) → F

def unpack (ω : Witness prog rom) := payload (b := bundle (Committed.block prog rom).k)
  (Committed.block prog rom).k ω

def read (ω : Witness prog rom) := Committed.read prog rom (unpack prog rom ω)

def stepMessage (ω : Witness prog rom) (msg : List F) : Prop :=
  let b := bundle (Committed.block prog rom).k
  let w : LinkWitness b := ω
  let k := offset (values w)
  msg = words (prior w) (initial w) k (before w) ∨
    msg = words (prior w) (initial w) (k+1) (after w)

theorem block_sound {z : Root} {ω : Witness prog rom} (valid : (block prog rom).valid z ω) :
    ∃ (P A x : Root) (k : ℕ), k < 64 ∧
      (Committed.block prog rom).valid x (unpack prog rom ω) ∧
      (k = 0 → x = A) ∧ z = input P A k x ∧
      (block prog rom).step z ω = link P A (k + 1)
        ((Committed.block prog rom).step x (unpack prog rom ω)) ∧
      stepMessage prog rom ω (words P A k x) ∧
      stepMessage prog rom ω (words P A (k+1) ((Committed.block prog rom).step x (unpack prog rom ω))) := by
  obtain ⟨lt,sat,start,left,right⟩ := attach_sound (Committed.block prog rom)
    (b := bundle (Committed.block prog rom).k) rfl valid
  exact ⟨_,_,_,_,lt,sat,start,left,right,Or.inl rfl,Or.inr rfl⟩

theorem block_complete (P A x : Root) (k : ℕ) (lt : k < 64) (start : k = 0 → x = A)
    {data : Fin (4+(Committed.block prog rom).k) → F} (sat : (Committed.block prog rom).valid x data) :
    let z := input P A k x
    ∃ ω : Witness prog rom, (block prog rom).valid z ω ∧
      (block prog rom).step z ω = link P A (k+1) ((Committed.block prog rom).step x data) ∧
      unpack prog rom ω = data :=
  attach_complete (Committed.block prog rom) rfl P A x k lt start sat

end ProtogaLattice.Exec.Memory.Joint.Ordered
