import scripts.Create.JointOrderedEquivalence

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing
open private accesses from scripts.Create.JointLoweringProof
open private opStart access_length geometry_bounds from scripts.Create.JointRefinement
open private CompleteApp from scripts.Create.JointSeed
open private ordered_extract from scripts.Create.JointOrderedBridge
open private OrderedExecutes ordered_admits_iff_executes from scripts.Create.JointOrderedSeed
open private checkOrderedLayout OrderedRealizes generated_ordered_iff_admits from scripts.Create.JointOrderedEquivalence
open private Rust.runOrdered from scripts.Create.JointRust
open private Rust.source from scripts.Create.JointRustSyntax

namespace Starstream

variable {l : Layout} {n : ℕ} {z : Memory.Env}

private def portsOf (l : Layout) (z : Memory.Env) :=
  (Joint.slots (accesses z l (opStart l) 0 l.slots)).map OpSlot.port

private theorem port_at (z : Memory.Env) (l : Layout) (a k m j : ℕ) (h : j < m) :
    ((Joint.slots (accesses z l a k m)).map OpSlot.port).getD j none =
      ((Slot.columns l.geometry (a + j*l.slotWidth)).values z).decode.port := by
  induction m generalizing a k j with
  | zero => omega
  | succ m ih =>
    cases j with
    | zero => simp [Joint.slots,accesses,List.getD]
    | succ j =>
      rw [accesses,Joint.slots,List.map_cons,List.map_cons,List.getD_cons_succ]
      rw [Nat.succ_mul,show a + (j*l.slotWidth + l.slotWidth) =
        a + l.slotWidth + j*l.slotWidth by omega]
      exact ih _ _ _ (by omega)

private def shared (l : Layout) := 3 + l.geometry.addrWidth + 64

private def portForm (base k : ℕ) : Linear :=
  if k = 0 then .ofConst 1 - .var base else .var (base + k)

private theorem word_at (z : Memory.Env) (l : Layout) (a : ℕ) (i : Fin (shared l)) :
    ((Slot.columns l.geometry a).values z).word i = (portForm a i).eval z := by
  have lt : i.val < 3 + l.geometry.addrWidth + 64 := i.isLt
  simp only [OpSlotBits.word,Slot.values,Slot.columns,Function.comp_apply,portForm]
  split_ifs <;> simp only [Lin.eval_sub,Lin.eval_ofConst,Lin.eval_var] <;>
    first | omega | (congr 1; omega)

private theorem slot_at (l : Layout) (z : Memory.Env) (a k m j : ℕ) (h : j < m) :
    ∃ stamp, ((Slot.columns l.geometry (a+j*l.slotWidth)).values z,stamp) ∈
      accesses z l a k m := by
  induction m generalizing a k j with
  | zero => omega
  | succ m ih =>
    cases j with
    | zero => exact ⟨natWord k,by simp [accesses]⟩
    | succ j =>
      rw [Nat.succ_mul,show a + (j*l.slotWidth + l.slotWidth) =
        a + l.slotWidth + j*l.slotWidth by omega,accesses]
      obtain ⟨t,ht⟩ := ih (a+l.slotWidth)
        (Joint.advance k ((Slot.columns l.geometry a).values z).decode) j (by omega)
      exact ⟨t,List.mem_cons_of_mem _ ht⟩

private abbrev kept (l : Layout) := l.inputs - l.width
private def shape (l : Layout) (n : ℕ) : AppShape := ⟨l.width,kept l + 3*n⟩

private inductive Wire (l : Layout) where
  | input (i : Fin l.width)
  | output (i : Fin l.width)
  | aux (i : Fin (kept l))
  | port (j : Fin l.slots) (k : Fin (shared l))

private def logical (n : ℕ) : Wire l → ℕ
  | .input i => i
  | .output i => l.width + i
  | .aux i => 2*l.width + i
  | .port j k => AppView.slotStart (shape l n) + j.val * Words.opWords l.geometry + k.val

private def physical : Wire l → Linear
  | .input i => .var (l.stateCol + i.val)
  | .output i => .var (l.auxCol + (kept l + i.val))
  | .aux i => .var (l.auxCol + i.val)
  | .port j k => portForm (opStart l + j.val*l.slotWidth) k.val

private def output (l : Layout) (z : Memory.Env) (i : Fin l.width) :=
  z (l.auxCol + (kept l + i.val))

private def view (l : Layout) (n : ℕ) (z : Memory.Env) (u : Fin (shape l n).aux → F) :=
  Joint.appView l.geometry (shape l n) (fun i => z (l.stateCol+i.val)) (output l z) u (portsOf l z)

private def Agrees (l : Layout) (n : ℕ) (z : Memory.Env) (u : Fin (shape l n).aux → F) :=
  ∀ i : Fin (kept l), u ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)⟩ = z (l.auxCol+i.val)

private theorem wire_eval {u : Fin (shape l n).aux → F}
    (bounds : GeometryBounds l.geometry)
    (checked : Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots))
    (same : Agrees l n z u) (w : Wire l) :
    (view l n z u).env (logical n w) = (physical w).eval z := by
  cases w with
  | input i =>
    exact (AppView.env_appIn (view l n z u) i).trans (Lin.eval_var ..).symm
  | output i =>
    exact (AppView.env_appOut (view l n z u) i).trans (Lin.eval_var ..).symm
  | aux i =>
    have lt : i.val < (shape l n).aux := Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)
    exact (AppView.env_aux _ ⟨i.val,lt⟩).trans ((same i).trans (Lin.eval_var ..).symm)
  | port j k =>
    have lt : k.val < 3 + l.geometry.addrWidth + 64 := k.isLt
    have word : k.val < Words.opWords l.geometry := by
      unfold Words.opWords Geometry.opWidth
      omega
    obtain ⟨stamp,h⟩ := slot_at l z (opStart l) 0 l.slots j.val j.isLt
    have wf := checked.wellFormed bounds (by rw [access_length,Nat.zero_add];exact bounds.room) _ h
    rw [logical,AppView.env_op _ j word]
    simp only [view,Joint.appView,portsOf,port_at _ _ _ _ _ _ j.isLt,
      Joint.Layout.public_word _ wf,ite_eq_left lt,physical,word_at]

private structure Affine (l : Layout) where
  offset : F
  terms : List (Wire l × F)

private def expression (n : ℕ) (f : Affine l) : Memory.Expr :=
  f.terms.foldr (fun (w,k) a => .add (.mul (.const k) (.var (logical n w))) a) (.const f.offset)

private def substitute (f : Affine l) : Linear :=
  f.terms.foldr (fun (w,k) a => Lin.smul k (physical w) + a) (.ofConst f.offset)

private def Projects (n : ℕ) (l : Layout) (v z : Memory.Env) :=
  ∀ w : Wire l, v (logical n w) = (physical w).eval z

private theorem affine_eval {v : Memory.Env} (same : Projects n l v z) (f : Affine l) :
    (expression n f).eval v = (substitute f).eval z := by
  rcases f with ⟨a,xs⟩
  induction xs with
  | nil => simp [expression,substitute]
  | cons x xs ih =>
    rcases x with ⟨w,k⟩
    simp only [expression,substitute,List.foldr_cons,Memory.Expr.eval_add,Memory.Expr.eval_mul,
      Memory.Expr.eval_const,Memory.Expr.eval_var,Lin.eval_add,Lin.eval_smul,same w] at ih ⊢
    exact congrArg (_ + ·) ih

private structure BooleanTest where
  u : F
  k : F
  v : F
  m : F
  nz : k*m ≠ 0

private def bitEquation (x : Memory.Expr) (b : BooleanTest) : Memory.Expr :=
  (.const b.u + .const b.k * x) * (.const b.v + .const b.m * x) -
    (.const (b.u*b.v) + .const (b.k*b.m + b.k*b.v + b.m*b.u) * x)

private theorem bit_iff (v : Memory.Env) (x : Memory.Expr) (b : BooleanTest) :
    (bitEquation x b).eval v = 0 ↔ x.eval v = 0 ∨ x.eval v = 1 := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  have h : (bitEquation x b).eval v = b.k*b.m * (x.eval v * (x.eval v - 1)) := by
    simp only [bitEquation,Memory.Expr.eval_hadd,Memory.Expr.eval_hmul,Memory.Expr.eval_sub,
      Memory.Expr.eval_const]
    ring
  rw [h]
  constructor
  · intro e
    have p := mul_eq_zero_fin e |>.resolve_left b.nz
    exact (mul_eq_zero_fin p).imp_right sub_eq_zero.mp
  · rintro (e | e) <;> simp [e]

private inductive Action (l : Layout) (n : ℕ) where
  | product (a b c : Affine l)
  | scale (k : F) (a c : Affine l)
  | bit (w : Wire l) (test : BooleanTest) (copies : List BooleanTest)
  | power (i : Fin n) (y : Wire l)

private abbrev Bases (l : Layout) (n : ℕ) := Fin n → Affine l

private def middle (l : Layout) (i : Fin n) (j : Fin 3) : Fin (shape l n).aux :=
  ⟨kept l + 3*i.val + j.val, by simp only [shape];omega⟩

private def intermediate (l : Layout) (i : Fin n) (j : Fin 3) : Memory.Expr :=
  .var (2*l.width + (middle l i j).val)

private def equations (xs : Bases l n) : Action l n → List Memory.Expr
  | .product a b c => [expression n a * expression n b - expression n c]
  | .scale k a c => [Memory.Expr.const k * expression n a - expression n c]
  | .bit w test copies => (test :: copies).map (bitEquation (.var (logical n w)))
  | .power i y =>
    let x := expression n (xs i)
    let u := intermediate l i 0
    let v := intermediate l i 1
    let t := intermediate l i 2
    [x*x-u,u*u-v,v*u-t,t*x-.var (logical n y)]

private def cancels (f : Linear) : Bool :=
  f.const == 0 && f.compact.terms.all (fun t => t.2 == 0)

private theorem cancels_zero (f : Linear) (h : cancels f = true) (z : Memory.Env) :
    f.eval z = 0 := by
  simp only [cancels,Bool.and_eq_true,beq_iff_eq,List.all_eq_true] at h
  rw [← Lin.eval_compact,Lin.eval]
  have c : f.compact.const = 0 := h.1
  rw [c,zero_add]
  apply List.sum_eq_zero
  intro a ha
  obtain ⟨b,hb,rfl⟩ := List.mem_map.mp ha
  rw [h.2 b hb,zero_mul]

private def gates (xs : Bases l n) : Action l n → List Gate
  | .product a b c => [.product (substitute a) (substitute b) (substitute c)]
  | .scale k a c =>
    let f := substitute c - Lin.smul k (substitute a)
    if cancels f then [] else [.output f 0]
  | .bit w _ _ => [.bit (physical w)]
  | .power i y => [.pow7 (substitute (xs i)) (physical y)]

private theorem projects_to_gate {v : Memory.Env} (same : Projects n l v z)
    (xs : Bases l n) (a : Action l n) (h : ConstraintsHold v (equations xs a)) :
    RowsHold z (gates xs a) := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  cases a with
  | product a b c =>
    simpa [ConstraintsHold,equations,sub_eq_zero,affine_eval same,gates,Row.product_holds] using h
  | scale k a c =>
    simp [ConstraintsHold,equations,sub_eq_zero,affine_eval same] at h
    simp only [gates]
    split
    · simp
    · simp [Row.output_holds,h]
  | bit w test copies =>
    have first := h (bitEquation (.var (logical n w)) test) (by simp [equations])
    simpa [bit_iff,same w,gates,Row.bit_holds] using first
  | power i y =>
    simp [ConstraintsHold,equations,sub_eq_zero,affine_eval same,same y] at h
    obtain ⟨h₁,h₂,h₃,h₄⟩ := h
    simp only [gates,rowsHold_cons,rowsHold_nil,and_true,Row.pow7_holds]
    rw [← h₄,← h₃,← h₂,← h₁]
    ring

private def restore (xs : Bases l n) (z : Memory.Env) (i : Fin (shape l n).aux) : F :=
  if i.val < kept l then z (l.auxCol + i.val) else
  let j := i.val - kept l
  if h : j / 3 < n then
    (substitute (xs ⟨j / 3,h⟩)).eval z ^ (2 * (j % 3 + 1))
  else 0

private theorem restore_agrees (xs : Bases l n) (z : Memory.Env) :
    Agrees l n z (restore xs z) := by
  intro i
  simp only [restore,ite_eq_left i.isLt]

private theorem restored (xs : Bases l n) (i : Fin n) (j : Fin 3) (z : Memory.Env) :
    (intermediate l i j).eval (view l n z (restore xs z)).env =
      (substitute (xs i)).eval z ^ (2 * (j.val+1)) := by
  change (view l n z (restore xs z)).env (2*(shape l n).width + (middle l i j).val) = _
  rw [AppView.env_aux _ (middle l i j)]
  change restore xs z (middle l i j) = _
  have div : (kept l + 3*i.val + j.val - kept l) / 3 = i.val := by omega
  have rem : (kept l + 3*i.val + j.val - kept l) % 3 = j.val := by omega
  simp (disch := omega) only [restore,middle,ite_eq_right,div,rem,dite_eq_left,Fin.eta]

private theorem restore_rows (xs : Bases l n)
    (same : Projects n l (view l n z (restore xs z)).env z)
    (a : Action l n) (h : RowsHold z (gates xs a)) :
    ConstraintsHold (view l n z (restore xs z)).env (equations xs a) := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  cases a with
  | product a b c =>
    simpa [ConstraintsHold,equations,sub_eq_zero,affine_eval same,gates,Row.product_holds] using h
  | scale k a c =>
    have eq : (substitute c - Lin.smul k (substitute a)).eval z = 0 := by
      simp only [gates] at h
      split at h
      · exact cancels_zero _ (by assumption) _
      · simpa [Row.output_holds] using h
    simp [sub_eq_zero] at eq
    simp [ConstraintsHold,equations,affine_eval same,eq]
  | bit w test copies =>
    simp only [gates,rowsHold_cons,rowsHold_nil,and_true,Row.bit_holds] at h
    intro e he
    obtain ⟨b,_,rfl⟩ := List.mem_map.mp he
    exact (bit_iff ..).mpr (by rw [Memory.Expr.eval_var,same w];exact h)
  | power i y =>
    simp only [gates,rowsHold_cons,rowsHold_nil,and_true,Row.pow7_holds] at h
    simp only [ConstraintsHold,equations,List.forall_mem_cons,List.not_mem_nil,false_implies,
      forall_const,and_true,Memory.Expr.eval_sub,sub_eq_zero,Memory.Expr.eval_hmul,
      affine_eval same,restored,Memory.Expr.eval_var,same y,← h]
    norm_num
    constructor
    · ring
    constructor
    · ring
    constructor <;> ring

private structure Plan (l : Layout) (n : ℕ) where
  bases : Bases l n
  actions : List (Action l n)

private def program (p : Plan l n) : Joint.Program :=
  ⟨shape l n,l.inputs,p.actions.flatMap (equations p.bases)⟩

private def fragment (p : Plan l n) : Fragment :=
  ⟨(p.actions.flatMap (gates p.bases)).toArray,
   Array.ofFn fun i : Fin l.width => physical (l := l) (.output i)⟩

private theorem endpoints (p : Plan l n) (z : Memory.Env) :
    Endpoint.words z (fragment p).output = List.ofFn (output l z) := by
  simp [Endpoint.words,fragment,physical,List.map_ofFn,Function.comp_def]
  rfl

private theorem outputs (p : Plan l n) (z : Memory.Env) :
    (fun i : Fin (program p).width => (Endpoint.words z (fragment p).output).getD i.val 0) =
    output l z := by
  funext i
  have lt : i.val < l.width := i.isLt
  simp [endpoints,List.getD,lt]
  rfl

private theorem satisfyingView (p : Plan l n) (bounds : GeometryBounds l.geometry)
    (checked : Joint.Checked l.geometry 0 (accesses z l (opStart l) 0 l.slots))
    (sat : RowsHold z (fragment p).gates.toList) :
    ConstraintsHold (view l n z (restore p.bases z)).env (program p).rows := by
  have proj := wire_eval bounds checked (restore_agrees p.bases z)
  change ConstraintsHold (view l n z (restore p.bases z)).env
    (p.actions.flatMap (equations p.bases))
  intro e he
  obtain ⟨a,ha,ea⟩ := List.mem_flatMap.mp he
  apply restore_rows p.bases proj a _ e ea
  intro g hg
  apply sat
  simp only [fragment,List.toList_toArray]
  exact List.mem_flatMap.mpr ⟨a,ha,hg⟩

private theorem implements (p : Plan l n) (bounds : GeometryBounds l.geometry) :
    Implements l (fragment p) (program p) := by
  refine ⟨rfl,rfl,fun z rom _ checked sat => ?_⟩
  simp only [decode,Step.ports,outputs,Joint.Program.step]
  refine ⟨by rw [List.length_map,Joint.slots,List.length_map,access_length];rfl,
    restore p.bases z,?_⟩
  exact satisfyingView p bounds checked sat

private def retained (l : Layout) (n : ℕ) (u : Fin (shape l n).aux → F)
    (t : Fin l.width → F) (j : Fin l.inputs) : F :=
  if h : j.val < kept l then u ⟨j.val,Nat.lt_of_lt_of_le h (Nat.le_add_right _ _)⟩
  else t ⟨j.val - kept l,by unfold kept at *; omega⟩

private theorem complete_app (p : Plan l n) (width : l.width ≤ l.inputs)
    (bounds : GeometryBounds l.geometry) : CompleteApp l (fragment p) (program p) := by
  refine ⟨rfl,rfl,?_⟩
  rintro s ports t ⟨_,u,h⟩
  refine ⟨retained l n u t,?_⟩
  rintro z _ rfl given checked rfl
  have same : Agrees l n z u := by
    intro i
    have lt : i.val < l.inputs := lt_of_lt_of_le i.isLt (Nat.sub_le ..)
    have eq := congrFun given ⟨i.val,lt⟩
    simp only [retained,dite_eq_left i.isLt] at eq
    exact eq.symm
  have target : output l z = t := by
    funext i
    have lt : kept l + i.val < l.inputs := by unfold kept; omega
    have eq := congrFun given ⟨kept l + i.val,lt⟩
    simp only [retained,dite_eq_right (Nat.not_lt.mpr (Nat.le_add_right _ _)),
      Nat.add_sub_cancel_left] at eq
    exact eq
  rw [← target] at h ⊢
  refine ⟨?_,endpoints p z⟩
  simp only [fragment,List.toList_toArray]
  intro g hg
  obtain ⟨a,ha,ga⟩ := List.mem_flatMap.mp hg
  apply projects_to_gate (wire_eval bounds checked same) p.bases a _ g ga
  intro e he
  apply h
  exact List.mem_flatMap.mpr ⟨a,ha,he⟩

private theorem registered_iff (p : Plan l n) (width : l.width ≤ l.inputs)
    {data : Vector ℕ l.rom} {r : Registration} {rom : Joint.Rom l.geometry}
    {prior next : Joint.Endpoints.Root} {ports : List (Option PortAccess)}
    (ok : registerOrdered l (fragment p) data = .ok r) (layout : checkOrderedLayout l r = true)
    (image : data.toArray.toList = List.ofFn (fun i => (rom i).val)) :
    (∃ native, Rust.runOrdered Rust.source l (fragment p) data = some native ∧
      OrderedRealizes l (fragment p) (program p) rom native prior next ports) ↔
    OrderedExecutes (program p) rom prior next ports := by
  have fits := (ordered_extract ok).2.2.1
  have bounds := geometry_bounds l fits
  exact (generated_ordered_iff_admits ok layout (implements p bounds) (complete_app p width bounds)
    image).trans (ordered_admits_iff_executes bounds fits)


open private bitColumn powerRow from scripts.Create.JointRows

private def wires (l : Layout) (c : Capture) (app : Application) :
    Except String (Array (Option (Wire l))) := do
  unless l.width ≤ l.inputs && app.inputs.size = l.inputs && l.slots = c.ops.size &&
      c.app_out.2 - c.app_out.1 = l.width && c.app_in.2 - c.app_in.1 = l.width &&
      shared l ≤ c.op_words do throw "application shape mismatch"
  let mut ws := Array.replicate c.values.size (none : Option (Wire l))
  for i in [:l.width] do
    if h : i < l.width then
      unless app.inputs[kept l+i]? == some (c.app_out.1+i) do throw "misplaced output"
      ws := ws.set! (c.app_in.1+i) (some (.input ⟨i,h⟩))
      ws := ws.set! (c.app_out.1+i) (some (.output ⟨i,h⟩))
  for i in [:kept l] do
    if h : i < kept l then
      let j := app.inputs[i]!
      unless c.app_aux.1 ≤ j && j < c.app_aux.2 && ws[j]!.isNone do
        throw "invalid retained column"
      ws := ws.set! j (some (.aux ⟨i,h⟩))
  for i in [:l.slots] do
    if hi : i < l.slots then
      for j in [:shared l] do
        if hj : j < shared l then
          ws := ws.set! (c.op_slots.1 + i*c.op_words+j) (some (.port ⟨i,hi⟩ ⟨j,hj⟩))
  return ws

private def readWire (ws : Array (Option (Wire l))) (i : ℕ) : Except String (Wire l) :=
  match ws[i]?.join with
  | some w => .ok w
  | none => .error s!"unmapped source column {i}"

private def readForm (ws : Array (Option (Wire l))) (f : Form) : Except String (Affine l) := do
  return ⟨natWord f.1, ← f.2.mapM fun (i,a) => do return (← readWire ws i,natWord a)⟩

private def readBit (a b c : Form) : Except String BooleanTest := do
  let (u,[(_,k)]) := a | throw "boolean lhs"
  let (v,[(_,m)]) := b | throw "boolean rhs"
  let q := natWord k * natWord m
  unless c.2.length ≤ 1 && natWord c.1 = natWord u * natWord v &&
      natWord (c.2.headD (0,0)).2 = q + natWord k * natWord v + natWord m * natWord u do
    throw "boolean polynomial"
  if h : q = 0 then throw "degenerate boolean"
  else return ⟨natWord u,natWord k,natWord v,natWord m,h⟩

private def parseRows (l : Layout) (c : Capture) (app : Application) (rows : Rows) :
    Except String (Σ n, Plan l n × Array ℕ) := do
  let ws ← wires l c app
  let mut refs := Array.replicate ws.size 0
  let mut tests := Array.replicate ws.size ([] : List BooleanTest)
  for row in rows do
    let [a,b,d] := row | throw "source arity"
    if let some j := bitColumn a b d then
      let t ← readBit a b d
      tests := tests.modify j (t :: ·)
    for f in row do
      for (j,_) in f.2 do refs := refs.modify j (· + 1)
  let mut bases := #[]
  let mut chains := Array.replicate rows.size (none : Option ℕ)
  let mut skip := 0
  for row in rows, i in [:rows.size] do
    if i < skip then continue
    if (powerRow rows i c.app_aux refs).isSome then
      let x :: _ := row | throw "missing power base"
      let mut localCols := #[]
      for j in [i:i+3] do
        let [_,_,(0,[(v,1)])] := rows[j]! | throw "power intermediate"
        unless ws[v]!.isNone && !localCols.contains v do throw "shared power intermediate"
        localCols := localCols.push v
      bases := bases.push (← readForm ws x)
      chains := chains.set! i (some (bases.size-1))
      skip := i+4
  let n := bases.size
  let mut ρ := ws.map fun w => (w.map (logical n)).getD 0
  let mut actions := Array.emptyWithCapacity rows.size (α := Action l n)
  skip := 0
  for row in rows, i in [:rows.size] do
    if i < skip then continue
    if let some j := chains[i]! then
      let [_,_,(0,[(y,1)])] := rows[i+3]! | throw "power output"
      if h : j < n then
        actions := actions.push (.power ⟨j,h⟩ (← readWire ws y))
        for k in [:3] do
          if hk : k < 3 then
            let [_,_,(0,[(v,1)])] := rows[i+k]! | throw "power intermediate"
            ρ := ρ.set! v (2*l.width + (middle l (n := n) ⟨j,h⟩ ⟨k,hk⟩).val)
      else throw "power index"
      skip := i+4
      continue
    let [a,b,d] := row | throw "source arity"
    if let some j := bitColumn a b d then
      if let t :: ts := tests[j]! then
        actions := actions.push (.bit (← readWire ws j) t ts)
        tests := tests.set! j []
    else if a.2.isEmpty || b.2.isEmpty then
      let (k,f) := if a.2.isEmpty then (a.1,b) else (b.1,a)
      actions := actions.push (.scale (natWord k) (← readForm ws f) (← readForm ws d))
    else
      actions := actions.push (.product (← readForm ws a) (← readForm ws b) (← readForm ws d))
  return ⟨n,⟨fun j => bases[j.val]'j.isLt,actions.toList⟩,ρ⟩

end Starstream

end CreateHistory.JointCircuit.Lowering

#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.registered_iff private_in scripts.Create.Starstream
#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.implements private_in scripts.Create.Starstream
#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.complete_app private_in scripts.Create.Starstream
