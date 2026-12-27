import scripts.Create.Starstream
import scripts.Create.SourceEquations
import scripts.Create.JointFinite
import scripts.Create.JointAssignment

namespace CreateHistory.JointCircuit

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing
open private linear from scripts.Create.JointRows
open private indices covers equations_iff checkEquations from scripts.Create.SourceEquations

namespace Lowering

open private geometry_bounds from scripts.Create.JointRefinement
open private CompleteApp from scripts.Create.JointSeed
open private ordered_extract from scripts.Create.JointOrderedBridge
open private OrderedExecutes ordered_admits_iff_executes from scripts.Create.JointOrderedSeed
open private checkOrderedLayout OrderedRealizes generated_ordered_iff_admits from scripts.Create.JointOrderedEquivalence
open private Rust.runOrdered from scripts.Create.JointRust
open private Rust.source from scripts.Create.JointRustSyntax

namespace Starstream

open private Plan program parseRows fragment implements complete_app from scripts.Create.Starstream

variable {l : Layout} {n : ℕ}

private def original : List Form → Gate
  | [a,b,c] => .product (linear a) (linear b) (linear c)
  | _ => .product 0 0 (.ofConst 1)

private def rawForm (ρ : ℕ → ℕ) (f : Linear) : Memory.Expr :=
  f.terms.foldr (fun (i,k) e => .add (.mul (.const k) (.var (ρ i))) e) (.const f.const)

private theorem raw_eval (v : Memory.Env) (ρ : ℕ → ℕ) (f : Linear) :
    (rawForm ρ f).eval v = f.eval (v ∘ ρ) := by
  cases f with
  | mk c ts =>
    induction ts with
    | nil => simp [rawForm,Lin.eval]
    | cons x xs ih =>
      simp only [rawForm,List.foldr_cons,Memory.Expr.eval_add,Memory.Expr.eval_mul,
        Memory.Expr.eval_const,Memory.Expr.eval_var,Lin.eval,List.map_cons,List.sum_cons,
        Function.comp_apply] at ih ⊢
      rw [ih,add_left_comm]

private def rawRow (ρ : ℕ → ℕ) (r : Gate) : Memory.Expr :=
  rawForm ρ r.a * rawForm ρ r.b - rawForm ρ r.c

private theorem raw_iff (v : Memory.Env) (ρ : ℕ → ℕ) (r : List Form) :
    (rawRow ρ (original r)).eval v = 0 ↔ (original r).Holds (v ∘ ρ) := by
  unfold original
  split <;> simp [rawRow,sub_eq_zero,raw_eval,Row.product,Row.Holds]

private structure Source where
  rows : Rows
  map : Array ℕ
  order : Array ℕ

private def column (s : Source) (i : ℕ) := s.map[i]?.getD 0

private def unoptimized (p : Plan l n) (s : Source) : Joint.Program :=
  { program p with rows := (s.rows.toList.map original).map (rawRow (column s)) }

private def validates (p : Plan l n) (s : Source) : Bool :=
  let rows := s.rows.toList.map original
  let exprs := (program p).rows
  checkEquations rows exprs (column s) s.order && covers s.order rows.length exprs.length

private theorem step_eq (p : Plan l n) (s : Source) (h : validates p s = true) :
    (unoptimized p s).step l.geometry = (program p).step l.geometry := by
  obtain ⟨checked,full⟩ := Bool.and_eq_true_iff.mp h
  funext input ports output
  apply propext
  unfold Joint.Program.step
  apply and_congr_right
  intro _
  apply exists_congr
  intro u
  rw [equations_iff (v := (Joint.appView l.geometry (program p).toAppShape input output u ports).env)
    checked full]
  simp only [unoptimized,ConstraintsHold,RowsHold,List.forall_mem_map,raw_iff]

private theorem application_contract (p : Plan l n) (s : Source) (h : validates p s = true)
    (width : l.width ≤ l.inputs) (bounds : GeometryBounds l.geometry) :
    Implements l (fragment p) (unoptimized p s) ∧ CompleteApp l (fragment p) (unoptimized p s) := by
  constructor
  · refine ⟨rfl,rfl,fun z image one checked sat => ?_⟩
    dsimp only
    rw [step_eq p s h]
    exact (implements p bounds).2.2 z image one checked sat
  · refine ⟨rfl,rfl,fun a ops b step => ?_⟩
    rw [step_eq p s h] at step
    exact (complete_app p width bounds).2.2 a ops b step

open private inverse from scripts.Create.SourceEquations
open private shape shared from scripts.Create.Starstream

private inductive Position (l : Layout) where
  | input (i : Fin l.width)
  | output (i : Fin l.width)
  | privateWord
  | port (i : Fin l.slots) (k : Fin (shared l))

private def position (l : Layout) (c : Capture) (j : ℕ) : Option (Position l) :=
  if h : c.app_in.1 ≤ j ∧ j - c.app_in.1 < l.width then some (.input ⟨_,h.2⟩)
  else if h : c.app_out.1 ≤ j ∧ j - c.app_out.1 < l.width then some (.output ⟨_,h.2⟩)
  else if c.app_aux.1 ≤ j ∧ j < c.app_aux.2 then some .privateWord
  else if c.op_slots.1 ≤ j ∧ j < c.op_slots.2 then
    let off := j - c.op_slots.1
    if h : off / c.op_words < l.slots ∧ off % c.op_words < shared l then
      some (.port ⟨_,h.1⟩ ⟨_,h.2⟩)
    else none
  else none

private def named (l : Layout) (c : Capture) (input output : Fin l.width → F)
    (ports : List (Option PortAccess)) (u : Memory.Env) (j : ℕ) : F :=
  match position l c j with
  | some (.input i) => input i
  | some (.output i) => output i
  | some .privateWord => u j
  | some (.port i k) => (encodeOp l.geometry (Joint.publicSlot (ports.getD i.val none)) 0).word k
  | none => 0

private def namedStep (l : Layout) (c : Capture) (rows : Rows) (input : Fin l.width → F)
    (ports : List (Option PortAccess)) (output : Fin l.width → F) : Prop :=
  ports.length = l.slots ∧ ∃ u, RowsHold (named l c input output ports u) (rows.toList.map original)

private def correct (l : Layout) (n : ℕ) (c : Capture) (s : Source) (rev : Array ℕ) (j : ℕ) :=
  let k := column s j
  match position l c j with
  | none => false
  | some (.input i) => k == i.val
  | some (.output i) => k == l.width + i.val
  | some .privateWord =>
      2*l.width ≤ k && k - 2*l.width < (shape l n).aux && rev[k]? == some j
  | some (.port i t) =>
      k == AppView.slotStart (shape l n) + i.val * Words.opWords l.geometry + t.val

private def uses (r : Gate) := r.a.terms ++ r.b.terms ++ r.c.terms ++ r.s.terms

private def reverseMap (l : Layout) (n : ℕ) (s : Source) :=
  inverse s.map (AppView.slotStart (shape l n))

private def placement (l : Layout) (n : ℕ) (c : Capture) (s : Source) : Bool :=
  let rev := reverseMap l n s
  s.rows.toList.all fun row => (uses (original row)).all fun t => correct l n c s rev t.1

private theorem placed {c : Capture} {s : Source} {j : ℕ}
    (h : correct l n c s (reverseMap l n s) j = true)
    (input output : Fin l.width → F) (ports : List (Option PortAccess))
    (u : Memory.Env) (v : Fin (shape l n).aux → F)
    (agreement : position l c j = some .privateWord → ∀ i, column s j = 2*l.width + i.val → v i = u j) :
    named l c input output ports u j =
      (Joint.appView l.geometry (shape l n) input output v ports).env (column s j) := by
  unfold correct at h
  unfold named
  dsimp only at h
  cases loc : position l c j with
  | none => simp [loc] at h
  | some pos =>
    cases pos with
    | input i =>
      simp only [loc,beq_iff_eq] at h
      rw [h]
      exact (AppView.env_appIn (Joint.appView _ _ input output v ports) i).symm
    | output i =>
      simp only [loc,beq_iff_eq] at h
      rw [h]
      exact (AppView.env_appOut (Joint.appView _ _ input output v ports) i).symm
    | port i t =>
      simp only [loc,beq_iff_eq] at h
      have lt : t.val < Words.opWords l.geometry := by
        have b : t.val < 3 + l.geometry.addrWidth + 64 := t.isLt
        unfold Words.opWords Geometry.opWidth
        omega
      rw [h,AppView.env_op _ i lt]
      rfl
    | privateWord =>
      simp only [loc,Bool.and_eq_true,decide_eq_true_eq] at h
      let i : Fin (shape l n).aux := ⟨column s j - 2*l.width,h.1.2⟩
      have eq : column s j = 2*l.width + i.val := (Nat.add_sub_of_le h.1.1).symm
      rw [eq,← agreement loc i eq]
      exact (AppView.env_aux (Joint.appView _ _ input output v ports) i).symm

private theorem reads {a b : Memory.Env} (r : Gate)
    (h : ∀ t ∈ uses r, a t.1 = b t.1) : r.Holds a ↔ r.Holds b := by
  have eq (f : Linear) (sub : ∀ t ∈ f.terms, t ∈ uses r) : f.eval a = f.eval b := by
    unfold Lin.eval
    congr 2
    exact List.map_congr_left fun t ht => congrArg (t.2 * ·) (h t (sub t ht))
  apply Row.holds_congr <;> apply eq <;> simp [uses] <;> grind

private theorem placed_rows {c : Capture} {s : Source} (h : placement l n c s = true)
    (input output : Fin l.width → F) (ports : List (Option PortAccess))
    (u : Memory.Env) (v : Fin (shape l n).aux → F)
    (agree : ∀ j, position l c j = some .privateWord →
      correct l n c s (reverseMap l n s) j = true →
      ∀ i, column s j = 2*l.width + i.val → v i = u j) :
    RowsHold (named l c input output ports u) (s.rows.toList.map original) ↔
    RowsHold ((Joint.appView l.geometry (shape l n) input output v ports).env ∘ column s)
      (s.rows.toList.map original) := by
  simp only [RowsHold,List.forall_mem_map]
  refine forall_congr' fun r => forall_congr' fun hr => reads _ ?_
  intro t ht
  have ok := List.all_eq_true.mp (List.all_eq_true.mp h r hr) t ht
  exact placed ok input output ports u v (fun pos => agree t.1 pos ok)

private theorem named_iff (p : Plan l n) (s : Source) (c : Capture)
    (checked : validates p s = true) (loc : placement l n c s = true)
    (input : Fin l.width → F) (ports : List (Option PortAccess)) (output : Fin l.width → F) :
    (unoptimized p s).step l.geometry input ports output ↔
      namedStep l c s.rows input ports output := by
  rw [step_eq p s checked]
  obtain ⟨checks,full⟩ := Bool.and_eq_true_iff.mp checked
  refine and_congr_right fun _ => ?_
  constructor
  · rintro ⟨v,sat⟩
    let u : Memory.Env := fun j => if h : column s j - 2*l.width < (shape l n).aux then
      v ⟨_,h⟩ else 0
    refine ⟨u,(placed_rows loc input output ports u v ?_).mpr ((equations_iff checks full).mp sat)⟩
    intro j _ _ i hi
    simp [u,hi]
    rfl
  · rintro ⟨u,sat⟩
    let v := fun i : Fin (shape l n).aux => u ((reverseMap l n s)[2*l.width + i.val]?.getD 0)
    refine ⟨v,(equations_iff checks full).mpr ((placed_rows loc input output ports u v ?_).mp sat)⟩
    intro j loc ok i hi
    simp only [correct,loc,Bool.and_eq_true,beq_iff_eq] at ok
    simp only [v,← hi,ok.2,Option.getD_some]

private def compileSource (l : Layout) (c : Capture) (app : Application) (rows : Rows) :
    Except String Fragment :=
  match parseRows l c app rows with
  | .error e => .error e
  | .ok ⟨n,p,m⟩ =>
    let s : Source := ⟨rows,m,indices rows c.values.size⟩
    if placement l n c s && validates p s then .ok (fragment p)
    else .error "invalid source placement or equations"

open private orderedLimit from scripts.Create.JointOrderedState
open private Physical.accept Physical.cells from scripts.Create.JointCells
open private Physical.finite_iff_executes from scripts.Create.JointFinite

private def fits (l : Layout) (r : Registration) : Bool :=
  l.width ≤ l.inputs && checkOrderedLayout l r && orderedLimit l ≤ 9 + r.spans.size

private def Corresponds (l : Layout) (c : Capture) (rows : Rows) (f : Fragment)
    (data : Vector ℕ l.rom) (r : Registration) : Prop :=
  ∃ rom : Joint.Rom l.geometry, data.toArray.toList = List.ofFn (fun i => (rom i).val) ∧
    ∃ (aux : ℕ) (es : List Memory.Expr),
      let prog : Joint.Program := ⟨⟨l.width,aux⟩,l.inputs,es⟩
      let B := Circuit.Block.ofCells (zw := 4) (Physical.cells r)
      (∀ a ports b, prog.step l.geometry a ports b ↔ namedStep l c rows a ports b) ∧
      ∀ prior next ports,
      ((∃ native, Rust.runOrdered Rust.source l f data = some native ∧
        OrderedRealizes l f prog rom native prior next ports) ↔
        OrderedExecutes prog rom prior next ports) ∧
      ((∃ w, B.valid prior w ∧ B.step prior w = next ∧
        (decode (B.env prior w) l f rom prog).ports = ports) ↔
        OrderedExecutes prog rom prior next ports)

private theorem compiled_iff {c : Capture} {app : Application} {rows : Rows} {f : Fragment}
    {data : Vector ℕ l.rom} {r : Registration}
    (compiled : compileSource l c app rows = .ok f)
    (ok : registerOrdered l f data = .ok r) (layout : fits l r = true)
    (accepted : Physical.accept r = true) :
    Corresponds l c rows f data r := by
  obtain ⟨_,_,fitsWord,⟨rom,image⟩,_⟩ := ordered_extract ok
  refine ⟨rom,image,?_⟩
  unfold compileSource at compiled
  split at compiled
  · contradiction
  · rename_i m p ρ _
    dsimp only at compiled
    split at compiled
    · rename_i checks
      obtain ⟨whereAt,checked⟩ := Bool.and_eq_true_iff.mp checks
      have bounds := geometry_bounds l fitsWord
      simp only [fits,Bool.and_eq_true,decide_eq_true_eq] at layout
      obtain ⟨⟨width,order⟩,room⟩ := layout
      let src : Source := ⟨rows,ρ,indices rows c.values.size⟩
      obtain ⟨sound,complete⟩ := application_contract p src checked width bounds
      obtain rfl := Except.ok.inj compiled
      refine ⟨(shape l m).aux,(unoptimized p src).rows,named_iff p src c checked whereAt,?_⟩
      intro prior next ports
      exact ⟨(generated_ordered_iff_admits ok order sound complete image).trans
        (ordered_admits_iff_executes bounds fitsWord),
        Physical.finite_iff_executes ok order sound complete image accepted room⟩
    · contradiction

private theorem certified_iff {c : Capture} {app : Application} {rows : Rows} {f : Fragment}
    {data : Vector ℕ l.rom} {r : Registration} {prior inputs z : Array ℕ}
    {registration trace : ByteArray}
    (compiled : compileSource l c app rows = .ok f)
    (cert : Native.certify l f data prior inputs registration trace = some (r,z))
    (layout : fits l r = true) (accepted : Physical.accept r = true) :
    Corresponds l c rows f data r := by
  obtain ⟨⟨_,_,reg,_⟩,_,_⟩ := (Native.certify_iff ..).mp cert
  exact compiled_iff compiled reg layout accepted

end Starstream
end Lowering
end CreateHistory.JointCircuit

#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.compiled_iff private_in scripts.Create.StarstreamSource
#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.named_iff private_in scripts.Create.StarstreamSource
#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.step_eq private_in scripts.Create.StarstreamSource

#audit_axioms CreateHistory.JointCircuit.Lowering.Starstream.certified_iff private_in scripts.Create.StarstreamSource
