import K30RomSealRepackAdaptive
import K30ChangeOpeningCausality

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Wire.Opening (Slot Send single message_pack)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

abbrev Draw := Reply × Fin 4096
abbrev Frame := Wire.Opening.Page × Reply
abbrev Result := Option (List E × E × E)

def field (d : Draw) := sample (Coord → Replay.CodeSlot E) E (Extract.view d.1)

def play {α : Type} : List Frame → Game α → Game α
  | [], g => g
  | (page,r) :: rest, g => play rest (advance (Extract.view r) (settle Wire.Opening.reader page g 0))

def polynomial (round : List E → Polynomial E) (p : List E) : Fin 3 → E :=
  fun i => (round p).coeff i.val

def rounds (round : List E → Polynomial E) : List E → List Draw → List Frame
  | _, [] => []
  | p, d :: ds =>
      (Wire.Opening.pack (single (.vector (polynomial round p) (by decide))) d.2,d.1) ::
        rounds round (p ++ [field d]) ds

private theorem read_poly (v : Fin 3 → E) (n : Fin 4096) :
    Wire.Opening.reader.message (Fin 3 → E) (Wire.Opening.pack (single (.vector v (by decide))) n) 0 = v :=
  message_pack (slot := single (.vector v (by decide))) (v := .vector v (by decide))
    (i := 0) rfl n

theorem replay {truth : List E → E} {round : List E → Polynomial E}
    {n : ℕ} (law : RoundTruth 2 n truth round)
    (placeholder : List E → Polynomial E) (after : Option (List E × E) → Game Result)
    (p : List E) (ds : List Draw) (room : p.length + ds.length ≤ n) :
    play (rounds round p ds) ((Game.sumcheck 2 placeholder ds.length p (truth p)).bind after) =
      after (some (p ++ ds.map field,truth (p ++ ds.map field))) := by
  induction ds generalizing p with
  | nil => simp [play,rounds,Game.sumcheck,Game.bind]
  | cons d ds ih =>
    have lt : p.length < n := by simp only [List.length_cons] at room; omega
    rw [rounds,play,List.length_cons,Game.sumcheck,Game.bind,settle,read_poly]
    unfold polynomial
    rw [coeffPoly_coeff _ (law.degree p lt),ite_eq_left (law.halves p lt),
      Game.bind,settle,advance,law.binds p _ lt]
    have step := ih (p ++ [field d]) (by simp only [List.length_cons] at room; simp; omega)
    simpa only [field,List.append_assoc,List.singleton_append,List.map_cons] using step

def columns (w : Table) (t : List E) : E × E :=
  (mle t (fun x => lifted E w (2*x)),mle t (fun x => lifted E w (2*x+1)))

def first (w : Table) (a : E) (t : List E) : Slot :=
  ![some (.scalar (mle (a::t) (lifted E w))),some (.pair (columns w t).1 (columns w t).2),none]

def last (w : Table) (t : List E) (η : E) (p : List E) :=
  mle p (tensorWeight t η) * mle p (packed (E := E) w)

def finish (w : Table) (t : List E) (η : E) (p : List E) : Slot :=
  single (.scalar (last w t η p))

def forward (t : List E) (η : E) : Option (List E × E) → Game Result
  | none => .pure none
  | some (ρ, value) => .recv E fun product =>
      if value = product then .pure (some (ρ,mle ρ (tensorWeight t η),product))
      else .pure none

theorem read_first (w : Table) (a : E) (t : List E) (n : Fin 4096) :
    Wire.Opening.reader.message E (Wire.Opening.pack (first w a t) n) 0 =
      mle (a::t) (lifted E w) :=
  message_pack (slot := first w a t) (v := .scalar (mle (a::t) (lifted E w))) (i := 0) rfl n

private theorem read_pair (w : Table) (a : E) (t : List E) (n : Fin 4096) :
    Wire.Opening.reader.message (E × E) (Wire.Opening.pack (first w a t) n) 1 = columns w t :=
  message_pack (slot := first w a t) (v := .pair (columns w t).1 (columns w t).2) (i := 1) rfl n

private theorem read_scalar (v : E) (n : Fin 4096) :
    Wire.Opening.reader.message E (Wire.Opening.pack (single (.scalar v)) n) 0 = v :=
  message_pack (slot := single (.scalar v)) (v := .scalar v) (i := 0) rfl n

def beginGame (w placeholder : Table) (a : E) (t : List E) (d : Draw) :=
  advance (Extract.view d.1) (settle Wire.Opening.reader (Wire.Opening.pack (first w a t) d.2)
    (tensorCheck t.length placeholder (a::t) (mle (a::t) (lifted E w))) 1)

theorem begins (w placeholder : Table) (a : E) (t : List E) (d : Draw) :
    beginGame w placeholder a t d =
      (Game.sumcheck 2 (combRound t.length (tensorTables placeholder t (field d)) productComb)
        t.length [] (combTruth t.length (tensorTables w t (field d)) productComb [])).bind
          (forward t (field d)) := by
  have split : mle (a::t) (lifted E w) =
      (1-a) * (columns w t).1 + a * (columns w t).2 := by
    unfold columns
    dsimp only
    rw [← mle_mul_left,← mle_mul_left,← mle_add]
    rfl
  rw [beginGame,tensorCheck,ite_eq_left rfl,settle,read_pair,ite_eq_left split,settle,advance]
  rw [tensorTruth_nil,← rows_of_columns w (tail := t) rfl,← rows_of_columns w (tail := t) rfl]
  congr 1
  funext x
  rcases x with _ | ⟨p,v⟩ <;> rfl

def messages (w : Table) (t : List E) (d : Draw) (ds : List Draw) : List Frame :=
  rounds (combRound t.length (tensorTables w t (field d)) productComb) [] ds

theorem generated (w placeholder : Table) (a : E) (t : List E) (d : Draw)
    (ds : List Draw) (count : ds.length = t.length) (n : Fin 4096) :
    let p := ds.map field
    let η := field d
    settle Wire.Opening.reader (Wire.Opening.pack (finish w t η p) n)
      (play (messages w t d ds) (beginGame w placeholder a t d)) 0 =
        .pure (some (p,mle p (tensorWeight t η),last w t η p)) := by
  let r := tensorTables w t (field d)
  have played := replay (combRound_truth t.length 2 r productComb productComb_degree)
    (combRound t.length (tensorTables placeholder t (field d)) productComb)
    (forward t (field d)) [] ds (by simp [count])
  simp only [count,List.nil_append] at played
  dsimp only
  rw [begins,messages,played]
  have endClaim : combTruth t.length r productComb (ds.map field) = last w t (field d) (ds.map field) := by
    have eq := product_truth_final (ds.map field) r
    rw [List.length_map,count] at eq
    rw [eq,mul_comm]
    rfl
  rw [endClaim,forward,settle,finish,read_scalar,ite_eq_left rfl,settle]

open Wire.Opening (coords drawE tensorScale tensorPoint Replies)
open Fresh24.W24Link.CanonicalData (unpack unpack_tensor)
open K30V29W29 (level₃ level₄ level₅ level₆)

def start : Fin 5 → ℕ := ![358,446,528,623,717]
def width : Fin 5 → ℕ := ![21,18,17,16,16]
def target : Fin 5 → Shape := ![level₃.shape,level₄.shape,level₅.shape,level₆.shape,Key30.terminal]
def stop (i : Fin 5) := start i + 1 + width i

theorem schedule : (∀ i : Fin 4, stop i.castSucc = 108 + Draws.stage i.succ) ∧
    stop 4 = 108 + 626 ∧ ∀ i, start i - width i - 1 ≥ 108 ∧
      width i = Nat.log 2 ((target i).innerDegree / 2) +
        (Nat.log 2 (target i).blockLength + Nat.clog 2 (target i).blocks) := by decide

variable (answers : Replies) (nonce : ℕ → Fin 4096) (i : Fin 5)

def draw (j : ℕ) : Draw := (answers j,nonce j)

def tape : List Draw :=
  List.ofFn fun j : Fin (width i) => draw answers nonce (start i+1+j.val)

theorem point :
    (tape answers nonce i).map field = tensorPoint answers (start i) (width i) := by
  rw [tape,List.map_ofFn]
  rfl

def tail := coords answers (start i - width i) (width i)

def head := drawE answers (start i - width i - 1)

def result (w : Table) : List E × E × E :=
  let p := tensorPoint answers (start i) (width i)
  let θ := tensorScale answers (start i) (width i)
  (p,θ,θ * mle p (packed (E := E) w))

def row (w : Table) : Readers.Tensor E (target i) × E :=
  let x := result answers i w
  (unpack (x.1,x.2.2),x.2.1)

theorem row_result (w : Table) :
    (row answers i w).1.tensor (row answers i w).2 = result answers i w := by
  apply unpack_tensor
  simp only [result,tensorPoint,coords,List.length_ofFn]
  exact (schedule.2.2 i).2

def finalSlot (w : Table) := single (.scalar (result answers i w).2.2)

theorem scheduled_game (w placeholder : Table) :
    let t := tail answers i
    let d := draw answers nonce (start i)
    let r := row answers i w
    settle Wire.Opening.reader (Wire.Opening.pack (finalSlot answers i w) (nonce (stop i)))
      (play (messages w t d (tape answers nonce i))
        (beginGame w placeholder (head answers i) t d)) 0 =
      .pure (some (r.1.tensor r.2)) := by
  have len : (tape answers nonce i).length = (tail answers i).length := by
    simp only [tape,tail,coords,List.length_ofFn]
  have ok := generated w placeholder (head answers i) (tail answers i)
    (draw answers nonce (start i)) (tape answers nonce i) len (nonce (stop i))
  dsimp only at ok ⊢
  rw [point] at ok
  rw [row_result]
  exact ok

open Fresh24.W24Link (Row)

set_option maxHeartbeats 170000
def pointRow : Readers.Tensor E (target i) × E :=
  (unpack (tensorPoint answers (start i) (width i),0),tensorScale answers (start i) (width i))

theorem coordinates :
    ((pointRow answers i).1.tensor (pointRow answers i).2).1 =
      tensorPoint answers (start i) (width i) := by
  exact congrArg Prod.fst (unpack_tensor
    (a := Nat.log 2 ((target i).innerDegree / 2))
    (c := Nat.log 2 (target i).blockLength) (k := Nat.clog 2 (target i).blocks)
    (tensorPoint answers (start i) (width i),tensorScale answers (start i) (width i),0)
    (by simp only [tensorPoint,coords,List.length_ofFn]; exact (schedule.2.2 i).2))

def points (m : Readers.Message .v29w29 E) : Readers.Message .v29w29 E :=
  {m with
    last := (pointRow answers 4).1
    scale := (pointRow answers 4).2
    fold := fun j => match j with
      | 0 => {m.fold 0 with row := unpack (coords answers 283 25,0)}
      | 1 => {m.fold 1 with row := pointRow answers 0}
      | 2 => {m.fold 2 with row := pointRow answers 1}
      | 3 => {m.fold 3 with row := pointRow answers 2}
      | 4 => {m.fold 4 with row := pointRow answers 3}}

def branch (c : Certificate) (v : Table) : Layers.Branch :=
  ⟨{c with opening := points answers c.opening},v,
    fun j => answers (108 + Draws.stage j),Wire.Opening.blank⟩

variable (s : Supply) (A : Fresh.Key) (c : Certificate) (v : Table)

def output : Fin 5 → Table :=
  let z := branch answers c v
  ![Layers.output₂ s A z,Layers.output₃ s A z,Layers.output₄ s A z,
    Layers.output₅ s A z,Layers.output₆ s A z]

def opening : Readers.Message .v29w29 E :=
  let final := row answers 4 (output answers s A c v 4)
  {(Layers.certificate s A (branch answers c v)).opening with last := final.1, scale := final.2}

def readRow (m : Readers.Message .v29w29 E) : Fin 5 → List E × E × E
  | 0 => Row.tensor (m.fold 1).row.1 (m.fold 1).row.2
  | 1 => Row.tensor (m.fold 2).row.1 (m.fold 2).row.2
  | 2 => Row.tensor (m.fold 3).row.1 (m.fold 3).row.2
  | 3 => Row.tensor (m.fold 4).row.1 (m.fold 4).row.2
  | 4 => m.last.tensor m.scale

private theorem observe {l : Key20.Level} {m : ℕ} (q : 4*m = l.shape.innerDegree)
    (key : NightstreamFPrime.Spec.Compression.Akita.Key l.shape) (op : OpeningKey l.opening)
    (w : Table) (r : Readers.Tensor E l.shape × E) :
    let x := r.1.tensor r.2
    let b := (Layers.emit (l := l) q key op (packed (E := E) w) r).row
    Row.tensor b.1 b.2 = (x.1,x.2.1,x.2.1 * mle x.1 (packed (E := E) w)) := rfl

private theorem read_generated :
    let x := (pointRow answers i).1.tensor (pointRow answers i).2
    readRow (opening answers s A c v) i =
      (x.1,x.2.1,x.2.1 * mle x.1 (packed (E := E) (output answers s A c v i))) := by
  let o := Registered.tower s A
  match i with
  | 0 => exact observe (l := level₃) K30V29W29.quarter₃ o.key₃ o.openKey₃
             (output answers s A c v 0) (pointRow answers 0)
  | 1 => exact observe (l := level₄) K30V29W29.quarter₄ o.key₄ o.openKey₄
             (output answers s A c v 1) (pointRow answers 1)
  | 2 => exact observe (l := level₅) K30V29W29.quarter₅ o.key₅ o.openKey₅
             (output answers s A c v 2) (pointRow answers 2)
  | 3 => exact observe (l := level₆) K30V29W29.quarter₆ o.key₆ o.openKey₆
             (output answers s A c v 3) (pointRow answers 3)
  | 4 =>
    refine Eq.trans (row_result answers 4 (output answers s A c v 4)) ?_
    rw [coordinates]
    rfl

theorem opened :
    readRow (opening answers s A c v) i = result answers i (output answers s A c v i) := by
  have eq := read_generated answers i s A c v
  refine eq.trans ?_
  rw [coordinates]
  rfl

theorem accepted (placeholder : Table) :
    let w := output answers s A c v i
    let t := tail answers i
    let d := draw answers nonce (start i)
    settle Wire.Opening.reader (Wire.Opening.pack (finalSlot answers i w) (nonce (stop i)))
      (play (messages w t d (tape answers nonce i))
        (beginGame w placeholder (head answers i) t d)) 0 =
      .pure (some (readRow (opening answers s A c v) i)) := by
  rw [opened,← row_result]
  exact scheduled_game answers nonce i _ placeholder

set_option maxHeartbeats 700000

variable {answers} {other : Replies} {k : ℕ}
    (prior : ∀ j, j < k → answers j = other j)

include prior in
theorem row_fixed (ready : stop i ≤ k) : pointRow answers i = pointRow other i := by
  unfold stop at ready
  unfold pointRow tensorScale tensorPoint drawE
  rw [Wire.Opening.coords_eq prior ready,
    Wire.Opening.coords_eq prior (show start i - width i + width i ≤ k by omega),
    prior _ (by omega)]

include prior in
private theorem fixed₂ (ready : 308 < k) :
    Layers.output₂ s A (branch answers c v) = Layers.output₂ s A (branch other c v) := by
  unfold Layers.output₂
  have same : ((branch answers c v).cert.opening.fold 0).row =
      ((branch other c v).cert.opening.fold 0).row := by
    simp only [branch,points,Wire.Opening.coords_eq prior (a := 283) (n := 25) (by omega)]
    rfl
  rw [same]
  exact congrArg (fun a => Lift.output (supply .v29w29 s) (Registered.tower s A).β₂
    (Row.segment ((branch other c v).cert.opening.fold 0).row coefficient.opening) v a)
    (prior 308 ready)

include prior in
private theorem fixed₃ (ready : 380 < k) :
    Layers.output₃ s A (branch answers c v) = Layers.output₃ s A (branch other c v) := by
  have r := row_fixed 0 prior (le_trans (show stop 0 ≤ 380 by decide) ready.le)
  have same : Layers.challenge₃ s A (branch answers c v) =
      Layers.challenge₃ s A (branch other c v) := by
    funext b
    simp only [Layers.challenge₃,Layers.slots₃,branch]
    rw [prior _ (show 108 + Draws.stage 1 < k from ready)]
  unfold Layers.output₃
  rw [fixed₂ s A c v prior (by omega),same]
  simp only [branch,points,r]

include prior in
private theorem fixed₄ (ready : 465 < k) :
    Layers.output₄ s A (branch answers c v) = Layers.output₄ s A (branch other c v) := by
  have r := row_fixed 1 prior (le_trans (show stop 1 ≤ 465 by decide) ready.le)
  have same : Layers.challenge₄ s A (branch answers c v) =
      Layers.challenge₄ s A (branch other c v) := by
    funext b
    simp only [Layers.challenge₄,Layers.slots₄,branch]
    rw [prior _ (show 108 + Draws.stage 2 < k from ready)]
  unfold Layers.output₄
  rw [fixed₃ s A c v prior (by omega),same]
  simp only [branch,points,r]

include prior in
private theorem fixed₅ (ready : 546 < k) :
    Layers.output₅ s A (branch answers c v) = Layers.output₅ s A (branch other c v) := by
  have r := row_fixed 2 prior (le_trans (show stop 2 ≤ 546 by decide) ready.le)
  have same : Layers.challenge₅ s A (branch answers c v) =
      Layers.challenge₅ s A (branch other c v) := by
    funext b
    simp only [Layers.challenge₅,Layers.slots₅,branch]
    rw [prior _ (show 108 + Draws.stage 3 < k from ready)]
  unfold Layers.output₅
  rw [fixed₄ s A c v prior (by omega),same]
  simp only [branch,points,r]

include prior in
private theorem fixed₆ (ready : 640 < k) :
    Layers.output₆ s A (branch answers c v) = Layers.output₆ s A (branch other c v) := by
  have r := row_fixed 3 prior (le_trans (show stop 3 ≤ 640 by decide) ready.le)
  have same : Layers.challenge₆ s A (branch answers c v) =
      Layers.challenge₆ s A (branch other c v) := by
    funext b
    simp only [Layers.challenge₆,Layers.slots₆,branch]
    rw [prior _ (show 108 + Draws.stage 4 < k from ready)]
  unfold Layers.output₆
  rw [fixed₅ s A c v prior (by omega),same]
  simp only [branch,points,r]

include prior in
theorem output_fixed (ready : 108 + Draws.stage i < k) :
    output answers s A c v i = output other s A c v i := by
  match i with
  | 0 => exact fixed₂ s A c v prior ready
  | 1 => exact fixed₃ s A c v prior ready
  | 2 => exact fixed₄ s A c v prior ready
  | 3 => exact fixed₅ s A c v prior ready
  | 4 => exact fixed₆ s A c v prior ready

include prior in
theorem final_fixed (ready : stop i ≤ k) :
    finalSlot answers i (output answers s A c v i) =
      finalSlot other i (output other s A c v i) := by
  have past : 108 + Draws.stage i < stop i := (show ∀ j, 108 + Draws.stage j < stop j by decide) i
  rw [output_fixed i s A c v prior (past.trans_le ready)]
  unfold stop at ready
  unfold finalSlot result tensorScale tensorPoint drawE
  rw [Wire.Opening.coords_eq prior ready,
    Wire.Opening.coords_eq prior (show start i - width i + width i ≤ k by omega),
    prior _ (by omega)]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.Draw
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.Frame
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.Result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.field
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.play
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.polynomial
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.rounds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.replay
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.columns
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.last
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.forward
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.read_first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.beginGame
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.begins
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.messages
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.generated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.start
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.width
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.target
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.stop
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.schedule
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.draw
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.tape
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.point
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.head
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.row
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.row_result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.finalSlot
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.scheduled_game
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.pointRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.coordinates
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.points
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.branch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.output
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.opening
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.readRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.opened
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.row_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.output_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Tensor.final_fixed
