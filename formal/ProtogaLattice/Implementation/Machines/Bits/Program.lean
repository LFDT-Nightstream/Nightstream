import ProtogaLattice.Implementation.Machines.Bits.AffineProgram
import ProtogaLattice.Implementation.Machines.Bits.Select
import ProtogaLattice.Proofs.History.Recovery.Reporter.RepackRun
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Affine programs on framed bit strings
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalBitProgram

open Protocols.IVC PhysicalTapeUpdate PhysicalChildFanout FoldProjectionMachine Turing

def raw : Encoding (List Bool) :=
  ⟨id, some, fun _ _ => by simp [eq_comm]⟩

def Program {α β : Type} (input : Encoding α) (result : Encoding β) (f : α → β) : Prop :=
  ∃ control slope fixed, Nonempty (AffineMachine control slope fixed input result f)

theorem Program.transport {α β α' β' : Type}
    {input : Encoding α} {result : Encoding β} {in' : Encoding α'} {out' : Encoding β'}
    {f : α → β} {g : α' → β'} (p : Program input result f) (embed : α' → α)
    (sameInput : ∀ a, input.encode (embed a) = in'.encode a)
    (sameOutput : ∀ a, result.encode (f (embed a)) = out'.encode (g a)) :
    Program in' out' g := by
  obtain ⟨c,s,d,⟨M⟩⟩ := p
  refine ⟨c,s,d,⟨M.machine,M.finiteAlphabet,M.controlBound,?_⟩⟩
  intro a
  simpa only [sameInput, sameOutput] using M.computes (embed a)

theorem Program.compose {α β γ : Type}
    {input : Encoding α} {middle : Encoding β} {result : Encoding γ}
    {f : α → β} {g : β → γ} (P : Program input middle f) (Q : Program middle result g) :
    Program input result (g ∘ f) := by
  obtain ⟨_,_,_,⟨p⟩⟩ := P
  obtain ⟨_,_,_,⟨q⟩⟩ := Q
  exact ⟨_,_,_,PhysicalAffineProgram.compose p q⟩

theorem Program.product {α β γ : Type}
    {input : Encoding α} {left : Encoding β} {right : Encoding γ}
    {f : α → β} {g : α → γ} (P : Program input left f) (Q : Program input right g) :
    Program input (pairEncoding left right) (fun a => (f a,g a)) := by
  obtain ⟨_,_,_,⟨p⟩⟩ := P
  obtain ⟨_,_,_,⟨q⟩⟩ := Q
  exact ⟨_,_,_,PhysicalAffineProgram.product p q⟩

theorem raw_frame {α : Type} {input : Encoding α} {f g : α → List Bool}
    (P : Program input raw f) (Q : Program input raw g) :
    Program input raw (fun a => frame (f a) (g a)) :=
  (P.product Q).transport id (fun _ => rfl) (fun _ => rfl)

theorem constant (bytes : List Bool) :
    Nonempty (AffineMachine (bytes.length+14) 1 2 raw raw (fun _ => bytes)) := by
  refine AffineMachine.of_realizes (p := ConstantOutput.profile bytes.length) ?_ ?_
  · exact ⟨_, ConstantOutput.admitted bytes, fun _ => rfl⟩
  · intro n
    simp [ConstantOutput.profile]

namespace Split

open PhysicalBitFilter

inductive Phase | marker | payload | suffix deriving DecidableEq
instance : Fintype Phase := ⟨{.marker,.payload,.suffix}, by intro p; cases p <;> decide⟩

def step (first : Bool) : Phase → Bool → Phase × Option Bool
  | .marker,b => (if b then .payload else .suffix,none)
  | .payload,b => (.marker,if first then some b else none)
  | .suffix,b => (.suffix,if first then none else some b)

def fst (bits : List Bool) : List Bool := output (step true) .marker bits
def snd (bits : List Bool) : List Bool := output (step false) .marker bits

theorem suffix (first : Bool) (bs : List Bool) :
    output (step first) .suffix bs = if first then [] else bs := by
  induction bs with
  | nil => cases first <;> rfl
  | cons _ _ ih => cases first <;> simp_all [step,output]

theorem fields (first : Bool) (left right : List Bool) :
    output (step first) .marker (frame left right) = if first then left else right := by
  induction left with
  | nil => simpa only [frame, output, step, Bool.false_eq_true, ite_false, Option.toList_none,
      List.nil_append] using suffix first right
  | cons b xs ih => cases first <;> simp_all [step,output,frame]

@[simp] theorem fst_frame (left right : List Bool) : fst (frame left right) = left :=
  fields true left right

@[simp] theorem snd_frame (left right : List Bool) : snd (frame left right) = right :=
  fields false left right

theorem program_fst :
    Nonempty (AffineMachine (controlSize (machine .marker (step true)).tm) 2 2 raw raw fst) :=
  affine _ _ _ _ _ fun _ => rfl

theorem program_snd :
    Nonempty (AffineMachine (controlSize (machine .marker (step false)).tm) 2 2 raw raw snd) :=
  affine _ _ _ _ _ fun _ => rfl

end Split

namespace Choose

open PhysicalBitFilter

inductive Header | start | first | marker | payload deriving DecidableEq
instance : Fintype Header := ⟨{.start,.first,.marker,.payload}, by intro p; cases p <;> decide⟩

abbrev State := (Header ⊕ PhysicalSelect.Phase) × Bool

def step : State → Bool → State × Option Bool
  | (.inl .start,_), b => ((if b then .inl .first else .inr .prefix,false),none)
  | (.inl .first,_), b => ((.inl .marker,b),none)
  | (.inl .marker,flag), b => ((if b then .inl .payload else .inr .prefix,flag),none)
  | (.inl .payload,flag), _ => ((.inl .marker,flag),none)
  | (.inr phase,flag), b =>
    let ((next, flag'), emitted) := PhysicalSelect.step (phase,flag) b
    ((.inr next,flag'), emitted)

def choose (bits : List Bool) : List Bool := output step (.inl .start,false) bits

theorem output_body (phase : PhysicalSelect.Phase) (flag : Bool) (bs : List Bool) :
    output step (.inr phase,flag) bs = output PhysicalSelect.step (phase,flag) bs := by
  induction bs generalizing phase flag with
  | nil => rfl
  | cons b bs ih =>
    simp only [output,step]
    cases h : PhysicalSelect.step (phase,flag) b with
    | mk next emitted =>
      rcases next with ⟨phase',flag'⟩
      simp only [ih]

theorem skip_condition (flags payload : List Bool) (flag : Bool) :
    output step (.inl .marker,flag) (frame flags payload) =
      output PhysicalSelect.step (.prefix,flag) payload := by
  induction flags with
  | nil => exact output_body .prefix flag payload
  | cons _ _ ih => exact ih

theorem framed (condition left right : List Bool) :
    choose (frame condition (frame left right)) = if condition.headD false then left else right := by
  cases condition with
  | nil =>
    change output step (.inr .prefix,false) (frame left right) = right
    rw [output_body]
    exact PhysicalSelect.fields false left right
  | cons flag rest =>
    change output step (.inl .marker,flag) (frame rest (frame left right)) = if flag then left else right
    rw [skip_condition]
    exact PhysicalSelect.fields flag left right

theorem program :
    Nonempty (AffineMachine (controlSize (machine (.inl .start,false) step).tm) 2 2 raw raw choose) :=
  affine _ _ _ _ _ fun _ => rfl

end Choose

section Tags

open PhysicalBitFilter

private def headStep (first bit : Bool) : Bool × Option Bool :=
  (false,if first then some bit else none)

private def tailStep (first bit : Bool) : Bool × Option Bool :=
  (false,if first then none else some bit)

theorem headProgram :
    Nonempty (AffineMachine (controlSize (machine true headStep).tm) 2 2 raw raw (List.take 1)) := by
  have rest (bs : List Bool) : output headStep false bs = [] := by
    induction bs <;> simp_all [output,headStep]
  refine affine true headStep raw raw _ ?_
  intro bs
  cases bs <;> simp [raw,output,headStep,rest]

theorem tailProgram :
    Nonempty (AffineMachine (controlSize (machine true tailStep).tm) 2 2 raw raw (List.drop 1)) := by
  have rest (bs : List Bool) : output tailStep false bs = bs := by
    induction bs <;> simp_all [output,tailStep]
  refine affine true tailStep raw raw _ ?_
  intro bs
  cases bs <;> simp [raw,output,tailStep,rest]

open PhysicalAffineProgram.ReadBits in
theorem tagProgram (b : Bool) :
    Nonempty (AffineMachine
      (controlSize (CompactReporter.Repack.machine (PhysicalAffineProgram.ReadBits.machine .raw) [b] 0).tm)
      4 6 raw raw (b :: ·)) := by
  let M := PhysicalAffineProgram.ReadBits.machine .raw
  let tm := CompactReporter.Repack.machine M [b] 0
  refine ⟨⟨tm,finite,le_rfl,?_⟩⟩
  intro bits
  have run : Nonempty (TM2OutputsInTime M.tm
      ((machineInput ([b]++bits++[]) []).map M.inputAlphabet.symm)
      (some (((b::bits)).map M.outputAlphabet.symm)) (2*(b::bits).length+2)) := by
    change Nonempty (TM2OutputsInTime M.tm
      ((machineInput ([b]++bits++[]) []).map id)
      (some (((b::bits)).map id)) _)
    simpa only [List.map_id,List.append_nil,List.singleton_append] using raw_outputs (b::bits)
  obtain ⟨r⟩ := run
  have out := CompactReporter.Repack.outputs M [b] bits [] [] (b::bits) r
  change Nonempty (TM2OutputsInTime tm.tm ((machineInput bits []).map M.inputAlphabet.symm)
    (some ((b::bits).map M.outputAlphabet.symm)) (4*bits.length+6))
  have cost : (2*(b::bits).length+2)+CompactReporter.Repack.overhead bits.length 0 = 4*bits.length+6 := by
    simp only [CompactReporter.Repack.overhead,List.length_cons]
    omega
  simpa only [List.length_nil, List.nil_append, cost] using out

theorem equalProgram :
    Nonempty (AffineMachine (controlSize FramedEqual.machine.tm) 2 1
      (pairEncoding raw raw) raw (fun p => [decide (p.1 = p.2)])) := by
  obtain ⟨M⟩ := PhysicalPendingUpdate.comparison raw
  exact ⟨⟨M.machine, M.finiteAlphabet, M.controlBound, M.computes⟩⟩

end Tags

inductive Expr where
  | input
  | fst (pair : Expr)
  | snd (pair : Expr)
  | frame (left right : Expr)
  | const (bits : List Bool)
  | choice (condition yes no : Expr)
  | tag (b : Bool) (value : Expr)
  | tail (value : Expr)
  | head (value : Expr)
  | equal (left right : Expr)
  | map (f : List Bool → List Bool) (certificate : Program raw raw f) (value : Expr)
  | charged (control slope fixed : ℕ) (f : List Bool → List Bool)
      (certificate : Nonempty (AffineMachine control slope fixed raw raw f)) (value : Expr)
  | seq (before after : Expr)

@[simp] def Expr.eval : Expr → List Bool → List Bool
  | .input, bits => bits
  | .fst p, bits => Split.fst (p.eval bits)
  | .snd p, bits => Split.snd (p.eval bits)
  | .frame l r, bits => FoldProjectionMachine.frame (l.eval bits) (r.eval bits)
  | .const value, _ => value
  | .choice condition yes no, bits =>
    if (condition.eval bits).headD false then yes.eval bits else no.eval bits
  | .tag b value, bits => b :: value.eval bits
  | .tail value, bits => (value.eval bits).drop 1
  | .head value, bits => (value.eval bits).take 1
  | .equal l r, bits => [decide (l.eval bits = r.eval bits)]
  | .map f _ value, bits => f (value.eval bits)
  | .charged _ _ _ f _ value, bits => f (value.eval bits)
  | .seq before after, bits => after.eval (before.eval bits)

structure Cost where
  control : ℕ
  slope : ℕ
  fixed : ℕ

abbrev At {α β : Type} (p : Cost) (input : Encoding α) (result : Encoding β) (f : α → β) :=
  Nonempty (AffineMachine p.control p.slope p.fixed input result f)

def Cost.thenDo (p q : Cost) : Cost :=
  ⟨p.control+q.control+43, p.slope+(q.slope+2)*(1+p.control*p.slope),
    p.fixed+q.fixed+4+(q.slope+2)*(1+p.control*p.fixed)⟩

def Cost.both (p q : Cost) : Cost :=
  ⟨p.control+q.control+62, p.slope+q.slope+2+2*(1+p.control*p.slope)+2*(1+q.control*q.slope),
    p.fixed+q.fixed+9+2*(1+p.control*p.fixed)+2*(1+q.control*q.fixed)⟩

theorem At.transport {α β α' β' : Type} {p : Cost}
    {input : Encoding α} {result : Encoding β} {in' : Encoding α'} {out' : Encoding β'}
    {f : α → β} {g : α' → β'} (w : At p input result f) (embed : α' → α)
    (sameInput : ∀ a, input.encode (embed a) = in'.encode a)
    (sameOutput : ∀ a, result.encode (f (embed a)) = out'.encode (g a)) :
    At p in' out' g := by
  obtain ⟨M⟩ := w
  refine ⟨⟨M.machine,M.finiteAlphabet,M.controlBound,?_⟩⟩
  intro a
  simpa only [sameInput, sameOutput] using M.computes (embed a)

theorem At.compose {α β γ : Type} {p q : Cost}
    {input : Encoding α} {middle : Encoding β} {result : Encoding γ}
    {f : α → β} {g : β → γ} (P : At p input middle f) (Q : At q middle result g) :
    At (p.thenDo q) input result (g ∘ f) := by
  obtain ⟨l⟩ := P
  obtain ⟨r⟩ := Q
  exact PhysicalAffineProgram.compose l r

theorem At.product {α β γ : Type} {p q : Cost}
    {input : Encoding α} {left : Encoding β} {right : Encoding γ}
    {f : α → β} {g : α → γ} (P : At p input left f) (Q : At q input right g) :
    At (p.both q) input (pairEncoding left right) (fun a => (f a,g a)) := by
  obtain ⟨l⟩ := P
  obtain ⟨r⟩ := Q
  exact PhysicalAffineProgram.product l r

theorem At.frame {α : Type} {p q : Cost} {input : Encoding α} {f g : α → List Bool}
    (P : At p input raw f) (Q : At q input raw g) :
    At (p.both q) input raw (fun a => frame (f a) (g a)) :=
  At.transport (At.product P Q) id (fun _ => rfl) (fun _ => rfl)

noncomputable def Program.cost {α β : Type} {input : Encoding α} {result : Encoding β} {f : α → β}
    (p : Program input result f) : Cost :=
  ⟨Classical.choose p, Classical.choose (Classical.choose_spec p),
    Classical.choose (Classical.choose_spec (Classical.choose_spec p))⟩

theorem Program.atCost {α β : Type} {input : Encoding α} {result : Encoding β} {f : α → β}
    (p : Program input result f) : At p.cost input result f :=
  Classical.choose_spec (Classical.choose_spec (Classical.choose_spec p))

private noncomputable def filterCost {Q : Type} [Fintype Q] (start : Q) (step : Q → Bool → Q × Option Bool) : Cost :=
  ⟨controlSize (PhysicalBitFilter.machine start step).tm,2,2⟩

noncomputable def Expr.cost : Expr → Cost
  | .input => ⟨controlSize (PhysicalAffineProgram.ReadBits.machine .raw).tm,2,2⟩
  | .fst p => p.cost.thenDo (filterCost Split.Phase.marker (Split.step true))
  | .snd p => p.cost.thenDo (filterCost Split.Phase.marker (Split.step false))
  | .frame l r => l.cost.both r.cost
  | .const bytes => ⟨bytes.length+14,1,2⟩
  | .choice condition yes no =>
    (condition.cost.both (yes.cost.both no.cost)).thenDo (filterCost (.inl Choose.Header.start,false) Choose.step)
  | .tag b value => value.cost.thenDo
    ⟨controlSize (CompactReporter.Repack.machine (PhysicalAffineProgram.ReadBits.machine .raw) [b] 0).tm,4,6⟩
  | .tail value => value.cost.thenDo (filterCost true tailStep)
  | .head value => value.cost.thenDo (filterCost true headStep)
  | .equal l r => (l.cost.both r.cost).thenDo ⟨controlSize FramedEqual.machine.tm,2,1⟩
  | .map _ p value => value.cost.thenDo p.cost
  | .charged control slope fixed _ _ value => value.cost.thenDo ⟨control,slope,fixed⟩
  | .seq before after => before.cost.thenDo after.cost

theorem Expr.compileAtCost (e : Expr) : At e.cost raw raw e.eval := by
  induction e with
  | input => exact PhysicalAffineProgram.identity raw
  | fst _ ih => exact At.compose ih Split.program_fst
  | snd _ ih => exact At.compose ih Split.program_snd
  | frame _ _ l r => exact At.frame l r
  | const value => exact constant value
  | choice cond yes no condP yesP noP =>
    refine At.transport (At.compose (At.frame condP (At.frame yesP noP)) Choose.program) id (fun _ => rfl) ?_
    intro bits
    exact Choose.framed (cond.eval bits) (yes.eval bits) (no.eval bits)
  | tag b _ ih => exact At.compose ih (tagProgram b)
  | tail _ ih => exact At.compose ih tailProgram
  | head _ ih => exact At.compose ih headProgram
  | equal _ _ l r => exact At.compose (q := ⟨controlSize FramedEqual.machine.tm,2,1⟩) (At.product l r) equalProgram
  | map _ certificate _ ih => exact At.compose ih certificate.atCost
  | charged control slope fixed _ certificate _ ih =>
    exact At.compose (q := ⟨control,slope,fixed⟩) ih certificate
  | seq _ _ first second => exact At.compose first second

theorem Expr.compile (e : Expr) : Program raw raw e.eval :=
  ⟨e.cost.control, e.cost.slope, e.cost.fixed, e.compileAtCost⟩

theorem Expr.compileForAtCost {α β : Type} (e : Expr) (input : Encoding α) (result : Encoding β) (f : α → β)
    (correct : ∀ a, e.eval (input.encode a) = result.encode (f a)) : At e.cost input result f :=
  At.transport e.compileAtCost input.encode (fun _ => rfl) correct

theorem Expr.compileFor {α β : Type} (e : Expr) (input : Encoding α) (result : Encoding β) (f : α → β)
    (correct : ∀ a, e.eval (input.encode a) = result.encode (f a)) : Program input result f :=
  ⟨_, _, _, e.compileForAtCost input result f correct⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalBitProgram
