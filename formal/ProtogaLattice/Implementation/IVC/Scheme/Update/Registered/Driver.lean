import ProtogaLattice.Implementation.IVC.Scheme.Update.Registered.Sequence
import ProtogaLattice.Implementation.IVC.Scheme.Update.Registered.Header
import ProtogaLattice.Implementation.Folding.Lane.Prover.Input.Encoding
import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoice
import ProtogaLattice.Implementation.Machines.Bytecode.KeepHeader

/-!
# A byte machine for a linked sequence of registered updates

HyperNova Definition 11(iv). The input consists of one initial request and the
subsequent advice vectors, each framed in front of the preceding input.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateDriver

open CompilerModel RegisteredUpdateTime RegisteredUpdateSequence BytePolynomial
open Protocols.IVC VerifierPrefixTable

theorem proof_from_fields (c : Configuration) :
    Computes (@fields c) (fun r => (accepted r).val.nextBytes) := by
  have run := fromTime (UpdateSnapshotMachine.prefix_program (table c)) (Polynomial.X+1) (by simp)
  simpa only [id_eq,RegisteredUpdateTime.lookup] using run.on (@fields c)

abbrev Advice (c : Configuration) := Fin c.lane.ww → Fin Params.v1Modulus

inductive Chain (c : Configuration) : ℕ → Type
  | start (r : Request c) : Chain c 0
  | step {n} (previous : Chain c n) (advice : Advice c) : Chain c (n+1)

def Chain.args {c : Configuration} : {n : ℕ} → Chain c n → UpdateArgs c.lane
  | _, .start r => r.val
  | _, .step previous advice => advance previous.args advice

def Chain.Valid {c : Configuration} : {n : ℕ} → Chain c n → Prop
  | _, .start _ => True
  | _, .step previous advice => previous.Valid ∧ previous.args.i+1 < 64 ∧
      c.lane.valid (c.lane.F previous.args.zi previous.args.advice) advice

theorem Chain.accepted {c : Configuration} {n} (xs : Chain c n) (valid : xs.Valid) :
    Update.Accepted ⟨c,xs.args⟩ := by
  induction xs with
  | start r => exact r.property
  | step previous advice ih => exact advance_accepted ⟨previous.args,ih valid.1⟩ advice valid.2.1 valid.2.2

def Chain.bytes {c : Configuration} : {n : ℕ} → Chain c n → List UInt8
  | _, .start r => (RegisteredUpdateTime.accepted r).val.inputBytes
  | _, .step previous advice => FoldProverInput.source (bits (fieldWords advice)) previous.bytes

abbrev Input (c : Configuration) (n : ℕ) := {xs : Chain c n // xs.Valid}

def lastRequest {c : Configuration} {n} (x : Input c n) : Request c := ⟨x.val.args,x.val.accepted x.property⟩

def split {c : Configuration} {n} : Input c (n+1) → Input c n × Advice c
  | ⟨.step previous advice,h⟩ => (⟨previous,h.1⟩,advice)

theorem keep_frame : Computes (fun x : List UInt8 × List UInt8 => FoldProverInput.source x.1 x.2)
    (fun x => LaneCost.framed x.1) := by
  let m := FoldProverInput.program true
  refine ⟨⟨KeepHeader.keep m 44 true⟩,3*Polynomial.X^2+11*Polynomial.X+13,?_⟩
  rintro ⟨body,tail⟩
  let digits := CompilerCCS.CellReader.digits body.length
  let N := (FoldProverInput.source body tail).length
  have frame : LaneCost.framed body = digits ++ 44 :: body := by
    simp [LaneCost.framed,bits,digits,CompilerCCS.CellReader.digits,List.append_assoc]
  have src : FoldProverInput.source body tail = digits ++ 44 :: (body ++ tail) := by
    simp only [FoldProverInput.source,frame,List.append_assoc,List.cons_append]
  have read := FoldProverInput.frame_time true body tail
  change Nonempty (Turing.TM2OutputsInTime m.tm _ (some body) (3*N^2+8*N+8)) at read
  rw [src] at read
  obtain ⟨r⟩ := KeepHeader.keep_delimited m 44 digits (body++tail) body
    (CompilerCCS.CellReader.comma_not_mem _) _ read
  erw [← src,← frame] at r
  refine ⟨{r with steps_le_m := r.steps_le_m.trans ?_}⟩
  have le : digits.length ≤ N := by simp [N,src]
  change _ ≤ (3*Polynomial.X^2+11*Polynomial.X+13).eval N
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_X,Polynomial.eval_ofNat]
  omega

theorem transition (c : Configuration) :
    Computes (fun x : Request c × Advice c => FoldProverInput.source (bits (fieldWords x.2)) (fields x.1))
      (fun x => UpdateInput.dynamic ⟨c,advance x.1.val x.2⟩) := by
  let pair (x : Request c × Advice c) := (bits (fieldWords x.2),fields x.1)
  have previous := (FoldProverInput.frame false).on pair
  have fresh := (FoldProverInput.frame true).on pair
  simp only [ite_true,Bool.false_eq_true,ite_false,pair] at previous fresh
  have read : Computes (@fields c) (fun r : Request c =>
      bits ([r.val.i+1] ++ fieldWords r.val.z0 ++ fieldWords (c.lane.F r.val.zi r.val.advice))) :=
    RegisteredUpdateHeader.header.on (fun r : Request c => (accepted r).val)
  have header := previous.follow (read.on Prod.fst)
  have proof := previous.follow ((proof_from_fields c).on Prod.fst)
  have assemble := (header.append fresh).append proof
  simpa only [advance,UpdateInput.dynamic,UpdateInput.prior,accepted,Update.nextBytes,
    CompilerCCS.ShapeMatrix.bits_append,List.append_assoc] using assemble

theorem driver_fields (c : Configuration) (n : ℕ) :
    Computes (fun x : Input c n => x.val.bytes) (fun x => fields (lastRequest x)) := by
  induction n with
  | zero =>
    have read := fromTime UpdateInput.dynamic_affine (26*Polynomial.X+16) (by simp)
    have h := read.on (fun x : Input c 0 => accepted (lastRequest x))
    have start (x : Input c 0) : (accepted (lastRequest x)).val.inputBytes = x.val.bytes := by
      rcases x with ⟨xs,h⟩
      cases xs
      rfl
    simpa only [start,fields] using h
  | succ n ih =>
    let pair (x : Input c (n+1)) := (bits (fieldWords (split x).2),(split x).1.val.bytes)
    have src (x : Input c (n+1)) : FoldProverInput.source (pair x).1 (pair x).2 = x.val.bytes := by
      rcases x with ⟨xs,h⟩
      cases xs
      rfl
    have fresh := keep_frame.on pair
    have previous := (FoldProverInput.frame false).on pair
    simp only [src,Bool.false_eq_true,ite_false,pair] at fresh previous
    have prev := previous.follow (ih.on (fun x => (split x).1))
    have packet := fresh.append prev
    have step := packet.follow ((transition c).on (fun x => (lastRequest (split x).1,(split x).2)))
    convert step using 1
    funext x
    rcases x with ⟨xs,h⟩
    cases xs
    rfl

theorem run (c : Configuration) (n : ℕ) : Computes (fun x : Input c n => x.val.bytes)
    (fun x => (accepted (lastRequest x)).val.nextBytes) :=
  (driver_fields c n).follow ((proof_from_fields c).on lastRequest)

def selectBytes (n : ℕ) (xs : List UInt8) := List.replicate n 1 ++ 0 :: xs

open BytePipeline in
theorem dispatch (k : ℕ) {α : ℕ → Type} (src dst : (n : ℕ) → α n → List UInt8)
    (each : ∀ n, Computes (src n) (dst n)) :
    Computes (fun x : (i : Fin k) × α i.val => selectBytes x.1.val (src x.1.val x.2))
      (fun x => dst x.1.val x.2) := by
  induction k generalizing α with
  | zero =>
    obtain ⟨m,p,_⟩ := each 0
    exact ⟨m,p,fun x => Fin.elim0 x.1⟩
  | succ k ih =>
    obtain ⟨a,p,first⟩ := each 0
    obtain ⟨b,q,rest⟩ := ih (fun n => src (n+1)) (fun n => dst (n+1)) (fun n => each (n+1))
    let := a.kDec
    let := a.kFin
    let := a.lFin
    let := a.vFin
    let := b.kDec
    let := b.kFin
    let := b.lFin
    let := b.vFin
    refine ⟨⟨ByteChoice.program a.program b.program⟩,p+q+2,?_⟩
    rintro ⟨i,x⟩
    induction i using Fin.cases with
    | zero =>
      let xs := src 0 x
      obtain ⟨r⟩ := ByteChoice.choose_left a.program b.program xs _ _ (first x)
      refine ⟨{r with steps_le_m := r.steps_le_m.trans ?_}⟩
      have mono : p.eval xs.length ≤ p.eval (xs.length+1) := monotone_eval p (Nat.le_succ xs.length)
      simp only [selectBytes,Fin.val_zero,List.replicate_zero,List.nil_append,List.length_cons,
        Polynomial.eval_add,Polynomial.eval_ofNat]
      change p.eval xs.length + 2 ≤ p.eval (xs.length+1) + q.eval (xs.length+1) + 2
      omega
    | succ j =>
      let xs := selectBytes j.val (src (j.val+1) x)
      obtain ⟨r⟩ := ByteChoice.choose_right a.program b.program xs _ _ (rest ⟨j,x⟩)
      refine ⟨{r with steps_le_m := r.steps_le_m.trans ?_}⟩
      have mono : q.eval xs.length ≤ q.eval (xs.length+1) := monotone_eval q (Nat.le_succ xs.length)
      change q.eval xs.length + 2 ≤ (p+q+2).eval (xs.length+1)
      simp only [Polynomial.eval_add,Polynomial.eval_ofNat]
      omega

abbrev Session (c : Configuration) := (i : Fin 64) × Input c i.val

theorem registered_driver (c : Configuration) :
    Computes (fun x : Session c => selectBytes x.1.val x.2.val.bytes)
      (fun x => (accepted (lastRequest x.2)).val.nextBytes) :=
  dispatch 64 (fun _ x => x.val.bytes) (fun _ x => (accepted (lastRequest x)).val.nextBytes) (run c)

def extend {c : Configuration} {n} (x : Input c n) (ws : List (Advice c))
    (cap : x.val.args.i + ws.length < 64) (valid : ValidAdvice x.val.args ws) : Input c (n + ws.length) := by
  cases ws with
  | nil => exact x
  | cons w ws =>
    have h := valid.1
    simp only [List.length_cons] at cap
    let next : Input c (n+1) := ⟨.step x.val w,x.property,by omega,h⟩
    have rest := extend next ws (by change x.val.args.i + 1 + ws.length < 64; omega) valid.2
    exact (by simp only [List.length_cons]; omega : n+1+ws.length = n+(w::ws).length) ▸ rest

theorem extend_spec {c : Configuration} {n} (x : Input c n) (ws : List (Advice c))
    (cap : x.val.args.i + ws.length < 64) (valid : ValidAdvice x.val.args ws) :
    (extend x ws cap valid).val.bytes =
      ws.foldl (fun bs w => FoldProverInput.source (bits (fieldWords w)) bs) x.val.bytes ∧
    (extend x ws cap valid).val.args = ws.foldl advance x.val.args := by
  have transport {i j : ℕ} (h : i = j) (y : Input c i) :
      ((h ▸ y : Input c j).val.bytes,(h ▸ y : Input c j).val.args) = (y.val.bytes,y.val.args) := by
    cases h
    rfl
  induction ws generalizing n with
  | nil => exact ⟨rfl,rfl⟩
  | cons w ws ih =>
    rw [extend]
    rw [← Prod.mk.injEq, transport]
    exact Prod.ext (ih _ _ _).1 (ih _ _ _).2

def session {c : Configuration} (r : Request c) (ws : List (Advice c)) (cap : r.val.i + ws.length < 64)
    (valid : ValidAdvice r.val ws) : Session c :=
  ⟨⟨0+ws.length,by omega⟩,extend (⟨.start r,trivial⟩ : Input c 0) ws cap valid⟩

def inputBytes {c : Configuration} (x : Session c) := selectBytes x.1.val x.2.val.bytes

def outputBytes {c : Configuration} (x : Session c) := (accepted (lastRequest x.2)).val.nextBytes

attribute [local instance] Circuit.fact_nonSquare_v1

def AcceptedOutput (c : Configuration) (u : UpdateArgs c.lane) (bs : List UInt8) : Prop :=
  ∃ proof, ClearProofCodec.tagged c.lane (by decide) bs = some (some proof) ∧
    c.lane.verify (u.i+1) u.z0 (c.lane.F u.zi u.advice) (some proof) = .ok ()

theorem accepted_output {c : Configuration} (x : Session c) : AcceptedOutput c x.2.val.args (outputBytes x) := by
  let r := lastRequest x.2
  let u := r.val
  let proof := c.lane.extendPrefix (v1LaneLayout c.h8 c.seed c.block c.spans) u.i u.z0 u.zi u.prior u.advice
  have verifies : c.lane.verify (u.i+1) u.z0 (c.lane.F u.zi u.advice) proof = .ok () :=
    v1Prefix_accepts c.h8 c.seed c.block c.spans c.fits c.span _ r.property.2.1 _ _ _ r.property.2.2.1 _ r.property.2.2.2
  have decoded := (ClearProofCodec.update c (outputBytes x) proof).mpr rfl
  cases h : proof with
  | none => rw [h] at verifies; simp [LaneIVC.verify] at verifies
  | some p => exact ⟨p,h ▸ decoded,h ▸ verifies⟩

structure Batch (c : Configuration) where
  initial : Request c
  advice : List (Advice c)
  cap : initial.val.i + advice.length < 64
  valid : ValidAdvice initial.val advice

def Batch.bytes {c : Configuration} (b : Batch c) :=
  selectBytes b.advice.length (b.advice.foldl (fun bs w => FoldProverInput.source (bits (fieldWords w)) bs)
    (accepted b.initial).val.inputBytes)

def Batch.last {c : Configuration} (b : Batch c) := b.advice.foldl advance b.initial.val

theorem verified_driver (c : Configuration) :
    Computes Batch.bytes (fun b : Batch c => Update.nextBytes ⟨c,b.last⟩) ∧
      ∀ b : Batch c, AcceptedOutput c b.last (Update.nextBytes ⟨c,b.last⟩) := by
  let encode (b : Batch c) := session b.initial b.advice b.cap b.valid
  have spec (b : Batch c) := extend_spec (⟨.start b.initial,trivial⟩ : Input c 0) b.advice b.cap b.valid
  have src (b : Batch c) : inputBytes (encode b) = b.bytes := by
    change selectBytes (0+b.advice.length) _ = selectBytes b.advice.length _
    rw [Nat.zero_add]
    exact congrArg (selectBytes b.advice.length) (spec b).1
  have args (b : Batch c) : (encode b).2.val.args = b.last := (spec b).2
  have out (b : Batch c) : outputBytes (encode b) = Update.nextBytes ⟨c,b.last⟩ :=
    congrArg (fun u => Update.nextBytes ⟨c,u⟩) (args b)
  have driver : Computes (@inputBytes c) outputBytes := registered_driver c
  exact ⟨by simpa only [src,out] using driver.on encode,fun b => by
    simpa only [args,out] using accepted_output (encode b)⟩

end ProtogaLattice.Exec.IVC.LaneCost.RegisteredUpdateDriver
