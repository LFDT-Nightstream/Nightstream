import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Proofs.Compression.Argument.HintRounds
import ProtogaLattice.Proofs.Compression.Fresh.Direct.JointTranscript

/-! # The quadratic scalar sum-check following the kind-17 fresh batches -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC

open Circuit Lane Lane.CompressedArgument Lane.CompressedTranscript Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

namespace Lane.DirectFile.Scalar

open Fresh TableRounds
attribute [local irreducible] draw absorbS TExpr.firstMsg

structure Output (n : ℕ) where
  wire : Fin n → Chunk 2
  point : Fin n → E
  state : Sponge
  value : E

def full (v : E) (m : Chunk 2) := [m 0,v - (m 0 + m 0) - m 1,m 1]

def drive : (n : ℕ) → Vector (Vector E (2^n)) 2 → Sponge → E → Output n
  | 0, _, s, v => ⟨Fin.elim0,Fin.elim0,s,v⟩
  | n+1, cols, s, v =>
    let m := compress 2 (TExpr.firstMsg cols TableRounds.product)
    let (r,t) := draw (absorbS s ((full v m).flatMap eElems))
    let z := drive n (cols.map (foldVec r)) t (advance v m r)
    ⟨Fin.cons m z.wire,Fin.cons r z.point,z.state,z.value⟩

theorem step (v : E) (m : Chunk 2) (s : Sponge) (acc : Array E) :
    let rt := draw (absorbS s ((full v m).flatMap eElems))
    quadratic m (s,v,acc) = some (.yield (rt.2,advance v m rt.1,acc.push rt.1)) := by
  have halves : evaluate (full v m) 0 + evaluate (full v m) 1 = v := by
    simp [evaluate,full]
    ring
  have val (x : E) : advance v m x = evaluate (full v m) x := by
    simp [advance, roundPoly, List.ofFn_succ, UPoly.eval, evaluate, full]
  unfold full at halves
  simp only [quadratic,DirectFile.round,guard,halves,ite_true,pure_bind,val]
  rfl

def Good {n : ℕ} (T : Fin 2 → ℕ → E) (s : Sponge) (acc : Array E) (v : E) (z : Output n) : Prop :=
    forIn (List.ofFn z.wire) (s,v,acc) quadratic =
      some (z.state,z.value,acc ++ (List.ofFn z.point).toArray) ∧
    z.value = mle (List.ofFn z.point) (T 0) * mle (List.ofFn z.point) (T 1)

theorem next {n : ℕ} (T : Fin 2 → ℕ → E) (s t : Sponge) (acc : Array E)
    (v y r : E) (m : Chunk 2) (z : Output n)
    (first : quadratic m (s,v,acc) = some (.yield (t,y,acc.push r)))
    (rest : Good (fun j => bindLow r (T j)) t (acc.push r) y z) :
    Good T s acc v (n := n+1) ⟨Fin.cons m z.wire,Fin.cons r z.point,z.state,z.value⟩ := by
  simp only [Good,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ]
  rw [List.toArray_cons, ← Array.append_assoc, ← Array.push_eq_append, List.forIn_cons, first]
  simp only [← Option.pure_def, pure_bind, mle, fold]
  exact rest

theorem drive_ok (n : ℕ) (T : Fin 2 → ℕ → E) (s : Sponge) (acc : Array E) :
    let v := cubeSum n fun i => T 0 i * T 1 i
    Good T s acc v (drive n (columns n T) s v) := by
  induction n generalizing T s acc with
  | zero => simp [Good, drive, cubeSum, mle, fold]
  | succ n ih =>
    let v := cubeSum (n+1) fun i => T 0 i * T 1 i
    let p := TExpr.firstMsg (columns (n+1) T) TableRounds.product
    let m := compress 2 p
    let rt := draw (absorbS s ((full v m).flatMap eElems))
    let U := fun j => bindLow rt.1 (T j)
    have eq : p.toPoly = combRound (n+1) T productComb [] := first_eq n T TableRounds.product
    have truth := combRound_truth (n+1) 2 T productComb productComb_degree
    have value : advance v m rt.1 = cubeSum n fun i => U 0 i * U 1 i := by
      rw [advance_eq p _ _ (by decide) (by rw [eq]; exact truth.degree [] (by simp))
        (by rw [eq, show v = _ from (product_truth_nil (n+1) T).symm]; exact truth.halves [] (by simp)), eq,
        truth.binds _ _ (by simp), ← product_truth_nil]
      simp [combTruth,U,fold]
    intro v₀
    unfold v₀
    rw [drive]
    simp only [bind_columns]
    apply next T s rt.2 acc v (advance v m rt.1) rt.1 m _ (step v m s acc)
    rw [value]
    exact ih U rt.2 (acc.push rt.1)

theorem claim_eq {k : ℕ} (named : Fin k → Chunk 5) (omega mu : E) :
    evaluate (((List.ofFn named).map List.ofFn).map (evaluate · omega)) mu =
      DirectFresh.combinedClaim named omega mu := by
  have eval {n : ℕ} (c : Chunk n) (x : E) :
      evaluate (List.ofFn c) x = ∑ i, c i * x ^ i.val :=
    (roundValue_eq c x).trans (coeffPoly_eval _ _)
  simp only [List.map_ofFn, Function.comp_def, eval, DirectFresh.combinedClaim]

variable {k : ℕ} (n : ℕ) (W : ℕ → E) (G : Fin k → Fin 5 → ℕ → E)
  (named : Fin k → Chunk 5) (s : Sponge)

def initial :=
  let o := draw (claimsState s ((List.ofFn named).map List.ofFn))
  let m := draw o.2
  (o.1,m.1,m.2)

def run (omega mu : E) : Output n :=
  drive n (columns n (Fin.cases W (fun _ : Fin 1 => fun x =>
    evaluate (List.ofFn fun c => evaluate (List.ofFn fun e => G c e x) omega) mu))) s
    (evaluate (((List.ofFn named).map List.ofFn).map (evaluate · omega)) mu)

theorem run_ok (omega mu : E)
    (honest : ∀ c e, named c e = cubeSum n fun x => W x * G c e x) :
    let v := evaluate (((List.ofFn named).map List.ofFn).map (evaluate · omega)) mu
    let z := run n W G named s omega mu
    forIn (List.ofFn z.wire) (s,v,#[]) quadratic =
      some (z.state,z.value,(List.ofFn z.point).toArray) ∧
    z.value = mle (List.ofFn z.point) W * mle (List.ofFn z.point) (DirectFresh.combinedG G omega mu) := by
  let T : Fin 2 → ℕ → E := Fin.cases W (fun _ => DirectFresh.combinedG G omega mu)
  have weights : (fun x => evaluate (List.ofFn fun c => evaluate (List.ofFn fun e => G c e x) omega) mu) =
      DirectFresh.combinedG G omega mu := by
    funext x
    have h := claim_eq (fun c e => G c e x) omega mu
    simp only [List.map_ofFn,Function.comp_def] at h
    exact h
  have start : evaluate (((List.ofFn named).map List.ofFn).map (evaluate · omega)) mu =
      cubeSum n fun x => T 0 x * T 1 x := by
    rw [claim_eq]
    change _ = cubeSum n fun x => W x * DirectFresh.combinedG G omega mu x
    rw [DirectFresh.cubeSum_linear_comb]
    simp only [DirectFresh.combinedClaim,honest]
  have h := drive_ok n T s #[]
  simp only [Good,Array.empty_append] at h
  dsimp only [run]
  rw [weights,start]
  exact h

end Lane.DirectFile.Scalar

namespace DirectFresh.Joint.Registered

open DirectFile.Fresh DirectFile.Scalar
variable {budget : ℕ} (r : Registered budget) (W : ℕ → ZMod Params.v1Modulus)
  {bytes : ℕ} {valid : Bytes → Bool} (f : DirectFile.File r.k (r.fileProfile bytes) valid)

noncomputable def weightsAt (bs : List DirectFile.Batch) (c : Fin r.k) (e : Fin 5) (x : ℕ) :=
  let point := (bs[(r.split.group c).val]?.map DirectFile.Batch.rho).getD []
  mle point fun i => r.weights c e i x

noncomputable def scalarBy (sender : r.Sender) : DirectFile.Scalar.Output r.profile.wVars :=
  let z := r.generatedBy f sender
  let u := initial (r.namedAt W z.batches) z.state
  DirectFile.Scalar.run r.profile.wVars (RegisteredLanes.embedTable W) (r.weightsAt z.batches)
    (r.namedAt W z.batches) u.2.2 u.1 u.2.1

noncomputable def scalar : DirectFile.Scalar.Output r.profile.wVars :=
  r.scalarBy W f (r.send (fun i => r.columns i W))

variable (fits : r.profile.wVars < Params.v1Modulus)

noncomputable def fileBy (sender : r.Sender) : DirectFile.File r.k (r.fileProfile bytes) valid :=
  let z := r.scalarBy W f sender
  {r.freshBy W f sender with
    main := ⟨⟨_,fits⟩,z.wire⟩
    witnessValue := mle (List.ofFn z.point) (RegisteredLanes.embedTable W)}

noncomputable def withScalar : DirectFile.File r.k (r.fileProfile bytes) valid :=
  r.fileBy W f fits (r.send (fun i => r.columns i W))

theorem weightsAt_eq (out : BatchResults r.batches) :
    r.weightsAt (List.ofFn (r.record out)) = scalarWeights r.batches r.split.group r.weights out := by
  funext c e x
  unfold weightsAt
  rw [List.getElem?_eq_getElem (by simp),List.getElem_ofFn]
  rfl

theorem read_scalar (pos : 0 < r.k) (size : f.witnessCommitment.val.1.val = bytes) :
    let sent := r.withScalar W f fits
    DirectFile.read (r.fileProfile bytes) valid r.batch.registry.statements
      (DirectFile.header ++ (DirectFile.codec r.k (r.fileProfile bytes) valid).encode sent) = some sent :=
  (DirectFile.canonical _ _ _ _ _).mpr ⟨rfl,⟨pos,r.one⟩,rfl,size⟩

set_option maxHeartbeats 600000 in
/-- The fresh and quadratic messages share one transcript and one packed witness.
The commitment and opening are supplied by the caller. -/
theorem replay_scalar (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars) :
    let sent := r.withScalar W f fits
    ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
        r.batch.registry.statements sent = some d ∧
      d.fresh = List.ofFn (r.record out) ∧
      (∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named) ∧
      d.rho = List.ofFn (r.scalar W f).point ∧
      sent.witnessValue = mle d.rho (RegisteredLanes.embedTable W) ∧
      d.mainValue = sent.witnessValue *
        mle d.rho (combinedG (scalarWeights r.batches r.split.group r.weights out) d.omega d.mu) := by
  intro sent
  let z := r.generated W f
  let named := r.namedAt W z.batches
  let u := initial named z.state
  let main := r.scalar W f
  let final := (main.state,main.value,(List.ofFn main.point).toArray)
  have scalarOK := run_ok r.profile.wVars (RegisteredLanes.embedTable W) (r.weightsAt z.batches)
    named u.2.2 u.1 u.2.1 (fun _ _ => rfl)
  have wire : List.ofFn sent.fresh = z.wire := (r.fresh_fields W f).2.1
  obtain ⟨d,pass,bs,ok,omega,mu,point,value⟩ := replay_main (width := r.split.n)
    (r.send (fun i => r.columns i W)) (r.endValue W) (r.send_correct W clear)
    (List.finRange r.groups) (r.fileProfile_rounds bytes) r.batch.key r.runInputs sent final
    wire scalarOK.1
  obtain ⟨out,ordered,correct⟩ := r.results W ok
  have eq : z.batches = List.ofFn (r.record out) := bs.symm.trans ordered
  change d.omega = u.1 at omega
  change d.mu = u.2.1 at mu
  change d.rho = List.ofFn main.point at point
  change d.mainValue = main.value at value
  refine ⟨d,out,pass,ordered,?_,point,by rw [point]; rfl,?_⟩
  · intro g
    change _ = terminal _ _ (r.namedAt W z.batches)
    rw [eq, r.terminal_eq W out g (correct g).1]
    exact (correct g).2
  · rw [value,point,omega,mu, ← r.weightsAt_eq out, ← eq]
    exact scalarOK.2

end DirectFresh.Joint.Registered
end ProtogaLattice.Exec.IVC
