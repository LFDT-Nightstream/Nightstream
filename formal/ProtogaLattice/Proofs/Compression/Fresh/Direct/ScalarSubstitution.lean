import ProtogaLattice.Implementation.Compression.Transcript.Prefix
import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarRounds

/-! # Replacing the quadratic prover in a registered kind-17 file -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC

open Circuit Lane Lane.CompressedArgument Lane.CompressedTranscript Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

namespace Lane.DirectFile.Scalar

open TableRounds
attribute [local irreducible] draw absorbS TExpr.firstMsg

/-- A scalar prover sees the two product tables and only the challenges before its round. -/
abbrev Kernel (n : ℕ) := (Fin 2 → ℕ → E) → SumcheckProverC E n

variable {n : ℕ}

def Correct (kernel : Kernel n) : Prop :=
  ∀ T i past, (kernel T).toSpec i past = combRound n T productComb (List.ofFn past)

def table (n : ℕ) : Kernel n :=
  fun T => TExpr.prover (columns n T) TableRounds.product

theorem table_correct (n : ℕ) : Correct (table n) :=
  fun T i past => TableRounds.online T TableRounds.product i past

private def bindFirst (p : SumcheckProverC E (n+1)) (r : E) : SumcheckProverC E n :=
  fun i past => p i.succ (Fin.cons r past)

/-- Draw each challenge only after absorbing the reconstructed message. -/
def driveBy : {n : ℕ} → SumcheckProverC E n → Sponge → E → Output n
  | 0, _, s, v => ⟨Fin.elim0,Fin.elim0,s,v⟩
  | _+1, p, s, v =>
    let m := compress 2 (p 0 Fin.elim0)
    let (r,t) := draw (absorbS s ((full v m).flatMap eElems))
    let z := driveBy (bindFirst p r) t (advance v m r)
    ⟨Fin.cons m z.wire,Fin.cons r z.point,z.state,z.value⟩

theorem driveBy_eq (p : SumcheckProverC E n) (cols : Vector (Vector E (2^n)) 2)
    (same : ∀ i past, p.toSpec i past = (TExpr.prover cols TableRounds.product).toSpec i past)
    (s : Sponge) (v : E) : driveBy p s v = drive n cols s v := by
  induction n generalizing s v with
  | zero => rfl
  | succ n ih =>
    have poly : (p 0 Fin.elim0).toPoly = (TExpr.firstMsg cols TableRounds.product).toPoly :=
      same 0 Fin.elim0
    have first : compress 2 (p 0 Fin.elim0) = compress 2 (TExpr.firstMsg cols TableRounds.product) := by
      funext j
      simp only [compress, ← UPoly.coeff_toPoly, poly]
    have rest (r : E) (t : Sponge) (y : E) :
        driveBy (bindFirst p r) t y = drive n (cols.map (foldVec r)) t y := by
      refine ih _ _ ?_ _ _
      intro i past
      have h := same i.succ (Fin.cons r past)
      change _ = (TExpr.prover (cols.map (foldVec ((Fin.cons r past : Fin (i.val+1) → E) 0)))
        TableRounds.product).toSpec i (Fin.tail (α := fun _ => E) (Fin.cons r past)) at h
      rw [Fin.cons_zero, Fin.tail_cons] at h
      exact h
    rw [driveBy, drive]
    simp only [first, rest]

theorem driveBy_correct (kernel : Kernel n) (ok : Correct kernel)
    (T : Fin 2 → ℕ → E) (s : Sponge) (v : E) :
    driveBy (kernel T) s v = drive n (columns n T) s v :=
  driveBy_eq _ _ (fun i past => (ok T i past).trans ((table_correct n) T i past).symm) s v

variable {k : ℕ}

def runBy (kernel : Kernel n) (W : ℕ → E) (G : Fin k → Fin 5 → ℕ → E)
    (named : Fin k → Chunk 5) (s : Sponge) (omega mu : E) : Output n :=
  let T := Fin.cases W (fun _ : Fin 1 => fun x =>
    evaluate (List.ofFn fun c => evaluate (List.ofFn fun e => G c e x) omega) mu)
  driveBy (kernel T) s (evaluate (((List.ofFn named).map List.ofFn).map (evaluate · omega)) mu)

theorem runBy_eq (kernel : Kernel n) (ok : Correct kernel) (W : ℕ → E)
    (G : Fin k → Fin 5 → ℕ → E) (named : Fin k → Chunk 5) (s : Sponge) (omega mu : E) :
    runBy kernel W G named s omega mu = run n W G named s omega mu := by
  unfold runBy run
  rw [driveBy_correct kernel ok]

end Lane.DirectFile.Scalar

namespace Lane.DirectFile.Fresh

attribute [local irreducible] draw absorbS restore evaluate

variable {n : ℕ}

/-- Only prefixes short enough to request another round affect the output. -/
def Agrees (a b : Send n) : Prop :=
  ∀ α γ β point, point.length < n → a α γ β point = b α γ β point

abbrev Online (n : ℕ) :=
  (Fin n → E) → E → E → (i : Fin n) → (Fin i.val → E) → Vector E 7

/-- Adapt a typed prefix prover to the transcript. The zero fallback is unreachable
within the registered number of rounds. -/
def fromPrefix (p : Online n) : Send n := fun α γ β point =>
  if h : point.length < n then (p α γ β ⟨point.length,h⟩ point.get).get else fun _ => 0

theorem fromPrefix_agrees (p : Online n) (send : Send n)
    (same : ∀ α γ β i past, (p α γ β i past).get = send α γ β (List.ofFn past)) :
    Agrees (fromPrefix p) send := by
  intro α γ β point short
  rw [fromPrefix, dite_eq_left short, same, List.ofFn_get]

theorem produce_congr {a b : Send n} (same : Agrees a b) (α : Fin n → E)
    (γ β : E) (s : Sponge) (rho : Array E) (value : E) (xs : List E)
    (size : rho.size + xs.length = n) :
    produce (a α γ β) s rho value xs = produce (b α γ β) s rho value xs := by
  induction xs generalizing s rho value with
  | nil => rfl
  | cons x xs ih =>
    have short : rho.toList.length < n := by
      rw [Array.length_toList]
      rw [List.length_cons] at size
      omega
    have next (t : Sponge) (r v : E) :
        produce (a α γ β) t (rho.push r) v xs = produce (b α γ β) t (rho.push r) v xs :=
      ih t _ v (by rw [Array.size_push]; rw [List.length_cons] at size; omega)
    simp only [produce,same α γ β _ short,next]

theorem batches_congr {ι : Type} {width : ι → ℕ} {a b : ∀ i, Send (width i)}
    (same : ∀ i, Agrees (a i) (b i)) (s : Sponge) (groups : List ι) :
    batches a s groups = batches b s groups := by
  induction groups generalizing s with
  | nil => rfl
  | cons i is ih =>
    have eq (α : Fin (width i) → E) (γ β : E) (t : Sponge) :=
      produce_congr (same i) α γ β t #[] 0 (List.ofFn α) (by simp)
    simp only [batches,eq,ih]

end Lane.DirectFile.Fresh

namespace DirectFresh.Joint.Registered

open DirectFile.Fresh DirectFile.Scalar

variable {budget : ℕ} (r : Registered budget) (W : ℕ → ZMod Params.v1Modulus)
  {bytes : ℕ} {valid : Bytes → Bool} (f : DirectFile.File r.k (r.fileProfile bytes) valid)
  (fits : r.profile.wVars < Params.v1Modulus)

noncomputable def scalarWith (sender : r.Sender) (kernel : Kernel r.profile.wVars) :=
  let z := r.generatedBy f sender
  let u := initial (r.namedAt W z.batches) z.state
  runBy kernel (RegisteredLanes.embedTable W) (r.weightsAt z.batches)
    (r.namedAt W z.batches) u.2.2 u.1 u.2.1

noncomputable def fileWith (sender : r.Sender) (kernel : Kernel r.profile.wVars) :
    DirectFile.File r.k (r.fileProfile bytes) valid :=
  let z := r.scalarWith W f sender kernel
  {r.freshBy W f sender with
    main := ⟨⟨_,fits⟩,z.wire⟩
    witnessValue := mle (List.ofFn z.point) (RegisteredLanes.embedTable W)}

theorem fileWith_eq_fileBy (sender : r.Sender) (kernel : Kernel r.profile.wVars)
    (ok : DirectFile.Scalar.Correct kernel) :
    r.fileWith W f fits sender kernel = r.fileBy W f fits sender := by
  unfold fileWith scalarWith fileBy scalarBy
  simp only [runBy_eq kernel ok]

theorem fileBy_congr {a b : r.Sender} (same : ∀ g, Agrees (a g) (b g)) :
    r.fileBy W f fits a = r.fileBy W f fits b := by
  have eq : r.generatedBy f a = r.generatedBy f b :=
    batches_congr (width := r.split.n) same _ _
  have wire : r.freshBy W f a = r.freshBy W f b := by
    unfold freshBy DirectFile.Fresh.fill
    dsimp only
    simp only [batches_congr (width := r.split.n) same]
    congr 2
    exact congrArg (fun z : DirectFile.Fresh.Output => z.wire.toArray) eq
  unfold fileBy scalarBy
  rw [eq,wire]

theorem fileWith_eq (sender : r.Sender) (kernel : Kernel r.profile.wVars)
    (fresh : ∀ g, Agrees (sender g) (r.send (fun i => r.columns i W) g))
    (ok : DirectFile.Scalar.Correct kernel) :
    r.fileWith W f fits sender kernel = r.withScalar W f fits :=
  (r.fileWith_eq_fileBy W f fits sender kernel ok).trans (r.fileBy_congr W f fits fresh)

theorem replay_fileWith (sender : r.Sender) (kernel : Kernel r.profile.wVars)
    (fresh : ∀ g, Agrees (sender g) (r.send (fun i => r.columns i W) g))
    (ok : DirectFile.Scalar.Correct kernel)
    (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars) :
    let sent := r.fileWith W f fits sender kernel
    ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
        r.batch.registry.statements sent = some d ∧
      d.fresh = List.ofFn (r.record out) ∧
      (∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named) ∧
      d.rho = List.ofFn (r.scalarWith W f sender kernel).point ∧
      sent.witnessValue = mle d.rho (RegisteredLanes.embedTable W) ∧
      d.mainValue = sent.witnessValue *
        mle d.rho (combinedG (scalarWeights r.batches r.split.group r.weights out) d.omega d.mu) := by
  have same : r.scalarWith W f sender kernel = r.scalar W f := by
    unfold scalarWith scalar scalarBy generatedBy
    simp only [batches_congr (width := r.split.n) fresh,runBy_eq kernel ok]
  rw [r.fileWith_eq W f fits sender kernel fresh ok,same]
  exact r.replay_scalar W f fits clear

end DirectFresh.Joint.Registered

end ProtogaLattice.Exec.IVC
