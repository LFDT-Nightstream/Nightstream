import ProtogaLattice.Proofs.Compression.Transcript.SendFile
import ProtogaLattice.Proofs.Folding.Steps

/-! # One pass from kind-15 sum-check states to challenges and wire coefficients -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online

open CompressedArgument Circuit
open DirectFile (Sponge draw)
open DirectFile.Fresh (coordinates)
attribute [local instance] fact_nonSquare_v1

abbrev Output (w n : ℕ) := (Fin n → E) × Sponge × (Fin n → Chunk w)

variable {k n w : ℕ} {e : TExpr E k} {State : ℕ → Type}

def collect (w : ℕ) (p : SumcheckProverC E n) (s : Sponge) : Output w n :=
  let (xs,t) := drive w p s
  (xs,t,wire w p xs)

def advance (w : ℕ) (a : TExpr.Steps e State) : {n : ℕ} → State n → Sponge → Output w n
  | 0, _, s => (Fin.elim0, s, Fin.elim0)
  | _+1, st, s =>
    let p := a.message st
    let m : Chunk w := fun j => p.coeff j.val
    let (x,t) := draw (absorbS s (chunkWords m))
    let (xs,u,ms) := advance w a (a.bind x st) t
    (Fin.cons x xs, u, Fin.cons m ms)

theorem advance_eq (w : ℕ) (a : TExpr.Steps e State) (st : State n) (s : Sponge) :
    advance w a st s = collect w (a.prover st) s := by
  induction n generalizing s with
  | zero =>
    simp only [advance, collect, drive, Prod.mk.injEq, true_and]
    exact Subsingleton.elim _ _
  | succ n ih =>
    have next (x : E) : rest (a.prover st) x = a.prover (a.bind x st) := by
      funext i past
      change a.prover (a.bind ((Fin.cons x past : Fin (i.val+1) → E) 0) st) i
        (Fin.tail (α := fun _ => E) (Fin.cons x past)) = _
      rw [Fin.cons_zero,Fin.tail_cons]
    have rows {d : ℕ} (t : State d) (xs : Fin d → E) :
        wire w (a.prover t) xs = fun i j => ((a.batch t xs).get i).coeff j.val := by
      rw [a.batch_eq]; rfl
    rw [advance]
    simp only [ih]
    unfold collect
    rw [drive]
    simp only [next]
    simp only [rows, TExpr.Steps.batch_succ, Fin.cons_zero, Fin.tail_cons, Prod.mk.injEq]
    refine ⟨rfl,rfl,?_⟩
    funext i j
    cases i using Fin.cases <;> simp only [Fin.cons_zero,Fin.cons_succ]; rfl

/-- A caller may replace the entire duplex loop provided the path, final
sponge and wire are identical for every initial sponge. -/
structure Pass (w : ℕ) (p : SumcheckProverC E n) where
  run : Sponge → Output w n
  agree : ∀ s, run s = collect w p s

def Pass.ofSteps (w : ℕ) (a : TExpr.Steps e State) (st : State n) {t : TExpr.Columns E k n}
    (ok : a.represents st t) : Pass w (TExpr.prover t e) where
  run := advance w a st
  agree s := by
    rw [advance_eq]
    change collect w (a.replace st ok).run s = _
    simp only [collect,drive_eq,wire_eq]

def Pass.tables (w : ℕ) (t : TExpr.Columns E k n) (e : TExpr E k)
    (L : TExpr.Line e := .standard e) : Pass w (TExpr.prover t e) :=
  ofSteps w L.steps t rfl

namespace Prover

variable {c s m l : ℕ} (p : Prover k c s m l)

structure Plan where
  perRun : ∀ i α γ, Pass 9 (p.perRun i α γ)
  main : ∀ f w, Pass 4 (p.main f w)
  key : ∀ f w xs, Pass 3 (p.key f w xs)

def sendFresh : {j : ℕ} → {f : Fin j → Fresh} → (∀ i α γ, Pass 9 (f i α γ)) → Sponge →
    (Fin j → FreshDraws) × Sponge × (Fin j → Fin 25 → Chunk 9)
  | 0, _, _, t => (Fin.elim0,t,Fin.elim0)
  | _+1, _, a, t =>
    let (α,t) := coordinates t 25
    let (γ,t) := draw t
    let (ρ,t,r) := (a 0 α γ).run t
    let (fs,t,rs) := sendFresh (fun i => a i.succ) t
    (Fin.cons ⟨α,γ,ρ⟩ fs,t,Fin.cons r rs)

theorem sendFresh_eq {f : Fin k → Fresh} (a : ∀ i α γ, Pass 9 (f i α γ)) (t : Sponge) :
    sendFresh a t = ((fresh f t).1,(fresh f t).2,fun i => freshWire (f i) ((fresh f t).1 i)) := by
  induction k generalizing t with
  | zero =>
    simp only [sendFresh,fresh,Prod.mk.injEq,true_and]
    exact Subsingleton.elim _ _
  | succ n ih =>
    rw [sendFresh,fresh]
    simp only [Pass.agree,collect,ih,one,Prod.mk.injEq]
    simp only [true_and]
    funext i
    cases i using Fin.cases <;> simp only [Fin.cons_zero,Fin.cons_succ,freshWire]

variable {steps : Fin k → ℕ} {valid : Bytes → Bool}
  (q : Prover k (claimCount steps) s m l) (a : q.Plan)
  (b : Blobs valid) (hm : m < Params.v1Modulus) (hl : l < Params.v1Modulus)

def produce (t : Sponge) : Draws k (claimCount steps) s m l × Argument steps valid :=
  let (f,t,fr) := sendFresh a.perRun t
  let named := q.named f
  let (w,t) := weigh (claimCount steps) s b (runFrom t (names named)).2
  let (ρ,t,main) := (a.main f w).run t
  let v := q.values f w ρ
  let (col,t) := column t v
  let (ζ,t,key) := (a.key f w ρ).run t
  let kv := q.keyValue w ζ
  let (last,_) := session t kv
  (⟨f,w.tau,w.omega,w.delta,w.mu,w.psi,w.xi,w.lam,w.beta,ρ,col,ζ,last⟩,
   ⟨fr,named,b.witness,b.inverse w.tau,⟨⟨m,hm⟩,main⟩,v.witness,v.inverses,
    v.keyPart,⟨⟨l,hl⟩,key⟩,kv,b.opening last⟩)

theorem produce_eq (t : Sponge) :
    q.produce a b hm hl t = (q.draws b t, q.argument b hm hl (q.draws b t)) := by
  simp only [produce,sendFresh_eq,Pass.agree,collect,draws,argument,weights]

def sendOnce (key : Bytes) (runs : Fin k → List Word) :=
  (q.produce a b hm hl (start steps b hm hl s key runs)).2

theorem sendOnce_eq (key : Bytes) (runs : Fin k → List Word) :
    q.sendOnce a b hm hl key runs = q.send b hm hl key runs := by
  rw [sendOnce,produce_eq]
  rfl

variable (st : Fin k → CompressedPrefix.Statement) (parts : Fin k → CompressedPrefix.Part)
  (pp : Fin k → CompressedPrefix.State)
  (r : Prover k (claimCount (CompressedPrefix.Statement.steps ∘ st)) s m l) (plan : r.Plan)

def encodeOnce (blobs : Blobs (fun _ => true)) (key : Key) : Bytes :=
  CompressedPrefix.header ++ CompressedPrefix.bytes k (CompressedPrefix.Statement.steps ∘ st) parts ++
    (argumentCodec _ (fun _ => true)).encode (r.sendOnce plan blobs hm hl key.bytes (words st parts pp))

theorem encodeOnce_eq (blobs : Blobs (fun _ => true)) (key : Key) :
    encodeOnce hm hl st parts pp r plan blobs key = encode blobs hm hl key st parts pp r := by
  rw [encodeOnce,sendOnce_eq]
  rfl

end Prover
end ProtogaLattice.Exec.IVC.Lane.CompressedTranscript.Online
