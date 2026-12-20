import W24Factored
import ProtogaLattice.Implementation.Compression.Transcript.Ops
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec
open Exec.Memory (F fieldModulus)
open Exec.IVC.Lane.CompressedTranscript (byteWords key30Bytes Operation)
open DirectBytes (Draws roundCounts)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2
local notation "S" => Duplex.State fieldModulus

def claim {k : ℕ} (named : Fin k → Fin 5 → E) (ω μ : E) : E :=
  (List.ofFn fun c : Fin k =>
    (List.ofFn fun e : Fin 5 => named c e * ω ^ e.val).sum * μ ^ c.val).sum

theorem claim_eq {k : ℕ} (named : Fin k → Fin 5 → E) (ω μ : E) :
    claim named ω μ = IVC.DirectFresh.combinedClaim named ω μ := by
  simp only [claim, List.sum_ofFn, IVC.DirectFresh.combinedClaim]

private def words {n : ℕ} (xs : Fin n → E) := (List.ofFn xs).flatMap Circuit.eElems

private def sample (s : S) : E × S :=
  let (xs, t) := Circuit.squeezeVs s 2
  (Circuit.pairE xs 0, t)

private def rounds {d : ℕ} : {n : ℕ} → (Fin n → E → Factored.Row E d) → E → S → (Fin n → E) × E × S
  | 0, _, v, s => (fun i => i.elim0, v, s)
  | n + 1, row, v, s =>
    let (x, t) := sample (Circuit.absorbS s (words ((row 0 0).coeff v)))
    let rest := rounds (n := n) (fun i => row i.succ) ((row 0 x).advance v) t
    (Fin.cons x rest.1, rest.2)

def replay {d : ℕ} : {n : ℕ} → (Fin n → Fin (d + 1) → E) → S → (Fin n → E) × S
  | 0, _, s => (fun i => i.elim0, s)
  | n + 1, coeff, s =>
    let (x, t) := sample (Circuit.absorbS s (words (coeff 0)))
    let rest := replay (n := n) (fun i => coeff i.succ) t
    (Fin.cons x rest.1, rest.2)

private theorem rounds_scan {d n : ℕ} (row : Fin n → E → Factored.Row E d)
    (fixed : ∀ i x, (row i x).coeff = (row i 0).coeff) (v : E) (s : S) :
    let out := rounds row v s
    let scan := Factored.scan (fun i => row i (out.1 i)) v
    replay scan.1 s = (out.1, out.2.2) ∧ scan.2 = out.2.1 := by
  induction n generalizing v s with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    let draw := sample (Circuit.absorbS s (words ((row 0 0).coeff v)))
    have tail := ih (fun i => row i.succ) (fun i => fixed i.succ)
      ((row 0 draw.1).advance v) draw.2
    simp only [rounds, Factored.scan, Fin.cons_zero, Fin.cons_succ, replay, fixed 0]
    exact ⟨congrArg (fun rest : (Fin n → E) × S =>
      ((Fin.cons draw.1 rest.1 : Fin (n + 1) → E), rest.2)) tail.1, tail.2⟩

def freshRounds {n : ℕ} (α : Fin n → E) (tails : Fin n → Fin 7 → E) (s : S) :=
  rounds (fun i x => Factored.freshRow (α i) x (tails i)) 0 s

theorem freshRounds_scan {n : ℕ} (α : Fin n → E) (tails : Fin n → Fin 7 → E) (s : S) :
    let out := freshRounds α tails s
    let scan := Factored.scan (fun i => Factored.freshRow (α i) (out.1 i) (tails i)) 0
    replay scan.1 s = (out.1, out.2.2) ∧ scan.2 = out.2.1 :=
  rounds_scan (fun i x => Factored.freshRow (α i) x (tails i)) (fun _ _ => rfl) 0 s

def scalarRounds {k : ℕ} (pairs : Fin 24 → Fin 2 → E) (named : Fin k → Fin 5 → E) (ω μ : E) (s : S) :=
  rounds (fun i x => Factored.scalarRow x (pairs i)) (claim named ω μ) s

theorem scalarRounds_scan {k : ℕ} (pairs : Fin 24 → Fin 2 → E) (named : Fin k → Fin 5 → E)
    (ω μ : E) (s : S) :
    let out := scalarRounds pairs named ω μ s
    let scan := Factored.scan (fun i => Factored.scalarRow (out.1 i) (pairs i))
      (IVC.DirectFresh.combinedClaim named ω μ)
    replay scan.1 s = (out.1, out.2.2) ∧ scan.2 = out.2.1 := by
  rw [← claim_eq]
  exact rounds_scan (fun i x => Factored.scalarRow x (pairs i)) (fun _ _ => rfl) _ s

private def startPattern (n : ℕ) : List Op :=
  [Duplex.squeezePattern "compress/alpha" kindE n,
   Duplex.squeezePattern "compress/gamma" kindE 1,
   Duplex.squeezePattern "compress/fresh_beta" kindE 1] ++
  (List.replicate n [Duplex.absorbPattern "compress/fresh_round" 18,
    Duplex.squeezePattern "compress/fresh_rho" kindE 1]).flatten

/-- `compress/transcript.rs::fresh_only::Counts::words` for two degree-eight batches. -/
def tagWords (k : ℕ) (counts : Fin 2 → ℕ) (witness : ByteArray) : List ℕ :=
  [k, witness.size, 2, 24, counts 0, 9, counts 1, 9] ++ List.replicate k 10

theorem tagWords_eq {witness : ByteArray} (h : DirectBytes.CanonicalW witness) :
    tagWords 3 roundCounts witness = [3, 471, 2, 24, 22, 9, 21, 9, 10, 10, 10] := by
  rw [tagWords, h.1]
  decide +kernel

private def initial {k : ℕ} (counts : Fin 2 → ℕ) (runs : Fin k → List F) (witness : ByteArray) : S :=
  let ops : List Operation :=
    [.absorb "compress/key" (byteWords key30Bytes)] ++
    (List.ofFn fun c => Operation.absorb "compress/run" (runs c)) ++
    [.absorb "compress/W" (byteWords witness.data.toList)]
  let pattern := ops.map Operation.pattern ++ startPattern (counts 0) ++ startPattern (counts 1) ++
    List.replicate k (Duplex.absorbPattern "compress/claim" 10) ++
    [Duplex.squeezePattern "compress/omega" kindE 1,
     Duplex.squeezePattern "compress/mu" kindE 1] ++
    (List.replicate 24 [Duplex.absorbPattern "compress/round" 6,
      Duplex.squeezePattern "compress/rho" kindE 1]).flatten ++
    [Duplex.absorbPattern "compress/value" 2, Duplex.squeezePattern "compress/session" kindF 4]
  let tag := Duplex.tag (q := fieldModulus) "ProtogaLattice/v1/compress/fresh/poseidon2"
    (tagWords k counts witness) pattern
  (IVC.Lane.CompressedTranscript.runFrom (Duplex.init tag) ops).2

private structure Batch (n : ℕ) where
  alpha : Fin n → E
  gamma : E
  beta : E
  rho : Fin n → E
  state : S

private def batch {n : ℕ} (s : S) (tails : Fin n → Fin 7 → E) : Batch n :=
  let (xs, s) := Circuit.squeezeVs s (2 * n)
  let α : Fin n → E := fun i => Circuit.pairE xs i.val
  let (γ, s) := sample s
  let (β, s) := sample s
  let (ρ, _, s) := freshRounds α tails s
  ⟨α, γ, β, ρ, s⟩

def replayCreate {k : ℕ} {D : Type} (counts : Fin 2 → ℕ)
    (draws : ((g : Fin 2) → Fin (counts g) → E) → (Fin 2 → E) → (Fin 2 → E) →
      ((g : Fin 2) → Fin (counts g) → E) → E → E → (Fin 24 → E) → D)
    (runs : Fin k → List F) (witness : ByteArray)
    (fresh : (g : Fin 2) → Fin (counts g) → Fin 7 → E)
    (named : Fin k → Fin 5 → E) (main : Fin 24 → Fin 2 → E) (value : E) : D × (Fin 4 → F) :=
  let first := batch (initial counts runs witness) (fresh 0)
  let second := batch first.state (fresh 1)
  let batches : (g : Fin 2) → Batch (counts g) :=
    Fin.cons first (Fin.cons second (fun i => i.elim0))
  let s := (List.ofFn named).foldl (fun s row => Circuit.absorbS s (words row)) second.state
  let (ω, s) := sample s
  let (μ, s) := sample s
  let (point, _, s) := scalarRounds main named ω μ s
  let session := (Circuit.squeezeVs (Circuit.absorbS s (Circuit.eElems value)) 4).1
  (draws (fun g => (batches g).alpha) (fun g => (batches g).gamma) (fun g => (batches g).beta)
    (fun g => (batches g).rho) ω μ point, fun i => session.getD i.val 0)

/-- Replay `compress/transcript.rs::fresh_only` for the registered create, returning
the verifier draws and four field words following the fixed Akita session prefix. -/
def transcript {raw : ByteArray} (runs : Fin 3 → List F)
    (a : Factored.Argument raw (fun _ => 4) (fun _ => 7)) : Draws × (Fin 4 → F) :=
  replayCreate roundCounts Draws.mk runs a.witness.payload a.fresh a.named a.main a.value

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.tagWords_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.claim_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.freshRounds_scan
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.scalarRounds_scan

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native
