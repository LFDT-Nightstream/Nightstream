import K30ChangePrefixFront
import K30ChangePrefixPost

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Exec.Compress Exec.Compress.Lane Compression.Verifier CompressSetup
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable (d : Deployment) {ends : Ends} (f : File ends)

abbrev Named := Signals d × (Fin 4 → Fin 25 → E) × (Fin (claimCount d.steps) → Fin 5 → Chunk 64)
abbrev Parts := E × (Fin 4 → E) × E
abbrev Page := Option (Chunk 9 ⊕ Named d ⊕ Chunk 4 ⊕ Parts ⊕ Chunk 3 ⊕ E)

theorem page_seed (s : List UInt8) : Page d = Page { d with seed := s } := rfl

def namedPage : Named d :=
  (signals d (state d () f), fun c => ((path d f).fresh c).rho, f.arg.named)

def namedStatement (n : Named d) : Statement (d.plan.setup.argParams d.steps) := fun i =>
  let h := deciderRuns d n.1
  let c := claimAt d.steps i
  let vals := n.2.2 i
  let fresh := fun j => FreshDraws.output ⟨0, 0, n.2.1 j⟩ 0
  ⟨fun row lane => if hrow : row < 17 then cells (claimCm h c ⟨row,hrow⟩) lane else 0,
    fun _ => 0, List.ofFn (claimPoint h fresh c),
    fun j => if hj : j < 64 then vals 0 ⟨j,hj⟩ else 0,
    fun m j => if hm : m < 4 ∧ j < 64 then vals ⟨m+1, by omega⟩ ⟨j, hm.2⟩ else 0⟩

theorem names_eq : namedStatement d (namedPage d f) = statement d f := by
  funext i
  unfold namedStatement statement Replay.statement CompressedArgument.Argument.statement
  dsimp only [Fin.cast_refl]
  have same : claimAt (stepsOf (runs d f)) i = claimAt d.steps i := rfl
  rw [same]
  generalize claimAt d.steps i = c
  rcases c with ⟨c, _ | _⟩ <;> rfl

def parts (p : Parts) : Values E :=
  (p.1, fun i => if h : i < 4 then p.2.1 ⟨i,h⟩ else 0, p.2.2)

def message {T : Type} (x : T) (M : Type) [Nonempty M] : M := by
  classical
  exact if eq : T = M then cast eq x else Classical.arbitrary _

theorem message_eq {T : Type} [Nonempty T] (x : T) : message x T = x := by
  simp [message]

def reader : Reader (Page d) where
  nonce _ := 0
  message M _ p _ := match p with
    | none => Classical.arbitrary M
    | some (.inl m) => message m M
    | some (.inr (.inl n)) => message (namedStatement d n) M
    | some (.inr (.inr (.inl m))) => message m M
    | some (.inr (.inr (.inr (.inl p)))) => message (parts p) M
    | some (.inr (.inr (.inr (.inr (.inl m))))) => message m M
    | some (.inr (.inr (.inr (.inr (.inr v))))) => message v M

def page (k : ℕ) : Page d :=
  if h : k < 108 then
    if t : 2 ≤ k % 27 then some (.inl (f.arg.fresh ⟨k/27, by omega⟩ ⟨k%27-2, by omega⟩))
    else none
  else if k = 108 then some (.inr (.inl (namedPage d f)))
  else if h : 110 ≤ k ∧ k < 139 ∧ k-110 < f.arg.rounds.1.val then
    some (.inr (.inr (.inl (f.arg.rounds.2 ⟨k-110,h.2.2⟩))))
  else if k = 139 then
    some (.inr (.inr (.inr (.inl (f.arg.witnessValue, f.arg.inverseValues, f.arg.keyPart)))))
  else if h : 140 ≤ k ∧ k < 165 ∧ k-140 < f.arg.keyRounds.1.val then
    some (.inr (.inr (.inr (.inr (.inl (f.arg.keyRounds.2 ⟨k-140,h.2.2⟩))))))
  else if k = 165 then some (.inr (.inr (.inr (.inr (.inr f.arg.keyValue)))))
  else none

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.page_seed
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.names_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.message_eq
