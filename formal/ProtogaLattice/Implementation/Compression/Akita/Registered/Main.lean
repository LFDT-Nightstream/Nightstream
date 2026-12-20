import ProtogaLattice.Implementation.Compression.Akita.Registered.Named
import ProtogaLattice.Implementation.Compression.Akita.Registered.Slots
import ProtogaLattice.Implementation.Compression.Akita.Registered.Sparse

/-! # Registered main sum-check equality from sparse matrices and the decoded file -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument CompressedVerifiedFile Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1
variable {k : ℕ} {st : Fin k → CompressedPrefix.Statement}

def claimPoint (f : File st) (i : Fin (claimCount (CompressedPrefix.Statement.steps ∘ st))) :
    Fin 25 → E :=
  let j := claimAt (CompressedPrefix.Statement.steps ∘ st) i
  if j.2 then (f.parts j.1).running.r else (f.draws.fresh j.1).rho

def scalarParams (steps : Fin k → ℕ) : Compression.Verifier.Params Base E where
  claims := claimCount steps
  shape i :=
    let j := claimAt steps i
    let L := RegisteredLayout.layout steps
    ⟨2^19, L.witness i, 0, j.2, (steps j.1 - 1) * 128 * (2-1), L.counts i⟩
  witnessVars := (RegisteredLayout.layout steps).witnessVars
  spanVars := (RegisteredLayout.layout steps).spanVars
  lookups := 4
  laneVars := 6
  rows := 17
  rowVars := 5
  keyBlockVars := 19
  key := 0
  matrices := 4
  matrixForm := 0

def mainWith (f : File st) (matrix : E) : Bool :=
  let P := scalarParams (CompressedPrefix.Statement.steps ∘ st)
  let d := f.draws.aggregate f.arg P rfl
  let ch := d.challenges
  let ρ := List.ofFn d.rho
  let points : Statement P := fun i => ⟨0, 0, List.ofFn (claimPoint f i), 0, 0⟩
  decide (lastRound f.arg.rounds.2 d.rho = f.arg.mainFinal ch.psi
    (fun i => algebraMap Base E (d.tau i)) (lowAt P ρ) (checkAt P ch ρ) (sumAt P ch ρ)
    matrix (closedPart P points d.tau ch ρ))

open Compression.Algebra Compression.Lib CompressedTranscript

def withLanes {α : Type} (g : ℕ → E) (k : (ℕ → E) → α) : α :=
  withTab (fun i : Fin 64 => g i.val) fun table =>
    k fun i => if h : i < 64 then table ⟨i,h⟩ else g i

theorem withLanes_eq {α : Type} (g : ℕ → E) (k : (ℕ → E) → α) :
    withLanes g k = k g := by
  simp only [withLanes,withTab]
  congr 1
  funext i
  split <;> rfl

variable {e : ℕ}

def withColumns {α : Type} (g : Fin (2^e) → E) (k : (Fin (2^e) → E) → α) : α :=
  if e ≤ 18 then withTab g k else k g

theorem withColumns_eq {α : Type} (g : Fin (2^e) → E) (k : (Fin (2^e) → E) → α) :
    withColumns g k = k g := by simp only [withColumns,withTab,ite_self]

def matrixAt (D : LaneData e) (ρ : List E) (δ ω : E) (r : Fin 25 → E) : E :=
  withRowWeights r fun row =>
  withLanes (conjugate 64 (lanes 64 δ (eqAt (ρ.take 6)))) fun form =>
  withColumns (e:=e) (columnSlot D.spans ((ρ.take 25).drop 6) form) fun col =>
  ∑ m : Fin 4, ω ^ (18 + m.val) * sparseSum ((privCCS D.cs).mats m) row col

def matrixValue (data : Fin k → LaneData e) (f : File st) : E :=
  let ns := CompressedPrefix.Statement.steps ∘ st
  let ρ := List.ofFn f.draws.rho
  ∑ i : Fin (claimCount ns),
    (f.draws.mu ^ i.val * ((RegisteredLayout.layout ns).witness i).selector ρ) *
      matrixAt (data (claimAt ns i).1) ρ f.draws.delta f.draws.omega (claimPoint f i)

def checks (data : Fin k → LaneData e) (f : File st) : Bool :=
  keyChecks f && namedChecks data f && mainWith f (matrixValue data f)

def verify (st : Fin k → CompressedPrefix.Statement) (data : Fin k → LaneData e)
    (key : Key) (budget : ℕ) (bs : Bytes) : Option (File st) :=
  (read st (fun c => (data c).pp) key budget bs).filter (checks data)

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
