import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Spec.Accumulation.Hash.Fields
import ProtogaLattice.Spec.Accumulation.Hash.Instance

/-!
# The honest prover's certificate log

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set),
section 2 and "Variant L". Specification only.

The honest two-slot prover (`Spec.IVC.Scheme.TwoSlot`, `Prover.steps`) runs one step circuit a
step. Its log keeps what each circuit was run on. For each circuit kind it packs that kind's
steps, in the run's order, into consecutive sets of `fresh.width` steps, one certificate a set.
The last set of a kind may be partial, and it is filled by repeating its last member. A slot
folds 65 instances of its kind from one refresh to the next at a cap of 64, so at a width of 65
the sets are the record's pending sets.

* `Written`, `Prover.firstWritten`, `Prover.advanceWritten`, `Prover.writtenFrom`,
  `Prover.written`: the kind, input and output of the circuit that the honest prover runs at
  each step of a run.
* `stepKind`, `kindCount`: the kind of the circuit at each step, which is the schedule's, and
  the number of steps of a kind among the first `n`.
* `certCount`, `packed`: `⌈n / width⌉`, and a list in consecutive sets of `width`, the last one
  filled with its last member.
* `LaneTwoSlotIVC.honestRun`: the kind and the assignment of each step of the honest run.
* `kindSteps`, `honestFamilies`, `honestEntries`: a kind's assignments in order, its packed
  families of public inputs and witnesses, and each step's entry in the log: the certificate
  `p / width` and the place `p % width` for the step that is the `p`-th of its kind.
* `CertLog.Honest`: a log is the honest prover's for a list of steps: its entries are
  `honestEntries`, and each kind's chain starts at the dummy accumulator and has one certificate
  a packed family, with the family's public inputs and the root of its witnesses' codewords.
* `certBound`: the larger of the two kinds' certificate counts after `n` steps.
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

variable {X : Shape}

/-- What a step circuit was run on: its kind, and the input and output of the augmented
function. -/
structure Written (X : Shape) where
  kind : CircuitKind
  inp : Input X.types
  out : Output X.types

namespace Prover

variable (H : Prover X) (S : Config X)

/-- What the light circuit is run on at step `0` from `z_0` (`Prover.first`). -/
def firstWritten (z0 : X.State) (ω : X.Witness) : Written X :=
  ⟨.light, ⟨S.key, 0, z0, z0, S.default, H.blank, ω, H.blankProof⟩,
    ⟨S.step z0 ω, S.default, S.hash ⟨S.key, 1, z0, S.step z0 ω, S.default⟩⟩⟩

/-- What the circuit that the schedule selects is run on at step `i ≥ 1` (`Prover.advance`). -/
def advanceWritten (z0 : X.State) (i : ℕ) (ps : ProverState X) (ω : X.Witness) : Written X :=
  ⟨ps.running.schedule.kind S.cap,
    ⟨S.key, i, z0, ps.zi, ps.running, ps.fresh, ω, (H.fold S ps).1⟩,
    ⟨S.step ps.zi ω, (H.fold S ps).2.1,
      S.hash ⟨S.key, i + 1, z0, S.step ps.zi ω, (H.fold S ps).2.1⟩⟩⟩

/-- What the circuits of the steps `i, i + 1, …` are run on, along `Prover.steps`. -/
def writtenFrom (z0 : X.State) : ℕ → ProverState X → List X.Witness → List (Written X)
  | _, _, [] => []
  | i, ps, ω :: ωs =>
    H.advanceWritten S z0 i ps ω :: writtenFrom z0 (i + 1) (H.advance S z0 i ps ω) ωs

/-- What the circuit of each step of a run is run on, along `Prover.prove`. -/
def written (z0 : X.State) : List X.Witness → List (Written X)
  | [] => []
  | ω :: ωs => H.firstWritten S z0 ω :: H.writtenFrom S z0 1 (H.first S z0 ω) ωs

end Prover

/-- The kind of the circuit at step `j`, counted from `0`: light at the base step, and
afterwards the kind that the schedule selects after `j − 1` folds. -/
def stepKind (cap : ℕ) : ℕ → CircuitKind
  | 0 => .light
  | j + 1 => (afterFolds cap j).kind cap

/-- The number of steps of a kind among the first `n`. -/
def kindCount (cap : ℕ) (kind : CircuitKind) (n : ℕ) : ℕ :=
  (List.range n).countP fun j => stepKind cap j = kind

/-- The number of certificates of `width` places that hold `n` steps: `⌈n / width⌉`. -/
def certCount (width n : ℕ) : ℕ :=
  (n + width - 1) / width

/-- A list in consecutive sets of `width`: set `c` holds the elements `c · width, …,
c · width + width − 1`, and past the list's end the last set repeats the last element. -/
def packed {α : Type} [Inhabited α] (width : ℕ) (l : List α) : List (Fin width → α) :=
  List.ofFn fun (c : Fin (certCount width l.length)) (a : Fin width) =>
    l.getD (min (c.val * width + a.val) (l.length - 1)) default

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

section Run

variable [Fact (NonSquare q r)] [NeZero N]

/-- **The honest run**: the kind of the circuit of each step of the honest prover's run from
`z_0` on the witnesses `ωs`, with the assignment that the kind's layout writes for the step's
input and output. The prover commits to the lane encoding of that assignment
(`LaneTwoSlotIVC.prover`). -/
noncomputable def honestRun (lay : ∀ kind, X.Layout kind) (z0 : X.shape.State)
    (ωs : List X.shape.Witness) : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q)) :=
  ((X.prover lay).written X.config z0 ωs).map fun e => (e.kind, (lay e.kind).write e.inp e.out)

end Run

/-- The assignments of the steps of a kind, in the run's order. -/
def kindSteps (kind : CircuitKind) (zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))) :
    List (Fin (2 ^ ℓz) → Fin q) :=
  (zs.filter fun e => decide (e.1 = kind)).map Prod.snd

variable {K : Type} [Field K] [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ}
  (Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ)

/-- **The pending sets of a kind as families**: the kind's steps packed `fresh.width` a set,
each set as the public inputs and the witnesses of its members. -/
def honestFamilies (kind : CircuitKind) (zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))) :
    List ((Fin (Zs kind).fresh.width → Fin (X.w + X.w) → ZMod q) ×
      (Fin (Zs kind).fresh.width → Fin (2 ^ ℓz) → ZMod q)) :=
  (packed (Zs kind).fresh.width (kindSteps kind zs)).map fun f =>
    (fun a j => toZ ((X.cs kind).pubOf (f a) j), fun a col => toZ (f a col))

/-- **The log's entries for a list of steps**: each step's public input and kind, and for the
step that is the `p`-th of its kind, counted from `0`, the certificate `p / fresh.width` of that
kind's chain and the place `p % fresh.width` in it. -/
def honestEntries (zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))) : List X.StepEntry :=
  List.ofFn fun i : Fin zs.length =>
    ⟨(X.cs zs[i].1).pubOf zs[i].2, zs[i].1,
      ((zs.take i).filter fun e => decide (e.1 = zs[i].1)).length / (Zs zs[i].1).fresh.width,
      ((zs.take i).filter fun e => decide (e.1 = zs[i].1)).length % (Zs zs[i].1).fresh.width⟩

variable {X Zs}

/-- **The honest prover's log for the steps `zs`**, on the permutation `O` with the base code
`C₀`: the entries are `honestEntries`, and each kind's chain starts at the dummy accumulator,
the dummy claim under the root of the zero word, and has one certificate a packed family of
that kind, in order, with the family's public inputs and the commitment to the base codewords
of its witnesses as the fresh root. -/
structure CertLog.Honest (log : X.CertLog Zs) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))) : Prop where
  steps : log.steps = X.honestEntries Zs zs
  start : ∀ kind, (log.chains kind).start =
    ⟨treeCommit (ν := ν) (Zs kind).acc O (Zs kind).accHeight (Zs kind).coords 0,
      dummyClaim (Zs kind).step.system⟩
  publicInputs : ∀ kind, (log.chains kind).certs.map (·.xs) =
    (X.honestFamilies Zs kind zs).map Prod.fst
  roots : ∀ kind, (log.chains kind).certs.map (·.freshRoot) =
    (X.honestFamilies Zs kind zs).map fun f =>
      freshCommit (Zs kind).fresh O (Zs kind).freshHeight C₀ f.2

variable (X Zs)

/-- **The number of certificates of the longer chain after `n` steps**: for each kind,
`⌈n_kind / fresh.width⌉` with `n_kind` the number of steps of that kind among the `n`. -/
def certBound (n : ℕ) : ℕ :=
  max (certCount (Zs .light).fresh.width (kindCount X.cap .light n))
    (certCount (Zs .refresh).fresh.width (kindCount X.cap .refresh n))

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
