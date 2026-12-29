import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArgued

/-!
# Variant R: the parameters of the final verifier and of its assumed statements, as two
structures

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`.

The final verifier of the game around an argument with public rounds takes two commitments,
an opening argument, a key, tags and a decoder as parameters, and the four assumed
statements of `Argued.direct_close_final_composition` name further objects. Here each list
is one structure, so that a later definition of the parts is one application.

* `ErrorTerms`, `ErrorTerms.Within`: the seven assumed error terms of `finalBound` and a
  budget for each.
* `Argued.FinalParts`, `Argued.FinalParts.protocol`: **the parts of the final proof that
  are parameters.**
* `Argued.Reduction`, `Argued.Reduction.terms`: **the objects that the assumed statements
  name**, and their error terms at a number of restorations.
-/

namespace ProtogaLattice.Compression

/-- **The seven assumed error terms of `finalBound`.** `slack` and `fserr` are the factor and
the error of the Fiat-Shamir step, `εopen` and `δsetup` the extraction error and the setup
loss of the opening argument, `kernel` its kernel term, `table` the bound of the table game
and `lifterr` the error of the lift. -/
structure ErrorTerms where
  slack : ℝ
  fserr : ℝ
  εopen : ℝ
  δsetup : ℝ
  kernel : ℝ
  table : ℝ
  lifterr : ℝ

/-- **Each error term is at most its budget.** -/
structure ErrorTerms.Within (e budget : ErrorTerms) : Prop where
  slack : e.slack ≤ budget.slack
  fserr : e.fserr ≤ budget.fserr
  εopen : e.εopen ≤ budget.εopen
  δsetup : e.δsetup ≤ budget.δsetup
  kernel : e.kernel ≤ budget.kernel
  table : e.table ≤ budget.table
  lifterr : e.lifterr ≤ budget.lifterr

end ProtogaLattice.Compression

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop)

/-- **The parts of the final proof that are parameters**, for the arguments `A` of the seeds
and the bound `sized`: the type of keys and of the two commitments, the commitment to the
first message and to the main table, the opening argument as a game with a verdict, the key
and the tags of a seed, and the decoder of the proof string of the seed's committed game.
Nothing is asked of them here. -/
structure FinalParts where
  Key : Type
  Com₁ : Type
  Com₂ : Type
  [inhabited₁ : Nonempty Com₁]
  [inhabited₂ : Nonempty Com₂]
  commit₁ : ∀ seed, Key → Option (S seed).First → Com₁
  commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂
  argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool
  key : List UInt8 → Key
  tag : List UInt8 → Fin cp → ZMod q
  cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed))

attribute [instance] FinalParts.inhabited₁ FinalParts.inhabited₂

variable {A sized}

/-- **The committed protocol of a seed** with the parts' commitments and opening argument. -/
noncomputable abbrev FinalParts.protocol (P : FinalParts A sized) (seed : List UInt8) :
    Committed P.Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  finalProtocol A sized P.commit₁ P.commit₂ P.argue seed

/-- **The objects that the assumed statements name**, for given parts: the output type and
the codes of the committed game's provers, the type of a solution, the relaxed openings, the
predicate of a solution for a key, the rewinding strategy and its tree size, the profiles of
the two classes of printed provers, the restorations of the table game's provers, the
kernel term at each profile, the bound of the table game at each number of restorations,
and the five remaining error terms. -/
structure Reduction (P : FinalParts A sized) where
  α : Type
  Sol : Type
  codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((P.protocol seed).real (P.key seed)) α
  rel : ∀ seed, (P.protocol seed).protocol.Relaxation
  Solves : P.Key → Sol → Prop
  strategy : PathExtractor P.protocol P.key α Sol
  tree : ℕ
  attackC : MachineProfile
  attackT : MachineProfile
  tableRestorations : ℕ
  kernel : MachineProfile → ℕ → ℝ
  table : ℕ → ℝ
  slack : ℝ
  fserr : ℝ
  εopen : ℝ
  δsetup : ℝ
  lifterr : ℝ

/-- **The seven error terms of a reduction at `n` restorations of the committed game's
provers**: the kernel term at the class of the committed game and `n`, and the table game's
bound at the table game's restorations. -/
def Reduction.terms {P : FinalParts A sized} (X : Reduction P) (n : ℕ) : ErrorTerms :=
  ⟨X.slack, X.fserr, X.εopen, X.δsetup, X.kernel X.attackC n, X.table X.tableRestorations,
    X.lifterr⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
