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
* `Argued.FinalParts.calls`, `Argued.FinalParts.runs`, `Argued.FinalParts.restorations`:
  **the restorations of the proved Fiat-Shamir step, as a function of the adversary's
  queries**: the least bound on the runs of draws of the committed game, times the queries
  plus the final verifier's own permutation calls. Both numbers are definitions from the
  parts.
* `Argued.FinalParts.calls_le`, `Argued.FinalParts.runs_le`, `Argued.FinalParts.runsLe_runs`,
  `Argued.FinalParts.restorations_le`, `Argued.FinalParts.restorations_mono`: what the two
  numbers bound.
* `Argued.FinalParts.uniform_atMost`: **over a uniform permutation the simulator of an
  adversary of `Q` queries restores at most `restorations Q` times**
  (`Committed.final_uniform_le_sim`).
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

/-- **The final verifier's permutation calls**: the largest number, over the 32-byte seeds,
of calls of the compiled verifier of the seed's committed game on its longest path
(`Game.calls`), at the rate of the permutation. -/
noncomputable def FinalParts.calls (P : FinalParts A sized) : ℕ :=
  ⨆ z : Fin 32 → UInt8,
    Game.calls ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) (P.cod (List.ofFn z)) rt

/-- **The least bound on the runs of draws of the committed games** of the 32-byte seeds
(`Game.RunsLe`): the least `D` such that no more than `D` draws follow one another with no
message between them. It is 0 where no number bounds the runs. -/
noncomputable def FinalParts.runs (P : FinalParts A sized) : ℕ :=
  sInf {D | ∀ z : Fin 32 → UInt8,
    RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0}

/-- **The restorations of the proved Fiat-Shamir step at a number of queries**: `runs` times
the queries plus the verifier's calls, the count of `Committed.final_uniform_le_sim`. -/
noncomputable def FinalParts.restorations (P : FinalParts A sized) (queries : ℕ) : ℕ :=
  P.runs * (queries + P.calls)

theorem FinalParts.calls_le (P : FinalParts A sized) (z : Fin 32 → UInt8) :
    Game.calls ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) (P.cod (List.ofFn z))
      rt ≤ P.calls :=
  le_ciSup (f := fun z : Fin 32 → UInt8 =>
    Game.calls ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) (P.cod (List.ofFn z)) rt)
    (Set.finite_range _).bddAbove z

/-- **A bound on the runs of draws at every 32-byte seed bounds `runs`.** -/
theorem FinalParts.runs_le (P : FinalParts A sized) {D : ℕ}
    (bounded : ∀ z : Fin 32 → UInt8,
      RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0) : P.runs ≤ D :=
  Nat.sInf_le bounded

/-- **Where some number bounds the runs of draws, `runs` does.** -/
theorem FinalParts.runsLe_runs (P : FinalParts A sized) {D : ℕ}
    (bounded : ∀ z : Fin 32 → UInt8,
      RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0)
    (z : Fin 32 → UInt8) :
    RunsLe P.runs ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0 :=
  Nat.sInf_mem (s := {D | ∀ z : Fin 32 → UInt8,
    RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0}) ⟨D, bounded⟩ z

theorem FinalParts.restorations_le (P : FinalParts A sized) {D : ℕ}
    (bounded : ∀ z : Fin 32 → UInt8,
      RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0) (queries : ℕ) :
    P.restorations queries ≤ D * (queries + P.calls) :=
  Nat.mul_le_mul_right _ (P.runs_le bounded)

theorem FinalParts.restorations_mono (P : FinalParts A sized) {queries queries' : ℕ}
    (le : queries ≤ queries') : P.restorations queries ≤ P.restorations queries' :=
  Nat.mul_le_mul_left _ (Nat.add_le_add_right le _)

open Classical in
/-- **Over a uniform permutation the simulator of an adversary of `Q` queries restores at
most `restorations Q` times**, at every 32-byte seed, where some number bounds the runs of
draws. It is the second conjunct of `Committed.final_uniform_le_sim` at the committed game
of the seed, with `D = runs` and the seed's calls bounded by `calls`. This is the proved
count that the number of restorations of a Fiat-Shamir hypothesis at a fixed permutation is
read from. The simulator is a prover with coins and no machine prints it. -/
theorem FinalParts.uniform_atMost (P : FinalParts A sized) {D : ℕ}
    (bounded : ∀ z : Fin 32 → UInt8,
      RunsLe D ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) 0)
    (z : Fin 32 → UInt8)
    (positive : Codec.Positive ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z)))
      (P.cod (List.ofFn z)))
    (rate : 0 < rt) {roots : Finset (Fin cp → ZMod q)} (root : P.tag (List.ofFn z) ∈ roots)
    {Adv : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q))} {Q : ℕ} (asks : Adv.QueryBound Q)
    (room : Q + Game.calls ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z)))
      (P.cod (List.ofFn z)) rt + 0 ≤ Fintype.card (ZMod q) ^ rt)
    (capacity : 2 ≤ Fintype.card (ZMod q) ^ cp) :
    (sim ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z))) (P.cod (List.ofFn z))
      (P.tag (List.ofFn z)) P.runs
      (fun b : (List (ZMod q) × Option ((A (List.ofFn z)).FineView × Bool)) × Unit => b.1.2)
      (compiledThen ((P.protocol (List.ofFn z)).real (P.key (List.ofFn z)))
        (P.tag (List.ofFn z)) (P.cod (List.ofFn z)) Adv fun _ => .pure ())).AtMost
        (P.restorations Q) :=
  ((P.protocol (List.ofFn z)).final_uniform_le_sim (P.key (List.ofFn z)) (P.cod (List.ofFn z))
    positive (P.runsLe_runs bounded z) rate root asks room capacity fun _ => True).2.1.mono
    (Nat.mul_le_mul_left _ (Nat.add_le_add_left (P.calls_le z) _))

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
