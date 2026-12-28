import ProtogaLattice.Proofs.Compression.Game.CanonicalCodes
import tests.Compression.OpeningAssumption
import tests.Meta.AxiomAudit

/-!
# Canonical codes of the committed game at the two toy protocols

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 4.

`accepting_class_nonempty` and `revealing_class_nonempty` find codes by counting. Here the
codes are the canonical ones of `BitCodes.codes`: the one message is written at its width, and
the queries, the answers and the output at codes that the statement takes.

* `acceptingBitCodes`, `revealingBitCodes`: the node codes of the two committed games, within
  width 1 and depth 1 (`acceptingBitCodes_within`, `revealingBitCodes_within`).
* `accepting_class_canonical`, `revealing_class_canonical`: **at the canonical codes every
  family of provers is in the class at some profile**, for codes of the queries, the answers
  and the output that size every value.
* `accepting_not_assumption_canonical`: **at the canonical codes the assumption is false for
  the argument that accepts everything**, for every strategy.
* `accepting_class_bool`: the hypotheses hold at Boolean queries, answers and outputs.
-/

namespace ProtogaLattice.Tests.OpeningCanonicalCodes

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Committed ProtogaLattice.Tests.OpeningAssumption

variable {T F α Key Sol : Type} {Ω : Type} [Fintype Ω]

/-- The node codes of the committed game of `accepting`: the one message has no bit. -/
def acceptingBitCodes (k : Key) : BitCodes ((accepting Key).real k) :=
  (⟨BitCode.prod BitCode.unit BitCode.unit, fun _ => ()⟩ :
    BitCode (Unit × Unit) × (Unit × Unit → Unit))

/-- The node codes of the committed game of `revealing`: the one message is its bit. -/
def revealingBitCodes (k : Key) : BitCodes ((revealing Key).real k) :=
  (⟨BitCode.prod BitCode.unit BitCode.bool, fun _ => ()⟩ :
    BitCode (Unit × Bool) × (Unit × Bool → Unit))

theorem acceptingBitCodes_within (k : Key) :
    BitCodes.Within ((accepting Key).real k) (acceptingBitCodes k) 1 1 :=
  ⟨Nat.zero_le 1, Nat.one_pos, fun _ => trivial⟩

theorem revealingBitCodes_within (k : Key) :
    BitCodes.Within ((revealing Key).real k) (revealingBitCodes k) 1 1 :=
  ⟨le_refl 1, Nat.one_pos, fun _ => trivial⟩

private theorem accepting_sizedPos (k : Key) (p : Pos ((accepting Key).real k)) :
    BitCodes.SizedPos _ (acceptingBitCodes k) p :=
  match (show Option (Σ _ : Unit × Unit, Unit) from p) with
  | none => trivial
  | some ⟨_, _⟩ => ⟨⟨trivial, trivial⟩, trivial⟩

private theorem revealing_sizedPos (k : Key) (p : Pos ((revealing Key).real k)) :
    BitCodes.SizedPos _ (revealingBitCodes k) p :=
  match (show Option (Σ _ : Unit × Bool, Unit) from p) with
  | none => trivial
  | some ⟨_, _⟩ => ⟨⟨trivial, trivial⟩, trivial⟩

private theorem accepting_sizedEvent (k : Key) (cF : BitCode F) (every : ∀ u, cF.Sized u)
    (e : Restorer.Event F ((accepting Key).real k)) :
    BitCodes.SizedEvent (acceptingBitCodes k) cF e :=
  match e with
  | .answer u => every u
  | .coins p c =>
    ⟨accepting_sizedPos k p,
      match (show Option (Σ _ : Unit × Unit, Unit) from p), c with
      | none, _ => trivial
      | some ⟨_, _⟩, _ => trivial⟩

private theorem revealing_sizedEvent (k : Key) (cF : BitCode F) (every : ∀ u, cF.Sized u)
    (e : Restorer.Event F ((revealing Key).real k)) :
    BitCodes.SizedEvent (revealingBitCodes k) cF e :=
  match e with
  | .answer u => every u
  | .coins p c =>
    ⟨revealing_sizedPos k p,
      match (show Option (Σ _ : Unit × Bool, Unit) from p), c with
      | none, _ => trivial
      | some ⟨_, _⟩, _ => trivial⟩

private theorem accepting_sizedMove (k : Key) (cT : BitCode T) (cA : BitCode α)
    (queries : ∀ t, cT.Sized t) (outputs : ∀ a, cA.Sized a)
    (m : Restorer.Move T ((accepting Key).real k) α) :
    BitCodes.SizedMove (acceptingBitCodes k) cT cA m :=
  match m with
  | .query t => queries t
  | .restore p => accepting_sizedPos k p
  | .name p a => ⟨accepting_sizedPos k p, outputs a⟩

private theorem revealing_sizedMove (k : Key) (cT : BitCode T) (cA : BitCode α)
    (queries : ∀ t, cT.Sized t) (outputs : ∀ a, cA.Sized a)
    (m : Restorer.Move T ((revealing Key).real k) α) :
    BitCodes.SizedMove (revealingBitCodes k) cT cA m :=
  match m with
  | .query t => queries t
  | .restore p => revealing_sizedPos k p
  | .name p a => ⟨revealing_sizedPos k p, outputs a⟩

/-- **At the canonical codes every family of provers of `accepting` is in the class at some
profile**, for codes of the queries, the answers and the output that size every value. -/
theorem accepting_class_canonical [Fintype F] (key : List UInt8 → Key) (cT : BitCode T)
    (cF : BitCode F) (cA : BitCode α) (queries : ∀ t, cT.Sized t) (answers : ∀ u, cF.Sized u)
    (outputs : ∀ a, cA.Sized a) (tape : ℕ) (prover : (accepting Key).Provers T F key α tape) :
    ∃ attack : MachineProfile, (accepting Key).machineClass key attack
      (fun seed => BitCodes.codes (acceptingBitCodes (key seed)) cT cF cA) tape prover :=
  BitCodes.exists_prints_of_sized (fun seed => acceptingBitCodes (key seed)) cT cF cA tape prover
    fun _ _ _ m _ => ⟨fun e _ => accepting_sizedEvent _ cF answers e,
      accepting_sizedMove _ cT cA queries outputs m⟩

/-- **At the canonical codes every family of provers of `revealing` is in the class at some
profile**, for codes of the queries, the answers and the output that size every value. -/
theorem revealing_class_canonical [Fintype F] (key : List UInt8 → Key) (cT : BitCode T)
    (cF : BitCode F) (cA : BitCode α) (queries : ∀ t, cT.Sized t) (answers : ∀ u, cF.Sized u)
    (outputs : ∀ a, cA.Sized a) (tape : ℕ) (prover : (revealing Key).Provers T F key α tape) :
    ∃ attack : MachineProfile, (revealing Key).machineClass key attack
      (fun seed => BitCodes.codes (revealingBitCodes (key seed)) cT cF cA) tape prover :=
  BitCodes.exists_prints_of_sized (fun seed => revealingBitCodes (key seed)) cT cF cA tape prover
    fun _ _ _ m _ => ⟨fun e _ => revealing_sizedEvent _ cF answers e,
      revealing_sizedMove _ cT cA queries outputs m⟩

/-- **At the canonical codes the assumption is false for the argument that accepts
everything**, at the kernel term 0 with every other number 0, for every strategy. -/
theorem accepting_not_assumption_canonical [Nonempty Ω] [Fintype F] [Nonempty α]
    (R : (accepting Key).Relaxed) (ans : Ω → T → F) (key : List UInt8 → Key)
    (Solves : Key → Sol → Prop) (cT : BitCode T) (cF : BitCode F) (cA : BitCode α)
    (queries : ∀ t, cT.Sized t) (answers : ∀ u, cF.Sized u) (outputs : ∀ a, cA.Sized a)
    (tree : ℕ) (E : Extractor R α Sol) :
    ¬ opening_assumption (accepting Key) R ans key Solves (fun _ _ => False)
      (fun _ _ _ => False) tree 0 0
      (fun seed => BitCodes.codes (acceptingBitCodes (key seed)) cT cF cA) (fun _ _ => 0) E := by
  obtain ⟨attack, inClass⟩ := accepting_class_canonical key cT cF cA queries answers outputs 0
    (acceptingProver T F key (Classical.arbitrary α))
  exact accepting_not_assumption R ans key Solves _
    ((accepting_rowSound_iff _).mpr fun _ _ no => no) inClass E (by norm_num)

/-- **The hypotheses hold at Boolean queries, answers and outputs.** -/
theorem accepting_class_bool (key : List UInt8 → Key) (tape : ℕ)
    (prover : (accepting Key).Provers Bool Bool key Bool tape) :
    ∃ attack : MachineProfile, (accepting Key).machineClass key attack
      (fun seed => BitCodes.codes (acceptingBitCodes (key seed)) BitCode.bool BitCode.bool
        BitCode.bool) tape prover :=
  accepting_class_canonical key BitCode.bool BitCode.bool BitCode.bool (fun _ => trivial)
    (fun _ => trivial) (fun _ => trivial) tape prover

end ProtogaLattice.Tests.OpeningCanonicalCodes

#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.acceptingBitCodes_within
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.revealingBitCodes_within
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_class_canonical
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.revealing_class_canonical
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_not_assumption_canonical
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_class_bool
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_sizedPos private_in tests.Compression.OpeningCanonicalCodes
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.revealing_sizedPos private_in tests.Compression.OpeningCanonicalCodes
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_sizedEvent private_in tests.Compression.OpeningCanonicalCodes
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.revealing_sizedEvent private_in tests.Compression.OpeningCanonicalCodes
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.accepting_sizedMove private_in tests.Compression.OpeningCanonicalCodes
#audit_axioms ProtogaLattice.Tests.OpeningCanonicalCodes.revealing_sizedMove private_in tests.Compression.OpeningCanonicalCodes
