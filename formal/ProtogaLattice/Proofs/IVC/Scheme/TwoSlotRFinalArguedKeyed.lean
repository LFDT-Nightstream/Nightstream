import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedDegenerate
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalKeyed

/-!
# Variant R: codes that hide breaking moves behind a key, around any argument with public
rounds

Decision records: `paper/decisions/DR-050-final-composition.md`, section 9, and
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`TwoSlotRFinalKeyed` shows, for the first register's game, that `Restorer.Codes.Faithful`
constrains what the decoder reads and not what a machine within a profile can find: codes
that read a move that is not clean only from a string with a key are faithful wherever the
codes they are cut from are, and the bound on the table game at them is a bound on printing
the key. Here are the same theorems for the game around any argument with public rounds and
one test (`DirectCloseCoin.Argued`). So the milestone is a statement about the game only at
codes that are named, and at the v1 sizes `V1AlignedFinalMilestone` names them.

* `Argued.keyedCodes`, `Argued.keyedCodes_faithful`, `Argued.keyed_table_zero`,
  `Argued.prints_keyedCodes`: the keyed codes of the table game meet the fourth premise of the
  milestone, make the bound on the table game a bound on printing the key, and keep the
  honest family in the class.
* `Argued.tableGameSound_of_extends`: **the bound on the table game at codes that extend
  `ref` is the bound at `ref`.**
* `Argued.not_extends_keyedCodes`: the keyed codes of the table game do not extend the codes.
-/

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
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) {α' : Type}
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (key : List UInt8 → List Bool)

/-- **The codes of the table game keyed by a string for each seed.** -/
noncomputable def keyedCodes (seed : List UInt8) :
    Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α' :=
  (codesT seed).keyed (BadResult (R := R) (Ds := Ds) (E := E) seed) (key seed)

/-- **The fourth premise of the milestone holds at the keyed codes wherever it holds at the
codes**, for every key. -/
theorem keyedCodes_faithful
    (faithful : ∀ seed, (codesT seed).Faithful (FinalWithin A sized seed)) (seed : List UInt8) :
    (keyedCodes A codesT key seed).Faithful (FinalWithin A sized seed) :=
  (faithful seed).keyed _ _

/-- **At the keyed codes a machine that never prints a string with the seed's key prints
only families that the table game never accepts on a claim with no valid run**, whatever
the game. So the bound on the table game at the keyed codes is a bound on the chance that a
machine within the profile prints the key, and no property of the game. -/
theorem keyed_table_zero {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α')
    (play : Run (fun _ => 0))
    (reads : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        (keyedCodes A codesT key (List.ofFn z)).move
          (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn b))
            ((keyedCodes A codesT key (List.ofFn z)).view es)) Fin.elim0) = some m)
    (plain : ∀ (z : Fin 32 → UInt8) (x : List Bool), ¬ key (List.ofFn z) <+: play x Fin.elim0) :
    seedMean tape (fun z b =>
      prob (answer σ) ((prover (List.ofFn z) b).erase [])
        (fun _ y => ∃ T, y.2 = some (some T) ∧
          (R (List.ofFn z)).NoValidRun T.close.claim.statement)) = 0 := by
  refine seedMean_eq fun z b => ?_
  refine prob_zero_of_all _ _ ((Restorer.all_erase_of_clean _ _ (fun es m plays =>
    Restorer.Codes.keyed_move (plain z _) (reads z b es m plays)) []).mono ?_)
  rintro y none ⟨T, result, bad⟩
  exact none ⟨some T, result, T, rfl, bad⟩

/-- **A family printed at the codes by strings without the key is printed at the keyed
codes by the same machine**, where its moves are clean: the honest family stays in the
class. -/
theorem prints_keyedCodes {profile : MachineProfile} {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (A seed).game α'}
    (play : Run (fun _ => 0)) (admitted : profile.Admits (fun _ => 0) play)
    (fits : tape ≤ profile.tape.eval 256)
    (reads : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        (codesT (List.ofFn z)).move
          (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn b))
            ((codesT (List.ofFn z)).view es)) Fin.elim0) = some m)
    (plain : ∀ (z : Fin 32 → UInt8) (x : List Bool), ¬ key (List.ofFn z) <+: play x Fin.elim0)
    (clean : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        m.Clean (BadResult (R := R) (Ds := Ds) (E := E) (List.ofFn z))) :
    Restorer.Prints profile tape (keyedCodes A codesT key) prover := by
  classical
  refine ⟨fits, play, admitted, fun z b es m plays => ?_⟩
  show (if key (List.ofFn z) <+: _ then _ else ((codesT (List.ofFn z)).clean _).move _) = _
  rw [ite_eq_right (plain z _)]
  exact Option.bind_eq_some_iff.mpr ⟨m, reads z b es m plays, ite_eq_left (clean z b es m plays)⟩

variable {A codesT}

/-- **The bound on the table game at codes that extend `ref` is the bound at `ref`**, at
the same profile and the same errors: the class of the profile at the codes holds the class
at `ref`. -/
theorem tableGameSound_of_extends
    {ref : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (A seed).game α'} {attackT : MachineProfile} {ε : ℕ → ℝ}
    (extends_ : ∀ seed, (codesT seed).Extends (ref seed))
    (table : TableGameSound (fun seed => (A seed).game) codesT attackT σ ε) :
    TableGameSound (fun seed => (A seed).game) ref attackT σ ε :=
  fun tape prover n prints atMost =>
    table tape prover n (Restorer.Prints.of_extends extends_ prints) atMost

/-- **The keyed codes of the table game do not extend the codes** where, at some seed, the
codes read from a string without the key a final move at a path that is walked to an
accepted transcript with no valid run. -/
theorem not_extends_keyedCodes {seed : List UInt8} {bits : List Bool}
    {m : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (A seed).game α'}
    (read : (codesT seed).move bits = some m)
    (dirty : ¬ m.Clean (BadResult (R := R) (Ds := Ds) (E := E) seed))
    (plain : ¬ key seed <+: bits) :
    ¬ ∀ seed, (keyedCodes A codesT key seed).Extends (codesT seed) :=
  fun extends_ => Restorer.Codes.not_extends_keyed read dirty plain (extends_ seed)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
