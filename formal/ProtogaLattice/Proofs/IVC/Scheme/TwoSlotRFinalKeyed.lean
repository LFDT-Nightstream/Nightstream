import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalMilestone

/-!
# Variant R: codes that hide breaking moves behind a key, and codes no harder than others

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`Restorer.Codes.Faithful` constrains what the decoder reads. It does not constrain what a
machine within a profile can find. From any codes and any string `K`, which may depend on
the seed because the codes do, read a move that is not clean only from a string with the
prefix `K`. The keyed codes are faithful wherever the codes are, and a machine that never
prints a string with the prefix `K` prints only families with no result in `Bad`. The bound
on the table game at the keyed codes is then a bound on the chance that a machine within
the profile prints the key, and no property of the game.

So the predicate `Faithful` does not make the bound on the table game a statement about
the game, and no predicate of the decoder alone is shown here to do so. What is shown is a
relation between two codes: `codes` extends `ref` when it has the view of `ref` and reads
every string that `ref` reads as the same move. Then every family printed at `ref` within a
profile is printed at `codes` by the same machine, and a bound on the table game at `codes`
is one at `ref`. Every codes extends itself. The keyed codes do not extend the codes they
are cut from, where those read a move that is not clean from a string without the key.

The milestone keeps its codes of the table game as a parameter, so it is a statement about
the game only at codes that are named. At the v1 sizes they are named: the proposition
`V1FinalMilestone` of `tests/V1R/TwoSlotRFinalHonest.lean` is the milestone at the
canonical codes `v1Codes`, with no codes of the table game among its parameters.

* `Codes.keyed`, `Codes.Faithful.keyed`, `Codes.keyed_move`: **the keyed codes are
  faithful**, and read a string without the key as a clean move only.
* `Codes.Extends`, `Codes.Extends.refl`, `Prints.of_extends`: codes that read what other
  codes read, and the class of a profile at them.
* `Codes.not_extends_keyed`: **the keyed codes do not extend the codes.**
* `keyedCodes`, `keyedCodes_faithful`, `keyed_table_zero`, `prints_keyedCodes`: the keyed
  codes of the table game meet the fourth premise of the milestone, make the bound on the
  table game a bound on printing the key, and keep the honest family in the class.
* `DirectCloseCompressedSound.of_extends`: **the bound on the table game at codes that
  extend `ref` is the bound at `ref`.**
* `not_extends_keyedCodes`: the keyed codes of the table game do not extend the codes.
-/

namespace ProtogaLattice.Compression.Game.Restorer

open ProtogaLattice.Protocols.IVC ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {T F α β : Type} {g : Game β}

open Classical in
/-- **Codes that read a move that is not clean only behind the key `K`.** A string with
the prefix `K` is read as the codes read the rest of it, and any other string is read as
the cut codes read it. -/
noncomputable def Codes.keyed (codes : Codes T F g α) (Bad : β → Prop) (K : List Bool) :
    Codes T F g α where
  view := codes.view
  move bits := if K <+: bits then codes.move (bits.drop K.length) else (codes.clean Bad).move bits

/-- **The keyed codes are faithful wherever the codes are**, for every key. -/
theorem Codes.Faithful.keyed {codes : Codes T F g α} {Q : Pos g → Prop}
    (faithful : codes.Faithful Q) (Bad : β → Prop) (K : List Bool) :
    (codes.keyed Bad K).Faithful Q := by
  obtain ⟨L, reads, told⟩ := faithful
  refine ⟨L, fun m on => ?_, told⟩
  obtain ⟨bits, read⟩ := reads m on
  refine ⟨K ++ bits, ?_⟩
  show (if K <+: K ++ bits then codes.move ((K ++ bits).drop K.length) else _) = _
  rw [ite_eq_left (List.prefix_append K bits), List.drop_left]
  exact read

/-- A string without the key is read as a clean move only. -/
theorem Codes.keyed_move {codes : Codes T F g α} {Bad : β → Prop} {K bits : List Bool}
    {m : Move T g α} (plain : ¬ K <+: bits) (read : (codes.keyed Bad K).move bits = some m) :
    m.Clean Bad := by
  have read' : (if K <+: bits then codes.move (bits.drop K.length)
      else (codes.clean Bad).move bits) = some m := read
  rw [ite_eq_right plain] at read'
  exact Codes.clean_move read'

/-- **The codes read what `ref` reads, from the same strings**: they have the view of
`ref`, and a string that `ref` reads as a move they read as that move. A machine that
prints a move at `ref` prints it at the codes with no translation. -/
def Codes.Extends (codes ref : Codes T F g α) : Prop :=
  codes.view = ref.view ∧ ∀ bits m, ref.move bits = some m → codes.move bits = some m

theorem Codes.Extends.refl (codes : Codes T F g α) : codes.Extends codes :=
  ⟨rfl, fun _ _ read => read⟩

/-- **A family printed at `ref` is printed at codes that extend `ref`**, by the same
machine within the same profile. -/
theorem Prints.of_extends {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    {profile : MachineProfile} {tape : ℕ} {codes ref : ∀ seed, Codes T F (g seed) α}
    {prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α}
    (extends_ : ∀ seed, (codes seed).Extends (ref seed))
    (prints : Prints profile tape ref prover) : Prints profile tape codes prover := by
  obtain ⟨fits, play, admitted, reads⟩ := prints
  refine ⟨fits, play, admitted, fun z r es m plays => ?_⟩
  rw [(extends_ (List.ofFn z)).1]
  exact (extends_ (List.ofFn z)).2 _ m (reads z r es m plays)

/-- **The keyed codes do not extend the codes** where the codes read a move that is not
clean from a string without the key. -/
theorem Codes.not_extends_keyed {codes : Codes T F g α} {Bad : β → Prop} {K bits : List Bool}
    {m : Move T g α} (read : codes.move bits = some m) (dirty : ¬ m.Clean Bad)
    (plain : ¬ K <+: bits) : ¬ (codes.keyed Bad K).Extends codes :=
  fun extends_ => dirty (Codes.keyed_move plain (extends_.2 bits m read))

end ProtogaLattice.Compression.Game.Restorer

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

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
  (S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E) (sized : Shown → Prop) {α' : Type}
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α')
  (key : List UInt8 → List Bool)

/-- **The codes of the table game keyed by a string for each seed.** -/
noncomputable def keyedCodes (seed : List UInt8) :
    Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α' :=
  (codesT seed).keyed (BadResult (R := R) (Ds := Ds) (E := E) seed) (key seed)

/-- **The fourth premise of the milestone holds at the keyed codes wherever it holds at the
codes**, for every key. -/
theorem keyedCodes_faithful
    (faithful : ∀ seed, (codesT seed).Faithful (FinalWithin S sized seed)) (seed : List UInt8) :
    (keyedCodes S codesT key seed).Faithful (FinalWithin S sized seed) :=
  (faithful seed).keyed _ _

/-- **At the keyed codes a machine that never prints a string with the seed's key prints
only families that the table game never accepts on a claim with no valid run**, whatever
the game. So the bound on the table game at the keyed codes is a bound on the chance that a
machine within the profile prints the key, and no property of the game. -/
theorem keyed_table_zero {tape : ℕ}
    (prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α')
    (play : Run (fun _ => 0))
    (reads : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool) es m,
      Restorer.Plays (prover (List.ofFn z) b) es m →
        (keyedCodes S codesT key (List.ofFn z)).move
          (play (extractorInput (extractorInput (seedBits (List.ofFn z)) (List.ofFn b))
            ((keyedCodes S codesT key (List.ofFn z)).view es)) Fin.elim0) = some m)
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
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α'}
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
    Restorer.Prints profile tape (keyedCodes S codesT key) prover := by
  classical
  refine ⟨fits, play, admitted, fun z b es m plays => ?_⟩
  show (if key (List.ofFn z) <+: _ then _ else ((codesT (List.ofFn z)).clean _).move _) = _
  rw [ite_eq_right (plain z _)]
  exact Option.bind_eq_some_iff.mpr ⟨m, reads z b es m plays, ite_eq_left (clean z b es m plays)⟩

variable {S codesT}

/-- **The bound on the table game at codes that extend `ref` is the bound at `ref`**, at
the same profile and the same errors: the class of the profile at the codes holds the class
at `ref`. -/
theorem DirectCloseCompressedSound.of_extends
    {ref : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α'} {attackT : MachineProfile} {ε : ℕ → ℝ}
    (extends_ : ∀ seed, (codesT seed).Extends (ref seed))
    (table : DirectCloseCompressedSound S codesT attackT ε) :
    DirectCloseCompressedSound S ref attackT ε :=
  fun tape prover n prints atMost =>
    table tape prover n (Restorer.Prints.of_extends extends_ prints) atMost

/-- **The keyed codes of the table game do not extend the codes** where, at some seed, the
codes read from a string without the key a final move at a path that is walked to an
accepted transcript with no valid run. -/
theorem not_extends_keyedCodes {seed : List UInt8} {bits : List Bool}
    {m : Restorer.Move (PermQuery (Block (ZMod q) rt cp)) (S seed).game α'}
    (read : (codesT seed).move bits = some m)
    (dirty : ¬ m.Clean (BadResult (R := R) (Ds := Ds) (E := E) seed))
    (plain : ¬ key seed <+: bits) :
    ¬ ∀ seed, (keyedCodes S codesT key seed).Extends (codesT seed) :=
  fun extends_ => Restorer.Codes.not_extends_keyed read dirty plain (extends_ seed)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
