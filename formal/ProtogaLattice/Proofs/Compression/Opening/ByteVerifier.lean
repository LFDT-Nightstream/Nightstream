import ProtogaLattice.Proofs.Compression.Opening.Instance
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedParts
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedRuns

/-!
# The final verifier of the two-slot direct close on bytes, and its conditional bound

Decision records: `paper/decisions/DR-052-two-slot-ivc-sound.md` and
`paper/decisions/DR-053-opening-argument-objects.md`, sections 6 and 8.

`Argued.directCloseFinalVerify` reads a list of field elements through a codec of the whole
committed game on one sponge, and takes its commitments, its key and its opening argument
as parameters. The verifier of this file reads bytes. Its commitments are the 32
coefficients of `OpeningInstance.Com`, its key is one key for every seed, and its opening
argument is the game of a list of steps. What no source fixes is one structure,
`OpeningInstance.Row`.

How the verifier runs. It refuses a string above a limit and decodes the rest with
`OpeningFinalProof.decode`. It runs the compiled game of the messages outside the opening
argument on the outer permutation. The last draw of that game is the session's 4 words
(`sessionGame`). It then runs `OpeningVerifier.verify` on the opening proof's bytes, on the
row's own channel, from the state after the session.

* `Game.erase_bind_pure`, `TGame.protocol_real_erase`,
  `DirectCloseCoin.Argued.fine_real_erase`: the committed game with its results forgotten
  reads the opening argument only through that argument with its results forgotten.
* `OpeningVerifier.grindBits`, `OpeningVerifier.drawCount`, `OpeningVerifier.game_drawsLe`:
  the proofs of work and the challenges of a list of steps.
* `TGame.protocol_real_winning`, `DirectCloseCoin.Argued.fine_winning`: the committed game
  can be won where the opening argument can be won at every view.
* `OpeningInstance.sessionProtocol`, `OpeningInstance.sessionShape`,
  `OpeningInstance.sessionShape_eq`, `OpeningInstance.sessionCodec`,
  `OpeningInstance.calls_sessionCodec`: **the outer protocol at a family of verdicts, and
  that one codec serves every family.** So the codec of the outer transcript does not
  depend on the opening proof's bytes.
* `OpeningInstance.Row`: **the parameters, each an interface.**
* `Row.format`, `Row.commitFirst`, `Row.commitMain`, `Row.argue`, `Row.protocol`,
  `Row.verdict`, `Row.outer`, `Row.outerCodec`: the objects of a row.
* `Row.Accepts`, `Row.verify`, `Row.verify_eq_true_iff`, `Row.verify_length`: **the final
  verifier on bytes**, and that every string it accepts is within the limit and is the
  encoding of a final proof.
* `Row.Break`, `Row.break_iff`, `Row.Accepting`: the event of the bound, and the property
  that the verifier accepts some string at every seed.
* `Row.calls`, `Row.calls_outer`, `Row.runs`, `Row.restorations`, `Row.restorations_le`,
  `Row.runsLe`: the numbers of the Fiat-Shamir hypothesis.
* `Row.ground`, `Row.ground_le`, `Row.ground_nonneg`: **the grinding term.**
* `Row.FiatShamir`: the Fiat-Shamir step of this verifier, a hypothesis.
* `Row.Reduction`, `Row.Reduction.terms`: the objects that the assumed statements name.
* `Row.byte_final_composition`: **the conditional end-to-end bound.**

What is not shown. Nothing here says that a row is the pinned verifier's: the steps, the
check, the channel, the commit maps, the tag, the codec and the elements are interfaces.
`Row.FiatShamir` is assumed. The opening verifier's calls on its own channel are not in
`Row.calls`.
-/

namespace ProtogaLattice.Compression

namespace Game

variable {α β : Type}

/-- **Forgetting the results after renaming them forgets the results.** -/
theorem erase_bind_pure (f : α → β) : ∀ g : Game α, (g.bind fun a => .pure (f a)).erase = g.erase
  | pure _ => rfl
  | draw C bad next => congrArg (draw C bad) (funext fun c => erase_bind_pure f (next c))
  | recv M next => congrArg (recv M) (funext fun m => erase_bind_pure f (next m))

end Game

namespace TGame

variable {Key V A Ts₀ Cs₀ P : Type}

/-- **The committed game of a game with public messages, with its results forgotten, reads
the opening argument only through that argument with its results forgotten.** -/
theorem protocol_real_erase (view : P → V) (check : Ts₀ → P → Option A) (key : Key)
    (argue argue' : Key → Cs₀ → P → Game Bool)
    (same : ∀ cs p, (argue key cs p).erase = (argue' key cs p).erase) :
    ∀ (g : TGame Ts₀ P) {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      ((g.protocol view check argue pt pc).real key cs).erase =
        ((g.protocol view check argue' pt pc).real key cs).erase := by
  intro g
  induction g with
  | pure p =>
      intro Ts Cs pt pc cs
      exact (Game.erase_bind_pure _ _).trans ((same (pc cs) p).trans
        (Game.erase_bind_pure _ _).symm)
  | draw C bad next ih =>
      intro Ts Cs pt pc cs
      exact congrArg (Game.draw C ∅) (funext fun c => ih c pt pc cs)
  | recv M next ih =>
      intro Ts Cs pt pc cs
      exact congrArg (Game.recv (M × PUnit)) (funext fun m => ih m.1 _ _ (cs, m.2))

end TGame

end ProtogaLattice.Compression

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin.Argued

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂)

/-- **The committed game with its results forgotten reads the opening argument only through
that argument with its results forgotten.** So the committed games of two opening arguments
that differ in their verdicts only have one shape, and one codec. -/
theorem fine_real_erase (key : Key) (argue argue' : Key → Com₁ → Com₂ → A.FineView → Game Bool)
    (same : ∀ c₁ c₂ v, (argue key c₁ c₂ v).erase = (argue' key c₁ c₂ v).erase) :
    ((A.fine sized commit₁ commit₂ argue).real key).erase =
      ((A.fine sized commit₁ commit₂ argue').real key).erase := by
  refine congrArg (Game.recv _) (funext fun m => ?_)
  obtain ⟨x₁, c₁⟩ := m
  show (((A.fineRest sized commit₂ argue x₁).real key ((), c₁))).erase =
    (((A.fineRest sized commit₂ argue' x₁).real key ((), c₁))).erase
  rcases x₁ with _ | x₁
  · rfl
  · refine congrArg (Game.draw _ ∅) (funext fun x => congrArg (Game.draw _ ∅)
      (funext fun point => congrArg (Game.recv _) (funext fun m₂ => ?_)))
    obtain ⟨x₂, c₂⟩ := m₂
    rcases x₂ with _ | x₂
    · rfl
    · exact congrArg (Game.draw _ ∅) (funext fun batch =>
        TGame.protocol_real_erase _ _ key _ _ (fun cs p => same _ _ _) _ _ _ _)

end DirectCloseCoin.Argued

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

namespace ProtogaLattice.Exec.IVC.Lane.OpeningVerifier

open ProtogaLattice.Compression

/-- The bits of each proof of work of a list of steps, in order. -/
def grindBits : List Step → List ℕ
  | [] => []
  | .recv _ :: rest => grindBits rest
  | .grind bits _ :: rest => bits :: grindBits rest
  | @Step.draw _ _ _ :: rest => grindBits rest

/-- The number of challenges of a list of steps. -/
def drawCount : List Step → ℕ
  | [] => 0
  | .recv _ :: rest => drawCount rest
  | .grind _ _ :: rest => drawCount rest
  | @Step.draw _ _ _ :: rest => drawCount rest + 1

/-- **A path of the game of a list of steps has as many draws as the list has challenges.** -/
theorem game_drawsLe : ∀ (steps : List Step) (bad : Bad steps) (check : Trace steps → Bool),
    (game steps bad check).DrawsLe (drawCount steps)
  | [], _, _ => trivial
  | .recv _ :: rest, bad, _ => fun m => game_drawsLe rest (bad m) _
  | .grind _ _ :: rest, bad, _ => fun m => game_drawsLe rest (bad m) _
  | @Step.draw _ _ _ :: rest, bad, _ =>
      ⟨Nat.succ_pos _, fun c => game_drawsLe rest (bad.2 c) _⟩

end ProtogaLattice.Exec.IVC.Lane.OpeningVerifier

namespace ProtogaLattice.Compression.TGame

variable {Key V A Ts₀ Cs₀ P : Type}

/-- **The committed game of a game with public messages can be won where the opening
argument can**, with the view of some public result. -/
theorem protocol_real_winning (view : P → V) (check : Ts₀ → P → Option A) (key : Key)
    (argue : Key → Cs₀ → P → Game Bool)
    (wins : ∀ cs p, (argue key cs p).CanEnsure (· = true)) :
    ∀ (g : TGame Ts₀ P) {Ts Cs : Type} (pt : Ts → Option Ts₀) (pc : Cs → Cs₀) (cs : Cs),
      ((g.protocol view check argue pt pc).real key cs).CanEnsure
        fun y => y.2 = true ∧ ∃ p, y.1 = view p := by
  intro g
  induction g with
  | pure p =>
      exact fun pt pc cs => (wins (pc cs) p).bind _ fun _ accepted => ⟨accepted, p, rfl⟩
  | draw C bad next ih => exact fun pt pc cs c => ih c pt pc cs
  | recv M next ih =>
      exact fun pt pc cs => ⟨(Classical.arbitrary M, PUnit.unit), ih _ _ _ (cs, PUnit.unit)⟩

end ProtogaLattice.Compression.TGame

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (A : S.Argued)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂)

/-- **The committed game can be won where the opening argument can be won at every view**,
at every clear part of the first table and every shown value within their bounds, with a
view that holds the statement of the clear part. No table is asked for. -/
theorem fine_winning (key : Key) (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool)
    (wins : ∀ c₁ c₂ v, (argue key c₁ c₂ v).CanEnsure (· = true))
    (x₁ : {x : A.Clear // A.ClearSized x}) (x₂ : {x : Shown // sized x}) :
    ((A.fine sized commit₁ commit₂ argue).real key).CanEnsure fun y =>
      y.2 = true ∧ FineView.statement A y.1 = some (A.fill x₁.1).statement := by
  refine ⟨(some x₁, Classical.arbitrary Com₁), fun x point =>
    ⟨(some x₂, Classical.arbitrary Com₂), fun batch => ?_⟩⟩
  exact (TGame.protocol_real_winning _ _ key _ (fun _ _ => wins _ _ _) _ _ _ _).mono
    fun y ⟨accepted, p, view⟩ => ⟨accepted, by rw [view]; rfl⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}

namespace OpeningInstance

variable {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) {Key : Type}

section Session

variable (commit₁ : ∀ seed, Key → Option (S seed).First → Com)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com)

/-- **The outer protocol of a seed at a family of verdicts**: the committed protocol of the
messages outside the opening argument, whose close is `sessionGame` at the verdict of the
key, the two commitments and the view. -/
noncomputable abbrev sessionProtocol
    (verdict : ∀ seed, Key → Com → Com → (A seed).FineView →
      (Fin 4 → CompressedPrefix.Field) → Bool) (seed : List UInt8) :
    Committed Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  Argued.finalProtocol A sized commit₁ commit₂
    (fun seed k c₁ c₂ v => sessionGame (verdict seed k c₁ c₂ v)) seed

/-- **The shape of the outer game of a seed**: the committed game of the outer protocol with
its results forgotten. It does not depend on the verdicts (`sessionShape_eq`). -/
noncomputable def sessionShape (k : Key) (seed : List UInt8) : Game Unit :=
  ((sessionProtocol A sized commit₁ commit₂ (fun _ _ _ _ _ _ => true) seed).real k).erase

/-- **The outer games of two families of verdicts have one shape.** -/
theorem sessionShape_eq
    (verdict : ∀ seed, Key → Com → Com → (A seed).FineView →
      (Fin 4 → CompressedPrefix.Field) → Bool) (k : Key) (seed : List UInt8) :
    sessionShape A sized commit₁ commit₂ k seed =
      ((sessionProtocol A sized commit₁ commit₂ verdict seed).real k).erase :=
  (A seed).fine_real_erase sized (commit₁ seed) (commit₂ seed) k _ _ fun _ _ _ => rfl

/-- **The codec of the outer game at a family of verdicts**, from a codec of the shape. -/
noncomputable def sessionCodec
    (verdict : ∀ seed, Key → Com → Com → (A seed).FineView →
      (Fin 4 → CompressedPrefix.Field) → Bool) (k : Key) (seed : List UInt8)
    (cod : Codec (ZMod q) (sessionShape A sized commit₁ commit₂ k seed)) :
    Codec (ZMod q) ((sessionProtocol A sized commit₁ commit₂ verdict seed).real k) :=
  Codec.unerase _ (sessionShape_eq A sized commit₁ commit₂ verdict k seed ▸ cod)

/-- **The compiled outer verifier makes the permutation calls of the shape's codec**, at
every family of verdicts. -/
theorem calls_sessionCodec
    (verdict : ∀ seed, Key → Com → Com → (A seed).FineView →
      (Fin 4 → CompressedPrefix.Field) → Bool) (k : Key) (seed : List UInt8)
    (cod : Codec (ZMod q) (sessionShape A sized commit₁ commit₂ k seed)) (rate : ℕ) :
    Game.calls ((sessionProtocol A sized commit₁ commit₂ verdict seed).real k)
        (sessionCodec A sized commit₁ commit₂ verdict k seed cod) rate =
      Game.calls (sessionShape A sized commit₁ commit₂ k seed) cod rate :=
  (callsFrom_unerase rate _ _ _).trans (calls_cast _ cod rate)

end Session

open OpeningVerifier OpeningFinalProof OpeningStream

/-- **The row of the direct close: everything about the final proof's bytes and their
verifier that no source fixes.** Each field is an interface. The Rust tree has no codec, no
schedule row, no grinding plan and no transcript for the two-slot direct close, and the
commit map is in the prover's crates, which were not read. A value of this structure is one
choice of them; the final verifier `Row.verify` is a definition from it.

The key and the commit maps.

* `Key`, `key`: the type of the opening argument's setup, and the one setup. It does not
  depend on the seed of the instance: Akita's setup seed is a constant
  (`akita-types/src/proof/setup.rs:220-226`).
* `Table₁`, `Table₂`, `table₁`, `table₂`: what the prover commits of the first message and
  of the main table at a seed.
* `commit₁`, `commit₂`: the commit maps, from the key and a table to the 32 coefficients of
  a commitment.

The opening argument.

* `steps`: the row's steps: the items of the opening proof, the proofs of work and the
  challenges, in the verifier's order.
* `bad`: the bad set of each challenge. The source defines none; they belong to the
  soundness proof of the opening argument.
* `check`: the opening verifier's final check of a transcript, on the key, the two
  commitments and the view.
* `State`, `channel`: the opening verifier's own transcript (at the pinned verifier, a
  Keccak duplex).
* `descriptor`: the instance descriptor that the opening transcript absorbs after the
  session, at a seed.
* `start`: the first state of the opening transcript, from the preamble of the session and
  the descriptor and from what the opening verifier absorbs of its public input.
* `sites`, `bits`, `covered`: the grinding plan: for each proof of work the number of values
  of its challenge, the bound on its bad values and its bits. The bits are those of the
  steps, and each site is covered at 128 bits (`OpeningVerifier.GrindCovers`), the planner's
  rule. The numbers of values and the bounds are the plan's own and are checked against
  nothing.

The bytes.

* `header`, `headerSize`, `kinds`, `kindsFit`, `shape`, `tables`, `first`, `main`,
  `slotsFit`, `nonResidue`: the fields of `OpeningFinalProof.Format` other than the items
  of the opening proof, which are those of the steps.

The outer transcript.

* `tag`: the capacity tag of the outer sponge at a seed. It is a function of the seed, and
  nothing here makes it read the seed: no source fixes the domain of the direct close's
  outer transcript.
* `codec`: the encoding of each message outside the opening argument into field elements
  and the decoding of each outer challenge, the session's 4 words included, as a codec of
  the outer game's shape.
* `elements`: the field elements that the outer transcript reads of a decoded final proof.
  Nothing here makes it read every byte of the proof. -/
structure Row (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop) where
  Key : Type
  key : Key
  Table₁ : Type
  Table₂ : Type
  table₁ : ∀ seed, Option (S seed).First → Table₁
  table₂ : ∀ seed, Option (S seed).Main → Table₂
  commit₁ : Key → Table₁ → Com
  commit₂ : Key → Table₂ → Com
  steps : List Step
  bad : ∀ seed, Key → Com → Com → (A seed).FineView → Bad steps
  check : ∀ seed, Key → Com → Com → (A seed).FineView → Trace steps → Bool
  State : Type
  channel : Channel State
  descriptor : List UInt8 → CompressedArgument.Bytes
  start : ∀ seed, CompressedArgument.Bytes → Key → Com → Com → (A seed).FineView → State
  sites : List (ℕ × ℕ × ℕ)
  bits : sites.map (fun site => site.2.2) = grindBits steps
  covered : ∀ site ∈ sites, 0 < site.1 ∧ GrindCovers site.1 site.2.1 site.2.2
  header : CompressedArgument.Bytes
  headerSize : header.length = 5
  kinds : ℕ
  kindsFit : kinds ≤ 8
  shape : SplitShape
  tables : ℕ
  first : CompressedProfile.Profile
  main : CompressedProfile.Profile
  slotsFit : maxBytes (slots steps) < Params.v1Modulus
  nonResidue : ℕ
  tag : List UInt8 → Fin cp → ZMod q
  codec : ∀ seed, Codec (ZMod q)
    (sessionShape A sized (commitFirst A table₁ commit₁) (commitMain A table₂ commit₂) key seed)
  elements : List UInt8 →
    FinalProof ⟨header, headerSize, kinds, kindsFit, shape, tables, first, main, slots steps,
      slotsFit, nonResidue⟩ → List (ZMod q)

namespace Row

variable {A sized} (P : Row A sized)

/-- The format of the final proof's bytes. -/
def format : Format :=
  ⟨P.header, P.headerSize, P.kinds, P.kindsFit, P.shape, P.tables, P.first, P.main,
    slots P.steps, P.slotsFit, P.nonResidue⟩

/-- `commit₁` of the final verifier: `OpeningInstance.commitFirst`. -/
abbrev commitFirst : ∀ seed, P.Key → Option (S seed).First → Com :=
  OpeningInstance.commitFirst A P.table₁ P.commit₁

/-- `commit₂` of the final verifier: `OpeningInstance.commitMain`. -/
abbrev commitMain : ∀ seed, P.Key → Option (S seed).Main → Com :=
  OpeningInstance.commitMain A P.table₂ P.commit₂

/-- `argue` of the committed game: `OpeningInstance.argueGame`, the interactive game of the
row's steps. -/
abbrev argue : ∀ seed, P.Key → Com → Com → (A seed).FineView → Game Bool :=
  argueGame A P.steps P.bad P.check

/-- **The committed protocol of a seed**: `OpeningInstance.openingProtocol` at the row. Its
committed game has the opening argument's challenges as moves. The opening assumption, the
lift and the Fiat-Shamir step name it. -/
noncomputable abbrev protocol (seed : List UInt8) :
    Committed P.Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  openingProtocol A sized P.table₁ P.commit₁ P.table₂ P.commit₂ P.steps P.bad P.check seed

/-- **The opening verifier's verdict on the bytes `o`**, at a seed, a key, two commitments,
a view and the 4 session words: `OpeningVerifier.verify` on the row's channel, from the
first state after the preamble of the words and the descriptor. -/
def verdict (o : CompressedArgument.Bytes) (seed : List UInt8) (k : P.Key) (c₁ c₂ : Com)
    (v : (A seed).FineView) (words : Fin 4 → CompressedPrefix.Field) : Bool :=
  OpeningVerifier.verify P.channel P.steps (P.check seed k c₁ c₂ v)
    (P.start seed (openingPreamble words (P.descriptor seed)) k c₁ c₂ v) o

/-- **The outer protocol of a seed at the opening bytes `o`**: the messages outside the
opening argument, then the squeeze of the session and the opening verifier's verdict on
`o`. -/
noncomputable abbrev outer (seed : List UInt8) (o : CompressedArgument.Bytes) :
    Committed P.Key (A seed).FineView ((R seed).CoinTranscript (Ds seed) E) :=
  sessionProtocol A sized P.commitFirst P.commitMain (P.verdict o) seed

/-- The codec of the outer game at the opening bytes `o`: the row's codec of the shape. -/
noncomputable def outerCodec (seed : List UInt8) (o : CompressedArgument.Bytes) :
    Codec (ZMod q) ((P.outer seed o).real (fixedKey P.key seed)) :=
  sessionCodec A sized P.commitFirst P.commitMain (P.verdict o) P.key seed (P.codec seed)

/-- **The final verifier accepts a byte string with a view**: the string has at most `limit`
bytes, and the verifier with two transcripts accepts it (`twoTranscriptAccepts`). The outer
transcript is the compiled game of `outer` on the permutation `σ`; the opening verifier runs
on its own channel from the session that the outer transcript squeezes. -/
def Accepts (limit : ℕ) (seed : List UInt8) : List UInt8 → (A seed).FineView → Prop :=
  withinLimit limit (twoTranscriptAccepts P.format (P.outer seed) (fixedKey P.key seed)
    (P.tag seed) (P.outerCodec seed) (answer σ) (P.elements seed))

open Classical in
/-- **The final verifier of the two-slot direct close, on bytes.** From the seed, a statement
and a byte string to a verdict. It refuses a string longer than `limit`. It decodes the
string as a final proof (`OpeningFinalProof.decode`), runs the outer game on the permutation
`σ` on the proof's elements, squeezes the session, and runs the opening verifier on the
opening proof's bytes on its own channel. It accepts when the opening verifier does and the
view holds the statement. -/
noncomputable def verify (limit : ℕ) (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (bytes : List UInt8) : Bool :=
  decide (∃ v, P.Accepts limit seed bytes v ∧
    DirectCloseCoin.Argued.FineView.statement (A seed) v = some stmt)

theorem verify_eq_true_iff (limit : ℕ) (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (bytes : List UInt8) :
    P.verify limit seed stmt bytes = true ↔
      ∃ v, P.Accepts limit seed bytes v ∧
        DirectCloseCoin.Argued.FineView.statement (A seed) v = some stmt := by
  classical
  exact decide_eq_true_iff

/-- **Every string that the final verifier accepts has at most `limit` bytes and is the
encoding of a final proof.** -/
theorem verify_length (limit : ℕ) (seed : List UInt8) (stmt : Claim (R seed).types Unit)
    (bytes : List UInt8) (accepted : P.verify limit seed stmt bytes = true) :
    bytes.length ≤ limit ∧ ∃ p, bytes = encode P.format p := by
  obtain ⟨v, ⟨short, two⟩, -⟩ := (P.verify_eq_true_iff limit seed stmt bytes).mp accepted
  exact ⟨short, (twoTranscriptAccepts_length _ _ _ _ _ _ _ _ _ two).1⟩

/-- **A machine's output is a byte string that the final verifier accepts for a statement
with no valid run of the application.** The output is the bits of the string. -/
def Break (limit : ℕ) (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ (bytes : List UInt8) (stmt : Claim (R seed).types Unit), output = seedBits bytes ∧
    P.verify limit seed stmt bytes = true ∧ (R seed).NoValidRun stmt

theorem break_iff (limit : ℕ) (seed : List UInt8) (output : List Bool) :
    P.Break limit seed output ↔
      ByteForged (P.Accepts limit) (Argued.FinalBad A) seed output := by
  constructor
  · rintro ⟨bytes, stmt, printed, verified, bad⟩
    obtain ⟨v, accepted, statement⟩ := (P.verify_eq_true_iff limit seed stmt bytes).mp verified
    exact ⟨bytes, printed, v, accepted, stmt, statement, bad⟩
  · rintro ⟨bytes, printed, v, accepted, stmt, statement, bad⟩
    exact ⟨bytes, stmt, printed,
      (P.verify_eq_true_iff limit seed stmt bytes).mpr ⟨v, accepted, statement⟩, bad⟩

/-- **The final verifier accepts some string at every 32-byte seed.** The verifier that
rejects everything does not have this. It asks nothing of the accepted statement. -/
def Accepting (limit : ℕ) : Prop :=
  ∀ z : Fin 32 → UInt8, ∃ (stmt : Claim (R (List.ofFn z)).types Unit) (bytes : List UInt8),
    P.verify limit (List.ofFn z) stmt bytes = true

/-- **The outer verifier's permutation calls**: the largest number, over the 32-byte seeds,
of calls of the compiled outer game on its longest path (`calls_outer`). The opening
verifier's calls on its own channel are not counted: `OpeningVerifier.Channel` has no
count. -/
noncomputable def calls : ℕ :=
  ⨆ z : Fin 32 → UInt8, Game.calls
    (sessionShape A sized P.commitFirst P.commitMain P.key (List.ofFn z)) (P.codec (List.ofFn z))
    rt

theorem calls_outer (z : Fin 32 → UInt8) (o : CompressedArgument.Bytes) :
    Game.calls ((P.outer (List.ofFn z) o).real (fixedKey P.key (List.ofFn z)))
      (P.outerCodec (List.ofFn z) o) rt ≤ P.calls :=
  (calls_sessionCodec A sized P.commitFirst P.commitMain (P.verdict o) P.key (List.ofFn z)
    (P.codec (List.ofFn z)) rt).le.trans
    (le_ciSup (f := fun z : Fin 32 → UInt8 => Game.calls
      (sessionShape A sized P.commitFirst P.commitMain P.key (List.ofFn z))
      (P.codec (List.ofFn z)) rt) (Set.finite_range _).bddAbove z)

/-- **The least bound on the runs of draws of the committed games** of the 32-byte seeds
(`Game.RunsLe`), the opening argument's challenges included. It is 0 where no number bounds
the runs. -/
noncomputable def runs : ℕ :=
  sInf {D | ∀ z : Fin 32 → UInt8,
    RunsLe D ((P.protocol (List.ofFn z)).real (fixedKey P.key (List.ofFn z))) 0}

/-- **The restorations at a number of queries**: `runs` times the queries plus the outer
verifier's calls. It has the form of the count of `Committed.final_uniform_le_sim`. That
theorem is about one sponge and does not give this number for the verifier with two
transcripts: here it is the number that the Fiat-Shamir hypothesis is stated at. -/
noncomputable def restorations (queries : ℕ) : ℕ :=
  P.runs * (queries + P.calls)

theorem restorations_le {D : ℕ}
    (bounded : ∀ z : Fin 32 → UInt8,
      RunsLe D ((P.protocol (List.ofFn z)).real (fixedKey P.key (List.ofFn z))) 0)
    (queries : ℕ) : P.restorations queries ≤ D * (queries + P.calls) :=
  Nat.mul_le_mul_right _ (Nat.sInf_le bounded)

/-- **The committed game of a seed has runs of at most `draws + 3` draws and the opening
argument's challenges**, where some pair of tables exists. The count is the draws of a
whole path, which a run does not exceed; it is not the least bound. -/
theorem runsLe {ε : ℝ} {draws : ℕ} (seed : List UInt8) (fits : (A seed).Fits ε draws)
    (tables : (S seed).First × (S seed).Main) :
    RunsLe (draws + 3 + drawCount P.steps)
      ((P.protocol seed).real (fixedKey P.key seed)) 0 :=
  Argued.final_runsLe P.commitFirst P.commitMain P.argue (fixedKey P.key) seed fits tables
    fun _ _ _ => game_drawsLe _ _ _

/-- **The grinding term at a number of hash calls**: `OpeningVerifier.groundCost` at the
row's sites. -/
noncomputable def ground (hashCalls : ℕ) : ℝ :=
  groundCost hashCalls P.sites

/-- **The grinding term is at most the hash calls times the row's proofs of work, over
`2^128`.** It is linear in the calls. -/
theorem ground_le (hashCalls : ℕ) :
    P.ground hashCalls ≤ hashCalls * (grindBits P.steps).length / 2 ^ 128 := by
  have length : P.sites.length = (grindBits P.steps).length := by
    rw [← P.bits, List.length_map]
  rw [← length]
  exact groundCost_le hashCalls P.sites P.covered

theorem ground_nonneg (hashCalls : ℕ) : 0 ≤ P.ground hashCalls := by
  unfold ground groundCost
  refine mul_nonneg (Nat.cast_nonneg _) (List.sum_nonneg fun x inside => ?_)
  obtain ⟨site, -, rfl⟩ := List.mem_map.mp inside
  positivity

/-- **The objects that the assumed statements name**, for a row: `Argued.Reduction` at the
committed protocol of the row. The output type and the codes of the committed game's
provers, the type of a solution, the relaxed openings, the predicate of a solution for a
key, the rewinding strategy and its tree size, the profiles of the two classes of printed
provers, the restorations of the table game's provers, the kernel term at each profile, the
bound of the table game at each number of restorations, and the five remaining error terms.
`fserr` is the Fiat-Shamir error outside the grinding term. -/
structure Reduction where
  α : Type
  Sol : Type
  codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((P.protocol seed).real (fixedKey P.key seed)) α
  rel : ∀ seed, (P.protocol seed).protocol.Relaxation
  Solves : P.Key → Sol → Prop
  strategy : PathExtractor P.protocol (fixedKey P.key) α Sol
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
provers**, with the Fiat-Shamir error outside the grinding term. -/
def Reduction.terms {P : Row A sized} (X : P.Reduction) (n : ℕ) : ErrorTerms :=
  ⟨X.slack, X.fserr, X.εopen, X.δsetup, X.kernel X.attackC n, X.table X.tableRestorations,
    X.lifterr⟩

variable {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((P.protocol seed).real (fixedKey P.key seed)) α)

/-- **The Fiat-Shamir step of the final verifier on bytes**: `fiat_shamir_two_transcripts`
at the row, with the outer transcript on the permutation `σ` and the opening verifier on
the row's channel. A hypothesis. -/
def FiatShamir (limit : ℕ) (attack attackC : MachineProfile) (n : ℕ) (slack fserr : ℝ) :
    Prop :=
  fiat_shamir_two_transcripts P.protocol (fixedKey P.key) P.format P.outer P.tag P.outerCodec
    (answer σ) P.elements limit (Argued.FinalBad A) codes attack attackC n slack fserr

variable (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp))
    (Block (ZMod q) rt cp) (A seed).game α')
  (rel : ∀ seed, (P.protocol seed).protocol.Relaxation) (Solves : P.Key → Sol → Prop)
  (strategy : PathExtractor P.protocol (fixedKey P.key) α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The conditional end-to-end bound for the final verifier on bytes.** It is
`Argued.direct_close_final_composition` with the verifier of `Row.verify` in place of the
verifier of field elements: the event is `Row.Break`, and the Fiat-Shamir step is
`Row.FiatShamir`, the step of the verifier with two transcripts. The bound on the table
game, the opening assumption and the lift are as there, at the committed protocol of the
row. The proof is `byte_composition`. -/
theorem byte_final_composition (limit : ℕ) {n m tree draws : ℕ}
    {slack fserr εopen δsetup lifterr ε₀ : ℝ} {ε : ℕ → ℝ}
    (table : TableGameSound (fun seed => (A seed).game) codesT attackT σ ε)
    (opening : two_checkpoint_opening_assumption P.protocol (fixedKey P.key)
      (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy)
    (fs : P.FiatShamir codes limit attack attackC n slack fserr)
    (lift : explained_path_lift P.protocol (fixedKey P.key) (fun _ : Unit => answer σ) rel
      strategy (fun seed => (A seed).game)
      (fun seed T => (R seed).NoValidRun T.close.claim.statement) codes codesT attackC attackT
      n m lifterr)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (P.Break limit) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate (draws + 3) ε₀) n := by
  have event : P.Break limit = ByteForged (P.Accepts limit) (Argued.FinalBad A) :=
    funext fun seed => funext fun output => propext (P.break_iff limit seed output)
  rw [event]
  refine byte_composition fs opening
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).shell.nonneg)
    (fun seed => (A seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => (A seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed) (hlt seed)
      x first)
    lift (fun tape prover prints atMost => table tape prover m prints atMost) ?_ bits Adv
    admitted
  rintro seed z y explained ⟨c, statement, bad⟩
  rw [(A seed).fine_explained_statement _ _ _ _ (rel seed) (fixedKey P.key seed) z y explained]
    at statement
  obtain rfl := Option.some.inj statement
  exact bad

end Row

end OpeningInstance

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
