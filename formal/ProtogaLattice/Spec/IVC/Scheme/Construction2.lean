import ProtogaLattice.Spec.FPrime.Transition
import Mathlib.Data.Fintype.Prod
import Mathlib.Basic.Real.Basic

/-!
# HyperNova's Construction 2 for one function, and DR-018's knowledge statement

Decision record: `paper/decisions/DR-018-recursive-verifier.md`, items 1 and 5. HyperNova
(Kothapalli and Setty), Section 6.3, Construction 2, and Appendix H.3, Lemma 18. DR-018's
Lemma 17 adapts reverse extraction for one function `F` in place of `ℓ` functions and a program
counter. Adapted from SuperNeo's
`NightstreamFPrime/Spec/HyperNova/Construction2/Paper.lean` and
`Spec/HyperNova/NonInteractiveMultiFold.lean`, and from the reverse extraction of its
`Export/Stage1/HyperNovaVisitedSecurity.lean` (nightstream-fprime at `9e59fd5`, Apache-2.0; see
`NOTICE`). Generic in the types of `Types`:

* `Scheme`: the verifier key `vk`, the fold verifier `NIFS.V`, which also reads how many folds the
  running instance has taken, the default running instance `u_⊥`, the application as a step `F`
  and a validity check `valid z ω` beside it, the state hash, and `out`, the part of a fresh
  instance that the next step checks against the hash. An application given as a block of rows is
  a relation, not a function, so `valid` carries what its rows check.
* `Scheme.ValidRun z ws`: each witness of `ws` is valid at the state before it, from `z`, the state
  advancing by `F`.
* `Scheme.Transition`: what the augmented function `F'` checks at step `i` (Construction 2, steps 2
  to 5): `ω_i` valid at `z_i`, `z_{i+1} = F(z_i, ω_i)` and
  `x = hash(vk, i + 1, z_0, z_{i+1}, U_{i+1})`, then the base case `i = 0` with `z_i = z_0` and
  `U_1 = u_⊥`, or a later step where `u_i` carries `hash(vk, i, z_0, z_i, U_i)` and `NIFS.V` folds
  `u_i` into `U_i`, after `i − 1` folds, to `U_{i+1}`.
* `FinalProof P`: `U_n`, `u_n`, the fold proof and the decider's part, of type `P`. DR-018's is
  the witness of `U_{n+1}`. A compressed final proof's is the result of the argument's
  experiment (DR-028).
* `Scheme.Accepts`: DR-018's final verifier. After `n ≥ 1` steps it checks that `u_n` carries
  `hash(vk, n, z_0, z_n, U_n)`, folds `u_n` into `U_n` itself and runs the decider `decide` on the
  result and the proof's decider part, so it decides one relation, the running instances'. After
  `0` steps it accepts exactly `z_n = z_0`.
* `Scheme.AcceptsSplit`: Construction 2's own final verifier, which decides `U_n` and `u_n`
  separately and reads no fold proof. DR-033's compressed final proof is one (item 6): its
  argument proves the last fresh instance and `U_n`, so it has no last fold.
* `Relations`: the running relation after `k` folds and the fresh relation, how a fresh witness
  reads as `F'`'s input and output, and what breaks an assumption (in v1, a Module-SIS solution). `CircuitSound`: `F'`'s relation
  implies its transition, and the fresh instance carries `F'`'s output.
* `Assumption1`: the fold's knowledge soundness (HyperNova's Assumption 1, Definition 7), over a
  uniform tape and uniform extractor coins of finite nonempty types: every admitted adversary has an
  efficient extractor that fails on a share of at most `ε`. Admission and efficiency are abstract,
  meant as expected polynomial time, as in SuperNeo; Lean has no model of running time. Without
  them the assumption says nothing: an unbounded extractor can always find some short kernel vector.
* `Pending`, `Stage`, `Stage.next`, `Chain`: Lemma 17's reverse extraction. It starts from the fold
  of `u_n` into `U_n`, with `U_{n+1}`'s witness read from the decider part by the decider's
  extractor (`Pending.start`). A stage holds, on each tape, the fold still to extract from or the
  finished extraction. The next stage runs an extractor on the pending fold, reads the fresh
  witness as `F'` at the step before, and either finishes with a break, a collision of the hash or
  the base case, or moves to the fold one step down. A final proof decided before its last fold
  starts one stage later, from its decider's witnesses of `U_n` and `u_n` (`Pending.startSplit`).
* `DeciderSound`: on at most a `δ` share of an adversary's tapes the decider accepts a claim that
  the extractor's witness of `U_{n+1}` does not open in the running relation. DR-018's final check
  on a witness in the clear has `δ = 0` for every adversary. DR-028's compressed final proof has
  the argument's error for each prover of its state-restoration experiment, whose draws are the
  tape (`Spec.IVC.Scheme.Experiment`).
* `Scheme.KnowledgeSound`: Lemma 17's statement for this construction. Under `Assumption1` with
  error `ε`, `CircuitSound` and admitted stages (`Closed`), every admitted adversary whose decider
  is sound with error `δ` and whose claims take at most `n` steps leaves, after `n` stages with
  efficient extractors, a share of at most `n ε + δ` of accepted claims without the witnesses
  `ω_0, …, ω_{n−1}` of a valid run from `z_0` to `z_n`, a collision of the hash or a break.
  HyperNova's `negl(λ)` is `ε`, and a collision is an output, not an assumption.
* `DeciderSoundSplit`, `Scheme.KnowledgeSoundSplit`: the same for `AcceptsSplit`, whose decider's
  extractor gives the witnesses of `U_n` and `u_n`. Claims of at most `n + 1` steps leave, after `n`
  stages, a share of at most `n ε + δ`.
* `Scheme.Complete`: an honest prover's final proof is accepted for every valid run of at most
  `cap` steps.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset

variable (T : Types)

/-- DR-018's final proof after `n ≥ 1` steps: `U_n`, `u_n`, the fold proof `π_n` and the decider's
part, of type `P`, which shows `U_{n+1}` in the running relation: DR-018's is the witness of
`U_{n+1}`, and a compressed final proof's is the result of the argument's experiment. -/
structure FinalProof (P : Type) where
  running : T.Running
  fresh : T.Fresh
  proof : T.Proof
  decider : P

/-- What the verifier is asked: `n` steps from `z_0` reach `z_n`, with a final proof, none after
`0` steps. -/
structure Claim (P : Type) where
  steps : ℕ
  z0 : T.State
  zn : T.State
  proof : Option (FinalProof T P)

/-- The relations: running instances that have taken `k` folds with their witnesses, fresh
instances with theirs, how a fresh witness reads as `F'`'s input and output, and what breaks an
assumption. The running relation depends on `k` because each fold extracted backwards loosens the
witness's bound: in v1 by `T (b − 1)`. -/
structure Relations where
  running : ℕ → T.Running → T.RunningWitness → Prop
  fresh : T.Fresh → T.FreshWitness → Prop
  read : T.FreshWitness → Input T × Output T
  breaks : T.Break → Prop

variable {T}

namespace Scheme

variable (S : Scheme T)

/-- `ω_0, …, ω_{n−1}` are valid along the run from `z`: each at the state before it, the state
advancing by `F`. -/
def ValidRun : T.State → List T.Witness → Prop
  | _, [] => True
  | z, ω :: ωs => S.valid z ω ∧ ValidRun (S.step z ω) ωs

/-- The augmented transition fixes the output: `z_{i+1}` is `F`'s, `U_{i+1}` is `u_⊥` or the fold's,
and `x` hashes them. -/
theorem transition_unique {inp : Input T} {out out' : Output T} (h : S.Transition inp out)
    (h' : S.Transition inp out') : out = out' := by
  obtain ⟨-, hz, hx, hc⟩ := h
  obtain ⟨-, hz', hx', hc'⟩ := h'
  have hU : out.runningNext = out'.runningNext := by
    rcases hc with ⟨h0, _, hd⟩ | ⟨hp, _, hv⟩ <;> rcases hc' with ⟨h0', _, hd'⟩ | ⟨hp', _, hv'⟩
    · rw [hd, hd']
    · omega
    · omega
    · exact Option.some_injective _ (hv.symm.trans hv')
  have hzN : out.zNext = out'.zNext := hz.trans hz'.symm
  obtain ⟨zN, U, x⟩ := out
  obtain ⟨zN', U', x'⟩ := out'
  simp only at hzN hU
  subst hzN hU
  simp only [Output.mk.injEq, true_and]
  exact hx.trans hx'.symm

/-- DR-018's final verifier, with `decide n` the decider on an accumulator that has taken `n`
folds: after `0` steps, `z_n = z_0` and no proof; after `n ≥ 1`, `u_n` carries
`hash(vk, n, z_0, z_n, U_n)`, `NIFS.V` folds `u_n` into `U_n` after `n − 1` folds, and the decider
accepts the result with the proof's decider part. -/
def Accepts {P : Type} (decide : ℕ → T.Running → P → Prop) (c : Claim T P) : Prop :=
  match c.proof with
  | none => c.steps = 0 ∧ c.zn = c.z0
  | some p =>
    0 < c.steps ∧ S.out p.fresh = S.hash ⟨S.key, c.steps, c.z0, c.zn, p.running⟩ ∧
      ∃ U, S.verify S.key (c.steps - 1) p.running p.fresh p.proof = some U ∧
        decide c.steps U p.decider

/-- Construction 2's own final verifier, with `decide n` the decider on `U_n`, which has taken
`n − 1` folds, and `u_n`: after `0` steps, `z_n = z_0` and no proof; after `n ≥ 1`, `u_n` carries
`hash(vk, n, z_0, z_n, U_n)` and the decider accepts `U_n` and `u_n` with the proof's decider part.
It reads no fold proof. -/
def AcceptsSplit {P : Type} (decide : ℕ → T.Running → T.Fresh → P → Prop) (c : Claim T P) : Prop :=
  match c.proof with
  | none => c.steps = 0 ∧ c.zn = c.z0
  | some p =>
    0 < c.steps ∧ S.out p.fresh = S.hash ⟨S.key, c.steps, c.z0, c.zn, p.running⟩ ∧
      decide c.steps p.running p.fresh p.decider

/-- An honest prover is complete for valid runs of at most `cap` steps: from any start and
witnesses `ω_0, …, ω_{n−1}` valid along the run with `n ≤ cap`, its final proof is accepted for
the claim that the `n` steps reach `F^n(z_0)`. -/
def Complete {P : Type} (decide : ℕ → T.Running → P → Prop)
    (prove : T.State → List T.Witness → Option (FinalProof T P)) (cap : ℕ) : Prop :=
  ∀ z0 ws, S.ValidRun z0 ws → ws.length ≤ cap →
    S.Accepts decide ⟨ws.length, z0, ws.foldl S.step z0, prove z0 ws⟩

/-- `F'`'s relation implies its transition: a fresh witness reads as an input and output of `F'`
that satisfy `Transition`, and the fresh instance carries the output. -/
def CircuitSound (R : Relations T) : Prop :=
  ∀ u w, R.fresh u w → S.Transition (R.read w).1 (R.read w).2 ∧ S.out u = (R.read w).2.x

end Scheme

/-! ## The fold's knowledge soundness -/

/-- A fold to extract from: the folds the running instance has taken, the running and fresh
instances, the proof, and the folded instance with a witness. -/
structure FoldClaim (T : Types) where
  folds : ℕ
  running : T.Running
  fresh : T.Fresh
  proof : T.Proof
  folded : T.Running
  witness : T.RunningWitness

namespace FoldClaim

variable (S : Scheme T) (R : Relations T)

/-- `NIFS.V` accepts the fold with the folded instance, and the witness opens it after
`folds + 1` folds. -/
def Accepted (c : FoldClaim T) : Prop :=
  S.verify S.key c.folds c.running c.fresh c.proof = some c.folded ∧
    R.running (c.folds + 1) c.folded c.witness

/-- An extractor's output is the witnesses of both instances, the running one's after `folds`
folds, or a break. -/
def Extracted (c : FoldClaim T) : T.RunningWitness × T.FreshWitness ⊕ T.Break → Prop
  | .inl (W, w) => R.running c.folds c.running W ∧ R.fresh c.fresh w
  | .inr b => R.breaks b

end FoldClaim

/-- An adversary against the fold (HyperNova Definition 7, with the setup fixed): a uniform tape of
a finite nonempty type, and on each tape a fold claim or none. -/
structure NifsAdversary (T : Types) where
  Tape : Type
  [fintype : Fintype Tape]
  [nonempty : Nonempty Tape]
  claim : Tape → Option (FoldClaim T)

/-- An extractor for it: uniform coins of a finite nonempty type, and on each tape and coins the
witnesses of both instances or a break. The coins are nonempty: on an empty type there is no
uniform distribution, and every count would be `0`. -/
structure NifsExtractor (A : NifsAdversary T) where
  Coins : Type
  [fintype : Fintype Coins]
  [nonempty : Nonempty Coins]
  run : A.Tape → Coins → T.RunningWitness × T.FreshWitness ⊕ T.Break

attribute [instance] NifsAdversary.fintype NifsAdversary.nonempty NifsExtractor.fintype
  NifsExtractor.nonempty

open Classical in
/-- The tapes and coins on which the adversary's claim is accepted and the extractor's output is
neither the witnesses of both instances nor a break. -/
noncomputable def NifsExtractor.failures (S : Scheme T) (R : Relations T) {A : NifsAdversary T}
    (E : NifsExtractor A) : Finset (A.Tape × E.Coins) :=
  univ.filter fun d =>
    ∃ c, A.claim d.1 = some c ∧ c.Accepted S R ∧ ¬ c.Extracted R (E.run d.1 d.2)

/-- HyperNova's Assumption 1 (Definition 7) for the scheme's fold, with error `ε` in place of
`negl(λ)`: every admitted adversary has an efficient extractor that fails on at most an `ε` share
of its tapes and coins. -/
def Assumption1 (S : Scheme T) (R : Relations T) (Admitted : NifsAdversary T → Prop)
    (Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop) (ε : ℝ) : Prop :=
  ∀ A, Admitted A → ∃ E : NifsExtractor A, Efficient A E ∧
    ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (A.Tape × E.Coins)

/-! ## Lemma 17's reverse extraction -/

/-- The extraction's result: the application's witnesses `ω_0, …, ω_{n−1}`, two hash inputs, or a
break. -/
inductive Extraction (T : Types)
  | history (ws : List T.Witness)
  | collision (a b : HashInput T)
  | broken (b : T.Break)

/-- A result is valid for a claim when it is the witnesses of a valid run of the claim's length
from `z_0` to `z_n`, two different inputs with one hash, or a break. -/
def Extraction.Valid {P : Type} (S : Scheme T) (R : Relations T) (c : Claim T P) :
    Extraction T → Prop
  | .history ws => ws.length = c.steps ∧ S.ValidRun c.z0 ws ∧ ws.foldl S.step c.z0 = c.zn
  | .collision a b => a ≠ b ∧ S.hash a = S.hash b
  | .broken b => R.breaks b

/-- Where the reverse extraction is on one tape. `fold i z0 zi ws c`: the fold claim `c` folds `u_i`
into `U_i`, after `i ≥ 1` steps, `u_i` must carry `hash(vk, i, z_0, z_i, U_i)` with `U_i` the
claim's running instance, and `ws` holds `ω_i, …, ω_{n−1}`. `done e`: finished with `e`. -/
inductive Pending (T : Types)
  | fold (i : ℕ) (z0 zi : T.State) (ws : List T.Witness) (c : FoldClaim T)
  | done (e : Extraction T)

namespace Pending

variable (S : Scheme T) (R : Relations T)

/-- The start, from a claim whose final proof carries the decider part `p`, with the decider's
extractor `ext`: with a final proof that `NIFS.V` accepts, the fold of `u_n` into `U_n` at step
`n`, with `U_{n+1}`'s witness `ext n U_{n+1} p`; otherwise nothing to extract. -/
def start {P : Type} (ext : ℕ → T.Running → P → T.RunningWitness) (c : Claim T P) : Pending T :=
  match c.proof with
  | none => .done (.history [])
  | some p =>
    match S.verify S.key (c.steps - 1) p.running p.fresh p.proof with
    | some U => .fold c.steps c.z0 c.zn []
        ⟨c.steps - 1, p.running, p.fresh, p.proof, U, ext c.steps U p.decider⟩
    | none => .done (.history [])

/-- One stage on one tape, given the extractor's output for the pending fold. A break ends it.
Otherwise the fresh witness of `u_i` reads as `F'`'s input and output at step `i − 1`. If `F'`'s
output preimage is not `(vk, i, z_0, z_i, U_i)` with the scheme's key, the two preimages end it.
Otherwise `ω_{i−1}`
joins the witnesses, and the base case ends it, while a later step leaves the fold of `u_{i−1}` into
`U_{i−1}`, whose result is `U_i` with the extracted witness. -/
def advance : Pending T → T.RunningWitness × T.FreshWitness ⊕ T.Break → Pending T
  | .done e, _ => .done e
  | .fold _ _ _ _ _, .inr b => .done (.broken b)
  | .fold i z0 zi ws c, .inl (W, w) =>
    let inp := (R.read w).1
    let out := (R.read w).2
    haveI := S.decEq
    if inp.next out = ⟨S.key, i, z0, zi, c.running⟩ then
      if inp.iteration = 0 then .done (.history (inp.witness :: ws))
      else .fold inp.iteration z0 inp.zi (inp.witness :: ws)
        ⟨inp.iteration - 1, inp.running, inp.fresh, inp.proof, c.running, W⟩
    else .done (.collision ⟨S.key, i, z0, zi, c.running⟩ (inp.next out))

/-- The start of a final proof decided before its last fold, with the decider's extractor `ext`
of the witnesses of `U_n` and `u_n`: the fold of `u_n` into `U_n` at step `n`, advanced on them as
a stage advances on the fold's extractor. The fold proof and the folded instance are not read. -/
def startSplit {P : Type} (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness)
    (c : Claim T P) : Pending T :=
  match c.proof with
  | none => .done (.history [])
  | some p =>
    (Pending.fold c.steps c.z0 c.zn [] ⟨c.steps - 1, p.running, p.fresh, p.proof, p.running,
      (ext c.steps p.running p.fresh p.decider).1⟩).advance S R
      (.inl ((ext c.steps p.running p.fresh p.decider).1, (ext c.steps p.running p.fresh p.decider).2))

/-- A finished extraction is valid for the claim; a pending fold is not. -/
def Valid {P : Type} (c : Claim T P) : Pending T → Prop
  | .done e => e.Valid S R c
  | .fold .. => False

end Pending

/-- An IVC adversary: a uniform tape of a finite nonempty type, and on each tape a claim whose final
proof carries a decider part of type `P`. -/
structure Adversary (T : Types) (P : Type) where
  Tape : Type
  [fintype : Fintype Tape]
  [nonempty : Nonempty Tape]
  claim : Tape → Claim T P

/-- A stage of the reverse extraction: a uniform tape of a finite nonempty type, the adversary's
claim on it, and where the extraction is. -/
structure Stage (T : Types) (P : Type) where
  Tape : Type
  [fintype : Fintype Tape]
  [nonempty : Nonempty Tape]
  claim : Tape → Claim T P
  pending : Tape → Pending T

attribute [instance] Adversary.fintype Adversary.nonempty Stage.fintype Stage.nonempty

namespace Stage

variable (S : Scheme T) (R : Relations T) {P : Type}

/-- The stage's adversary against the fold: the pending fold claim on each tape. -/
def nifs (st : Stage T P) : NifsAdversary T where
  Tape := st.Tape
  claim t := match st.pending t with
    | .fold _ _ _ _ c => some c
    | .done _ => none

/-- The next stage, with the extractor `E`: its tape adds `E`'s coins, and each tape advances on
`E`'s output. -/
def next (st : Stage T P) (E : NifsExtractor st.nifs) : Stage T P where
  Tape := st.Tape × E.Coins
  claim d := st.claim d.1
  pending d := (st.pending d.1).advance S R (E.run d.1 d.2)

open Classical in
/-- The tapes whose claim meets the acceptance `acc` and whose extraction is not finished and
valid. -/
noncomputable def failuresOf (acc : Claim T P → Prop) (st : Stage T P) : Finset st.Tape :=
  univ.filter fun t => acc (st.claim t) ∧ ¬ (st.pending t).Valid S R (st.claim t)

/-- The tapes whose claim `Accepts` accepts and whose extraction is not finished and valid. -/
noncomputable def failures (decide : ℕ → T.Running → P → Prop) (st : Stage T P) :
    Finset st.Tape :=
  st.failuresOf S R (S.Accepts decide)

end Stage

/-- The first stage of an IVC adversary: its tape and claim, from `Pending.start` with the
decider's extractor `ext`. -/
def Adversary.stage {P : Type} (S : Scheme T) (ext : ℕ → T.Running → P → T.RunningWitness)
    (A : Adversary T P) : Stage T P where
  Tape := A.Tape
  claim := A.claim
  pending t := Pending.start S ext (A.claim t)

/-- The first stage of an IVC adversary whose final proofs are decided before their last fold:
its tape and claim, from `Pending.startSplit` with the decider's extractor `ext`. -/
def Adversary.stageSplit {P : Type} (S : Scheme T) (R : Relations T)
    (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness) (A : Adversary T P) :
    Stage T P where
  Tape := A.Tape
  claim := A.claim
  pending t := Pending.startSplit S R ext (A.claim t)

/-- `k` stages of the reverse extraction from `st`, each with its extractor. -/
inductive Chain {P : Type} (S : Scheme T) (R : Relations T) : Stage T P → ℕ → Type 1
  | nil (st : Stage T P) : Chain S R st 0
  | cons (st : Stage T P) (E : NifsExtractor st.nifs) {k : ℕ}
      (rest : Chain S R (st.next S R E) k) : Chain S R st (k + 1)

namespace Chain

variable {P : Type} {S : Scheme T} {R : Relations T}

/-- The last stage. -/
def last : {st : Stage T P} → {k : ℕ} → Chain S R st k → Stage T P
  | st, _, .nil _ => st
  | _, _, .cons _ _ rest => rest.last

/-- Every extractor of the chain is efficient for its stage's adversary. -/
def Efficient (Eff : (A : NifsAdversary T) → NifsExtractor A → Prop) :
    {st : Stage T P} → {k : ℕ} → Chain S R st k → Prop
  | _, _, .nil _ => True
  | st, _, .cons _ E rest => Eff st.nifs E ∧ rest.Efficient Eff

end Chain

/-- Lemma 17's composition premise: admitted stages give admitted fold adversaries, and an
efficient extractor keeps the next stage admitted. -/
structure Closed {P : Type} (S : Scheme T) (R : Relations T) (Admitted : NifsAdversary T → Prop)
    (StageAdmitted : Stage T P → Prop)
    (Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop) : Prop where
  nifs : ∀ st, StageAdmitted st → Admitted st.nifs
  next : ∀ st (E : NifsExtractor st.nifs), StageAdmitted st → Efficient st.nifs E →
    StageAdmitted (st.next S R E)

open Classical in
/-- The decider `decide` with the extractor `ext` is sound for the adversary `A` with error `δ`: on at
most a `δ` share of `A`'s tapes the decider accepts the claim while the claim is not accepted with
`ext`'s witness of `U_{n+1}` in the running relation. A final check on a witness in the clear that
implies the running relation has `δ = 0` for every adversary. A compressed final proof's decider
has the argument's error when `A`'s tape is the draws of the argument's state-restoration
experiment against one prover (`Spec.IVC.Scheme.Experiment`). -/
def DeciderSound {P : Type} (S : Scheme T) (R : Relations T) (decide : ℕ → T.Running → P → Prop)
    (ext : ℕ → T.Running → P → T.RunningWitness) (A : Adversary T P) (δ : ℝ) : Prop :=
  ((univ.filter fun t => S.Accepts decide (A.claim t) ∧
      ¬ S.Accepts (fun n U p => R.running n U (ext n U p)) (A.claim t)).card : ℝ) ≤
    δ * Fintype.card A.Tape

/-- Lemma 17's statement for DR-018's construction with a decider and its extractor: under
`Assumption1` with error `ε`, `CircuitSound` and `Closed`, every admitted IVC adversary whose
decider is sound with error `δ` (`DeciderSound`) and whose claims take at most `n` steps has `n`
stages of efficient extractors after which at most an `n ε + δ` share of its tapes and coins carry
an accepted claim without a valid extraction: the witnesses of a valid run from `z_0` to `z_n`, two
preimages with one hash, or a break. The extraction starts from `ext`'s witness of `U_{n+1}`. -/
def Scheme.KnowledgeSound {P : Type} (S : Scheme T) (R : Relations T)
    (decide : ℕ → T.Running → P → Prop) (ext : ℕ → T.Running → P → T.RunningWitness)
    (Admitted : NifsAdversary T → Prop) (StageAdmitted : Stage T P → Prop)
    (Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop) (ε δ : ℝ) : Prop :=
  Assumption1 S R Admitted Efficient ε → S.CircuitSound R →
    Closed S R Admitted StageAdmitted Efficient →
    ∀ (A : Adversary T P) (n : ℕ), DeciderSound S R decide ext A δ →
      StageAdmitted (A.stage S ext) → (∀ t, (A.claim t).steps ≤ n) →
      ∃ ch : Chain S R (A.stage S ext) n, ch.Efficient Efficient ∧
        ((ch.last.failures S R decide).card : ℝ) ≤ (n * ε + δ) * Fintype.card ch.last.Tape

open Classical in
/-- The split decider `decide` with the extractor `ext` of the witnesses of `U_n` and `u_n` is sound
for the adversary `A` with error `δ`: on at most a `δ` share of `A`'s tapes `AcceptsSplit` accepts
the claim while `ext`'s witnesses do not open `U_n` in the running relation after `n − 1` folds and
`u_n` in the fresh relation. -/
def DeciderSoundSplit {P : Type} (S : Scheme T) (R : Relations T)
    (decide : ℕ → T.Running → T.Fresh → P → Prop)
    (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness) (A : Adversary T P)
    (δ : ℝ) : Prop :=
  ((univ.filter fun t => S.AcceptsSplit decide (A.claim t) ∧
      ¬ S.AcceptsSplit (fun n U u p => R.running (n - 1) U (ext n U u p).1 ∧
        R.fresh u (ext n U u p).2) (A.claim t)).card : ℝ) ≤
    δ * Fintype.card A.Tape

/-- Lemma 17's statement for Construction 2's own verifier, which decides `U_n` and `u_n`
separately (`AcceptsSplit`): under `Assumption1` with error `ε`, `CircuitSound` and `Closed`, every
admitted IVC adversary whose split decider is sound with error `δ` and whose claims take at most
`n + 1` steps has `n` stages of efficient extractors after which at most an `n ε + δ` share of its
tapes and coins carry an accepted claim without a valid extraction. The extraction starts from
`ext`'s witnesses of `U_n` and `u_n`, one stage below DR-018's. -/
def Scheme.KnowledgeSoundSplit {P : Type} (S : Scheme T) (R : Relations T)
    (decide : ℕ → T.Running → T.Fresh → P → Prop)
    (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness)
    (Admitted : NifsAdversary T → Prop) (StageAdmitted : Stage T P → Prop)
    (Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop) (ε δ : ℝ) : Prop :=
  Assumption1 S R Admitted Efficient ε → S.CircuitSound R →
    Closed S R Admitted StageAdmitted Efficient →
    ∀ (A : Adversary T P) (n : ℕ), DeciderSoundSplit S R decide ext A δ →
      StageAdmitted (A.stageSplit S R ext) → (∀ t, (A.claim t).steps ≤ n + 1) →
      ∃ ch : Chain S R (A.stageSplit S R ext) n, ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R (S.AcceptsSplit decide)).card : ℝ) ≤
          (n * ε + δ) * Fintype.card ch.last.Tape

end ProtogaLattice.Protocols.IVC
