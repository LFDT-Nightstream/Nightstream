import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSlotCompression
import ProtogaLattice.Proofs.Compression.Verifier.GameComplete

/-!
# Variant R: the compressed final verifier that runs the slot argument

Decision record: `paper/decisions/DR-043-slot-compression.md`. `VariantR.CompressedAccepts` of
`Spec.IVC.Scheme.TwoSlotRSlotCompression` reads the slot argument's result as a field of the
claim, so `compressedAccepts_witnessed` is a case split with no probability. Here acceptance is
an event of a game that runs the argument's verifier, and the bounds are about that run.

**Use `VariantR.finalGame` and its theorems for a claim about the compressed final verifier.**
`CompressedAccepts` stays as the predicate that the game evaluates on the argument's own
result; it is not a verifier by itself.

* `SlotCompression.shaped_honest`, `tablesDistinct`: the honest claims have the argument's
  shape, and a table of fewer than `q` values has distinct values.
* `SlotCompression.game_complete`: **the slot game accepts the honest prover** off the
  argument's failing challenges, with the completeness error of `Verifier.completenessError`.
* `VariantR.withResult`, `slotPart`, `finalGame`: **the compressed final verifier as a game.**
  The prover names the clear parts of the final proof; for a claim with a proof the slot
  argument's verifier runs; the verifier accepts when the unmodified checks of `RAccepts`
  other than the slot final check pass and the argument accepted the running instance that
  the last fold returns.
* `VariantR.extracted`, `finalGame_avoids`, `finalGame_densityLe`: off the bad sets an accepted
  claim is accepted by the deployed final verifier `RAccepts` with the slot witnesses read
  from the argument's table; each draw has density at most `ε`.
* `VariantR.run_sound`, `RunForged`, `run_sound_forged`, `run_real_sound`: **knowledge of the
  running verifier**: at most `Q · ε` with ideal openings, and `Q · ε + εAkita` under
  `OpeningKnowledge` for this game.
* `VariantR.compressedAccepts_of_rAccepts`, `finalGame_complete`, `finalGame_complete_prob`:
  **completeness of the running verifier**: a claim that `RAccepts` accepts with slot
  witnesses is accepted with probability at least one less the argument's completeness error.
-/

namespace ProtogaLattice.Exec.IVC

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.RoK
open scoped Matrix

namespace LaneTwoSlotIVC

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]

namespace SlotCompression

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : X.SlotCompression)

/-- **The honest claims have the argument's shape**, for a well-formed layout whose slices have
at most `2^(ℓ₀ + ℓ₁)` cells: each slice then has exactly the cells of its slot's witness. -/
theorem shaped_honest (depths : Slots ℕ) (wf : WellFormed (S.argParams depths))
    (cells : ∀ c, (S.layout.witness c).vars ≤ ℓ₀ + ℓ₁) (U : Running X.shape.Acc)
    (Ws : Slots X.shape.AccWitness) : Shaped (S.argParams depths) (S.honestClaims U Ws) := by
  have exact : ∀ c, (S.layout.witness c).vars = ℓ₀ + ℓ₁ := fun c => by
    have blocks : 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (S.layout.witness c).vars := wf.blocks_fit c
    rw [← pow_add] at blocks
    exact le_antisymm (cells c) ((Nat.pow_le_pow_iff_right (by norm_num)).mp blocks)
  refine ⟨fun c => ?_, fun c => ?_, fun c => ?_⟩
  · change ℓ₀ ≤ (S.layout.witness c).vars
    rw [exact c]
    omega
  · change (S.layout.witness c).vars ≤ (List.ofFn _).length
    rw [List.length_ofFn, exact c]
  · change 2 ^ ℓ₁ ≤ 2 ^ ((S.layout.witness c).vars - ℓ₀)
    rw [exact c, Nat.add_sub_cancel_left]

/-- **A slot's table values are distinct** when the table has at most `q` values. -/
theorem tablesDistinct (depths : Slots ℕ) (small : ∀ c, 2 * X.slotBound depths c + 1 ≤ q) :
    TablesDistinct (S.argParams depths) := by
  intro c _ a b ha hb same
  have ha' : a < q := lt_of_lt_of_le ha (small c)
  have hb' : b < q := lt_of_lt_of_le hb (small c)
  have same' : (a : ZMod q) - (X.slotBound depths c : ZMod q) =
      (b : ZMod q) - (X.slotBound depths c : ZMod q) := same
  have cast : (a : ZMod q) = b := sub_left_injective same'
  have vals := congrArg ZMod.val cast
  rwa [ZMod.val_natCast_of_lt ha', ZMod.val_natCast_of_lt hb'] at vals

/-- **The slot game accepts the honest prover.** For a running instance that passes the
two-slot final check with the slot witnesses `Ws`, and a table `W` that holds each witness on
its claim's slice and the honest counts, the prover names the running instance, the honest
values and `W`, and has a message at each later move with which the verifier accepts them at
every challenge outside the argument's two failing sets: a lookup challenge that is a table
value, and a challenge without a row point. -/
theorem game_complete {ε : ℝ} (prem : S.Premises ε) (U : Running X.shape.Acc)
    (Ws : Slots X.shape.AccWitness) (W : ℕ → ZMod q) (final : X.finalCheck 0 U Ws)
    (cells : ∀ c, (S.layout.witness c).vars ≤ ℓ₀ + ℓ₁)
    (small : ∀ c, 2 * X.slotBound U.schedule.depths c + 1 ≤ q)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y)
    (counts : HonestCounts (S.argParams U.schedule.depths) W) :
    S.game.EnsuresOff (fun res => res = some (U, S.honestClaims U Ws, W))
      (completenessError (S.argParams U.schedule.depths)) := by
  classical
  have within : U.schedule.within X.cap := final.1
  have fits := prem.2 _ within
  obtain ⟨relation, checks⟩ := S.complete U Ws W final (fun c => fits.wf.blocks_fit c) holds
  refine ⟨U, ?_⟩
  dsimp only
  rw [ite_eq_left within]
  have argument := Verifier.game_complete (S.vf U.schedule.depths) fits.wf
    (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) fits.rows fits.key_fits
    (S.tablesDistinct _ small) (S.honestClaims U Ws) W
    (S.shaped_honest _ fits.wf cells U Ws) relation counts
  refine (argument.bind (le_refl 0) fun a accepted => ?_).mono (add_zero _).le
  subst accepted
  refine ⟨?_, le_refl 0⟩
  change (if S.Checks U (S.honestClaims U Ws) then some (U, S.honestClaims U Ws, W) else none) =
    some (U, S.honestClaims U Ws, W)
  rw [ite_eq_left checks]

end SlotCompression

namespace VariantR

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [Fact (NonSquare q r)] in
/-- A claim with the slot argument's result `res` as the lattice part of its decider part. -/
def withResult {D : Type} (res : SlotResult X) (claim : Claim R.types (D × R.Final)) :
    Claim R.types (SlotResult X × R.Final) :=
  ⟨claim.steps, claim.z0, claim.zn,
    claim.proof.map fun p => ⟨p.running, p.fresh, p.proof, (res, p.decider.2)⟩⟩

omit [NeZero q] [Fact (NonSquare q r)] in
theorem withSlots_withResult {D : Type} (W : Slots X.shape.AccWitness) (res : SlotResult X)
    (claim : Claim R.types (D × R.Final)) :
    R.withSlots W (R.withResult res claim) = R.withSlots W claim := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  cases proof <;> rfl

/-- The clear parts of a final proof: a claim with no lattice part in its decider part. -/
abbrev ClearClaim : Type := Claim R.types (Unit × R.Final)

/-- A result of the compressed final verifier's game: the clear claim and the slot argument's
outcome, which is absent for a claim of no step. -/
abbrev RunResult : Type := Option (R.ClearClaim × Option (SlotOutcome X))

/-- The slot argument of a clear claim: the slot game for a claim with a proof, and no
argument for a claim of no step. -/
noncomputable def slotPart (S : X.SlotCompression) (claim : R.ClearClaim) :
    Game (Option (SlotOutcome X)) :=
  match claim.proof with
  | none => .pure none
  | some _ => S.game

variable [Nonempty R.ClearClaim]

/-- **The compressed final verifier of variant R as a game** on the permutation `O`. The
prover names the clear parts of the final proof. For a claim with a proof the slot argument's
verifier runs against the prover (`SlotCompression.game`). The verifier accepts exactly when
`CompressedAccepts` holds of the clear claim with the argument's own result: the checks of
`RAccepts` other than the slot final check pass, and the argument accepted the lattice running
instance that the last fold returns. Nothing the prover writes decides whether the argument
accepted. -/
noncomputable def finalGame (S : X.SlotCompression)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) : Game R.RunResult :=
  .recv R.ClearClaim fun claim => Game.bind (R.slotPart S claim) fun res => by
    classical
    exact .pure (if R.CompressedAccepts O (R.withResult (some res) claim) then some (claim, res)
      else none)

/-- The slot witnesses that the verifier's run holds: those on the two slices of the
argument's table, and zero for a claim of no step. -/
def extracted (S : X.SlotCompression) : Option (SlotOutcome X) → Slots X.shape.AccWitness
  | none => ⟨0, 0⟩
  | some o => S.slotWitnesses o

variable {R} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}

/-- **On each path of the compressed final verifier's game that avoids the bad sets, the
deployed final verifier `RAccepts` accepts the accepted claim with the slot witnesses read from
the argument's table.** So the two-slot final check `finalCheck` holds of the extracted
witnesses on the running instance that the last fold returns. -/
theorem finalGame_avoids (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε) :
    (R.finalGame S O).Avoids fun out => ∀ claim res, out = some (claim, res) →
      R.RAccepts O (R.withSlots (extracted S res) claim) := by
  classical
  intro claim
  rw [avoids_bind]
  unfold slotPart
  rcases hp : claim.proof with _ | p
  · intro claim' res' hout
    split_ifs at hout with accepts
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hout)
    obtain ⟨n, z0, zn, pr⟩ := claim
    cases hp
    obtain ⟨start, -, steps⟩ := accepts
    refine ⟨start, ?_, fun p' hp' => ?_, steps⟩
    · simp only [claimCheckM, withSlots, Option.map_none, OracleComp.run_pure']
    · simp only [withSlots, Option.map_none, reduceCtorEq] at hp'
  · refine (S.game_avoids prem).mono fun res clear claim' res' hout => ?_
    split_ifs at hout with accepts
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hout)
    have proof : (R.withResult (some res) claim).proof =
        some ⟨p.running, p.fresh, p.proof, (some res, p.decider.2)⟩ := by
      simp only [withResult, hp, Option.map_some]
    obtain ⟨o, outcome⟩ : ∃ o : SlotOutcome X, res = some o := by
      have first := accepts.1
      unfold IVC.Scheme.Accepts at first
      rw [proof] at first
      obtain ⟨-, -, U, -, o, ho, -⟩ := first
      exact ⟨o, Option.some.inj ho⟩
    subst outcome
    have accepted := R.rAccepts_of_clear S accepts proof rfl (clear o rfl)
    rwa [R.withSlots_withResult] at accepted

/-- Each draw of the compressed final verifier's game has density at most `ε`. -/
theorem finalGame_densityLe (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε) :
    (R.finalGame S O).DensityLe ε := by
  intro claim
  refine densityLe_bind ?_ (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
    fun _ _ => trivial
  unfold slotPart
  rcases claim.proof with _ | p
  · trivial
  · exact S.game_densityLe prem

/-- **Knowledge of the compressed final verifier with ideal Akita openings.** In the
state-restoration experiment of the verifier's game with `Q` queries, the verifier accepts a
claim that the deployed final verifier `RAccepts` rejects with the slot witnesses read from the
argument's table with probability at most `Q · ε`. Acceptance is the verifier's own run. -/
theorem run_sound (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    (st : Strategy (Option R.RunResult)) (Q : ℕ) :
    prob st (restore (R.finalGame S O) Q [])
        (fun out => ¬ ∀ a, out = some a → ∀ claim res, a = some (claim, res) →
          R.RAccepts O (R.withSlots (extracted S res) claim)) ≤ Q * ε :=
  restore_sound (R.finalGame S O) st _ ε (finalGame_avoids S prem) (finalGame_densityLe S prem)
    prem.1 Q

variable (R O) in
/-- **The compressed final verifier accepts a claim that no slot witnesses make the deployed
final verifier accept**: a result of the game's experiment with an accepted claim for which
`RAccepts` rejects every pair of slot witnesses. -/
def RunForged (out : Option R.RunResult) : Prop :=
  ¬ ∀ a, out = some a → ∀ claim res, a = some (claim, res) →
    ∃ W, R.RAccepts O (R.withSlots W claim)

/-- With ideal openings, the running verifier accepts a claim with no slot witnesses with
probability at most `Q · ε`. -/
theorem run_sound_forged (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    (st : Strategy (Option R.RunResult)) (Q : ℕ) :
    prob st (restore (R.finalGame S O) Q []) (R.RunForged O) ≤ Q * ε :=
  (prob_mono st _ fun _ forged witnessed =>
    forged fun a ha claim res hres => ⟨_, witnessed a ha claim res hres⟩).trans
    (run_sound S prem st Q)

/-- **Knowledge of the compressed final verifier with Akita's openings.** Under DR-028's
opening knowledge for the verifier's game and the event `RunForged`, with the error `εAkita`,
each prover with Akita's openings makes the running verifier accept a claim that no slot
witnesses make `RAccepts` accept with probability at most `Q · ε + εAkita`. -/
theorem run_real_sound (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge (R.finalGame S O) winsOf (R.RunForged O) Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => run_sound_forged S prem st Q) real

omit [Nonempty R.ClearClaim] in
/-- **A deployed claim is a compressed claim for every outcome of its running instance.** If
`RAccepts` accepts a clear claim with the slot witnesses `Ws`, and the last fold returns `U`,
then `CompressedAccepts` holds of the claim with every outcome whose running instance is the
lattice part of `U`. -/
theorem compressedAccepts_of_rAccepts {claim : R.ClearClaim} {Ws : Slots X.shape.AccWitness}
    {p : FinalProof R.types (Unit × R.Final)} {U : R.types.Running} {o : SlotOutcome X}
    (accepts : R.RAccepts O (R.withSlots Ws claim)) (proof : claim.proof = some p)
    (returned : R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof =
      some U) (same : o.1 = U.1) :
    R.CompressedAccepts O (R.withResult (some (some o)) claim) := by
  obtain ⟨n, z0, zn, pr⟩ := claim
  cases proof
  obtain ⟨⟨pos, hash, U', verify, -⟩, calls, cert, steps⟩ := accepts
  obtain rfl : U' = U := Option.some.inj (verify.symm.trans returned)
  refine ⟨⟨pos, hash, U', verify, o, rfl, same⟩, fun p' hp' => ?_, steps⟩
  cases hp'
  exact ⟨calls, cert _ rfl⟩

/-- **The compressed final verifier accepts the honest prover.** Take a clear claim with a
proof that the deployed final verifier `RAccepts` accepts with the slot witnesses `Ws`, the
running instance `U` that its last fold returns, and a table `W` that holds each witness on
its claim's slice and the honest counts. The prover names the claim and plays the slot
argument with the honest values and `W`. The verifier accepts at every challenge outside the
argument's two failing sets, whose densities are `Verifier.completenessError`. -/
theorem finalGame_complete (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    {claim : R.ClearClaim} {Ws : Slots X.shape.AccWitness}
    {p : FinalProof R.types (Unit × R.Final)} {U : R.types.Running} (W : ℕ → ZMod q)
    (accepts : R.RAccepts O (R.withSlots Ws claim)) (proof : claim.proof = some p)
    (returned : R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof =
      some U)
    (cells : ∀ c, (S.layout.witness c).vars ≤ ℓ₀ + ℓ₁)
    (small : ∀ c, 2 * X.slotBound U.1.schedule.depths c + 1 ≤ q)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y)
    (counts : HonestCounts (S.argParams U.1.schedule.depths) W) :
    (R.finalGame S O).EnsuresOff
      (fun out => out = some (claim, some (U.1, S.honestClaims U.1 Ws, W)))
      (completenessError (S.argParams U.1.schedule.depths)) := by
  classical
  have final : X.finalCheck 0 U.1 Ws := by
    obtain ⟨n, z0, zn, pr⟩ := claim
    cases proof
    obtain ⟨⟨-, -, U', verify, final⟩, -⟩ := accepts
    obtain rfl : U' = U := Option.some.inj (verify.symm.trans returned)
    exact final
  have slot := S.game_complete prem U.1 Ws W final cells small holds counts
  refine ⟨claim, ?_⟩
  dsimp only
  have part : R.slotPart S claim = S.game := by
    unfold slotPart
    rw [proof]
  rw [part]
  refine (slot.bind (le_refl 0) fun a accepted => ?_).mono (add_zero _).le
  subst accepted
  refine ⟨?_, le_refl 0⟩
  rw [ite_eq_left (compressedAccepts_of_rAccepts accepts proof returned rfl)]

/-- **Some prover of the compressed final verifier's game is accepted with probability at
least one less the argument's completeness error**, with the honest claim and table as the
result. -/
theorem finalGame_complete_prob (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    {claim : R.ClearClaim} {Ws : Slots X.shape.AccWitness}
    {p : FinalProof R.types (Unit × R.Final)} {U : R.types.Running} (W : ℕ → ZMod q)
    (accepts : R.RAccepts O (R.withSlots Ws claim)) (proof : claim.proof = some p)
    (returned : R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof =
      some U)
    (cells : ∀ c, (S.layout.witness c).vars ≤ ℓ₀ + ℓ₁)
    (small : ∀ c, 2 * X.slotBound U.1.schedule.depths c + 1 ≤ q)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y)
    (counts : HonestCounts (S.argParams U.1.schedule.depths) W) :
    ∃ strategy : Strategy R.RunResult,
      1 - completenessError (S.argParams U.1.schedule.depths) ≤
        prob strategy (R.finalGame S O)
          fun out => out = some (claim, some (U.1, S.honestClaims U.1 Ws, W)) :=
  (finalGame_complete S prem W accepts proof returned cells small holds counts).exists_strategy

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
