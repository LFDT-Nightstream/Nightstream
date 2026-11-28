import CompressionDraws
import NightstreamFPrime.Spec.Compression.Game.SumCheck

open Aeneas Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)
open scoped NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.SumcheckGame

open DrawLoops CompressionTrace

inductive RoundPath {α : Type} (M : Type) [Nonempty M] :
    Game α → List M → List K → Game α → Prop where
  | done (g) : RoundPath M g [] [] g
  | round {recv : M → Game α} {draw : K → Game α} {bad : Finset K}
      {message coin messages coins target} :
      recv message = .draw K bad draw → RoundPath M (draw coin) messages coins target →
      RoundPath M (.recv M recv) (message :: messages) (coin :: coins) target

theorem RoundPath.bind {α β M : Type} [Nonempty M] {start target : Game α} {messages coins}
    (path : RoundPath M start messages coins target) (next : α → Game β) :
    RoundPath M (start.bind next) messages coins (target.bind next) := by
  induction path with
  | done => exact .done _
  | @round recv draw bad message coin _ _ _ step _ ih =>
    exact .round (bad := bad) (draw := fun c => (draw c).bind next)
      (by rw [step]; rfl) ih

theorem RoundPath.position {α M : Type} [Nonempty M] {start target : Game α} {messages coins}
    (path : RoundPath M start messages coins target) : ∃ p : Game.Pos start, Game.Pos.node start p = target := by
  induction path with
  | done g =>
    cases g with
    | pure _ => exact ⟨(), rfl⟩
    | draw => exact ⟨none, rfl⟩
    | recv => exact ⟨none, rfl⟩
  | @round recv draw bad message coin _ _ endGame step _ ih =>
    obtain ⟨p, node⟩ := ih
    have under : ∃ p : Game.Pos (recv message), Game.Pos.node (recv message) p = endGame := by
      rw [step]
      exact ⟨some ⟨coin, p⟩, node⟩
    obtain ⟨q, node⟩ := under
    exact ⟨some ⟨message, q⟩, node⟩

def sourceMessage {n : Usize} {d : ℕ} (width : n.val = d + 1) (r : Array Coordinate n) : Fin (d + 1) → K :=
  width ▸ roundMessage r

private theorem coeffPoly_cast {m n : ℕ} (eq : m = n) (f : Fin m → K) :
    Lib.coeffPoly (eq ▸ f : Fin n → K) = Lib.coeffPoly f := by cases eq; rfl

def Runs {n : Usize} (d : ℕ) (width : n.val = d + 1) (rounds : ℕ)
    (rows : List (Array Coordinate n)) (coords : List Coordinate) (initial last : K) : Prop :=
  ∀ honest : List K → Polynomial K,
    RoundPath (Fin (d + 1) → K) (Game.sumcheck d honest rounds [] initial)
      (rows.map (sourceMessage width)) (coords.map decodeNative) (.pure (some (coords.map decodeNative, last)))

private theorem follow {n : Usize} {t final : DrawLoops.Transcript} {rows : List (Array Coordinate n)}
    {coords : List Coordinate} {initial last : K} (checked : CheckedRounds t rows coords initial final last)
    (d : ℕ) (width : n.val = d + 1) (honest : List K → Polynomial K) (prefixPoint : List K) :
    RoundPath (Fin (d + 1) → K) (Game.sumcheck d honest rows.length prefixPoint initial)
      (rows.map (sourceMessage width)) (coords.map decodeNative)
      (.pure (some (prefixPoint ++ coords.map decodeNative, last))) := by
  induction checked generalizing prefixPoint with
  | nil => simp only [List.length_nil, List.map_nil, List.append_nil, Game.sumcheck]; exact .done _
  | @cons _ _ _ _ row remaining x xs claim last check _ _ _ ih =>
    simp only [List.length_cons, List.map_cons, Game.sumcheck]
    refine .round (bad := Lib.zeros (Lib.coeffPoly (sourceMessage width row) - honest prefixPoint))
      (draw := fun c => Game.sumcheck d honest remaining.length (prefixPoint ++ [c]) ((Lib.coeffPoly (sourceMessage width row)).eval c)) ?_ ?_
    · rw [ite_eq_left (by simpa only [sourceMessage, coeffPoly_cast] using check)]
    · simpa only [sourceMessage, coeffPoly_cast, List.append_assoc, List.singleton_append] using
        ih (prefixPoint ++ [decodeNative x])

private theorem runs_of_checked {n : Usize} {t finish : DrawLoops.Transcript} {rows : List (Array Coordinate n)}
    {coords initial last} (checked : CheckedRounds t rows coords initial finish last)
    (d : ℕ) (width : n.val = d + 1) : Runs d width rows.length rows coords initial last := by
  intro honest
  simpa only [List.nil_append] using follow checked d width honest []

private theorem readCounts {start finish : Sponge} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    (h : verifier.read_evaluations start vk st p shape = .ok (.Ok e, finish)) :
    p.rounds.val.length = shape.witness_vars.val ∧
    ∃ blocks lanes, shape.key_block_vars = .ok blocks ∧ layout.LANE_VARS = .ok lanes ∧
      p.key_rounds.val.length = (lanes.wrapping_add blocks).val := by
  unfold verifier.read_evaluations at h
  dsimp only at h
  split at h
  · cases Result.ok_injective h
  rename_i main
  obtain ⟨blocks, hb, h⟩ := returned h
  obtain ⟨lanes, hl, h⟩ := returned h
  simp only [lift, bind_ok] at h
  split at h
  · cases Result.ok_injective h
  rename_i key
  simp only [bne_iff_ne, not_not] at main key
  exact ⟨congrArg UScalar.val main, blocks, lanes, hb, hl, congrArg UScalar.val key⟩

private theorem pointCount {n : Usize} {t final : DrawLoops.Transcript} {rs : List (Array Coordinate n)}
    {xs initial last} (h : CheckedRounds t rs xs initial final last) : xs.length = rs.length := by
  induction h with
  | nil => rfl
  | cons _ _ _ _ ih => exact congrArg Nat.succ ih

theorem pointLength {start finish : Sponge} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    (h : verifier.read_evaluations start vk st p shape = .ok (.Ok e, finish)) :
    (e.rho.val.map decodeNative).length = shape.witness_vars.val := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _,
    main, _⟩ := read_evaluations_trace _ _ _ _ _ _ _ h
  rw [List.length_map]
  exact (pointCount main).trans (readCounts h).1

def Both (st : Slice Statement) (p : Proof) (shape : layout.Layout) (e : verifier.Evaluations) : Prop :=
  ∃ initial blocks lanes, claimed_sum st e.challenges = .ok initial ∧
    shape.key_block_vars = .ok blocks ∧ layout.LANE_VARS = .ok lanes ∧
    Runs 3 rfl shape.witness_vars.val p.rounds.val e.rho.val (decodeNative initial) (decodeNative e.value) ∧
    Runs 2 rfl (lanes.wrapping_add blocks).val p.key_rounds.val e.key_point.val
      (decodeNative p.key_part) (decodeNative e.key_claim)

theorem of_read {start finish : Sponge} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    (h : verifier.read_evaluations start vk st p shape = .ok (.Ok e, finish)) : Both st p shape e := by
  obtain ⟨mainCount, blocks, lanes, hb, hl, keyCount⟩ := readCounts h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, initial, _, _, _, _, _, _, hi, _, _, _, _, _, _, _, _, _, _,
    main, _, _, key, _⟩ := read_evaluations_trace _ _ _ _ _ _ _ h
  exact ⟨initial, blocks, lanes, hi, hb, hl, mainCount ▸ runs_of_checked main 3 rfl,
    keyCount ▸ runs_of_checked key 2 rfl⟩

open Lean Elab Command in
run_cmd do
  let foundations := [``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``RoundPath.bind, ``RoundPath.position, ``follow] do
    let axioms ← liftCoreM <| collectAxioms thm
    let extra := axioms.toList.filter (!foundations.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"
  let base ← liftCoreM <| collectAxioms ``read_evaluations_trace
  for thm in [``pointLength, ``of_read] do
    let axioms ← liftCoreM <| collectAxioms thm
    let extra := axioms.toList.filter (!base.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

end Nightstream.SumcheckGame
