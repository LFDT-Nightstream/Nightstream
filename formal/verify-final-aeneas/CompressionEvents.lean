import TranscriptEvents

namespace Nightstream.CompressionEvents

open Aeneas.Std nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open Nightstream.TranscriptEvents Nightstream.ReadCoin Nightstream.DrawLoops
open CompressionTrace

def extensionWords (xs : List Scalar) : List F := fields (xs.flatMap fun x => x.value.val)

def commitmentWords (bytes : alloc.vec.Vec U8) : List F :=
  RandomOracle.Sponge.byteWords (bytes.val.map Nightstream.Frame.byteValue)

def roundEvents {n : Usize} (messages : List (Aeneas.Std.Array Scalar n)) (points : List Scalar) : List Event :=
  (messages.zip points).flatMap fun (r, x) => [.absorb (extensionWords r.val), .draw (decodeNative x)]

def drawEvents (xs : List Scalar) : List Event := xs.map fun x => .draw (decodeNative x)

def lookupPair (tau : Aeneas.Std.Array U64 4#usize) : K × K :=
  (⟨fieldLane tau.val[0]!, fieldLane tau.val[1]!⟩, ⟨fieldLane tau.val[2]!, fieldLane tau.val[3]!⟩)

def challengeList (ch : weights.Challenges) : List Scalar :=
  [ch.omega, ch.delta, ch.gamma, ch.mu] ++ ch.psi.val ++ ch.xi.val ++ ch.lambda.val ++ ch.beta.val

def evaluationEvents (p : Proof) (e : verifier.Evaluations) : List Event :=
  let pair := lookupPair e.challenges.taus
  [.absorb (commitmentWords p.witness_commitment), .draw pair.1, .draw pair.2,
    .absorb (commitmentWords p.inverse_commitment)] ++
  (drawEvents (challengeList e.challenges) ++
  (roundEvents p.rounds.val e.rho.val ++
  ([.absorb (extensionWords [p.witness_value]), .absorb (extensionWords p.inverse_values.val),
    .absorb (extensionWords [p.key_part])] ++
  (drawEvents e.column.val ++
  (roundEvents p.key_rounds.val e.key_point.val ++ [.absorb (extensionWords [p.key_polynomial_value])])))))

private theorem oneDraw {s mid finish : State} {x : Scalar} {ev : List Event}
    (h : ExpectedDraw s x mid) (tail : Steps mid ev finish) :
    Steps s (.draw (decodeNative x) :: ev) finish := by
  obtain ⟨coin, read, _⟩ := rawChallenge _ _ _ h.1
  exact .draw read (h.2 ▸ returned_coin_eq_readK _ _ _ read) tail

private theorem draws {s finish : State} {xs : List Scalar} (h : Draws s xs finish) :
    Steps s (drawEvents xs) finish := by
  induction h with
  | nil => exact .nil _
  | cons head _ ih => exact oneDraw head ih

private theorem absorbExtension {s mid finish : State} {ev : List Event} {xs : Slice Scalar}
    (h : transcript.absorb_extension s xs = .ok mid) (tail : Steps mid ev finish) :
    Steps s (.absorb (extensionWords xs.val) :: ev) finish := by
  obtain ⟨words, eq, call⟩ := Nightstream.Frame.extension _ _ _ h
  simpa only [extensionWords, ← eq] using Steps.absorb call tail

private theorem roundSteps {n : Usize} {s finish : State} {r : List (Aeneas.Std.Array Scalar n)}
    {xs : List Scalar} {claim last : K} (h : CheckedRounds s r xs claim finish last) :
    Steps s (roundEvents r xs) finish := by
  induction h with
  | nil => exact .nil _
  | cons _ frame head _ ih =>
    simpa [roundEvents, Aeneas.Std.Array.to_slice] using absorbExtension frame (oneDraw head ih)

private theorem absorbCommitment {s mid finish : State} {ev : List Event} {bytes : alloc.vec.Vec U8}
    (h : transcript.absorb_bytes s bytes.deref = .ok mid) (tail : Steps mid ev finish) :
    Steps s (.absorb (commitmentWords bytes) :: ev) finish := by
  obtain ⟨ws, eq, call⟩ := Nightstream.Frame.absorbed_bytes _ _ _ h
  change fields ws.val = _ at eq
  have same : fields ws.val = commitmentWords bytes := by
    simpa only [commitmentWords, alloc.vec.Vec.deref, Slice.from_val] using eq
  rw [← same]
  exact .absorb call tail

private theorem pairWords (a : Aeneas.Std.Array U64 2#usize) : ∃ x y, a.val = [x,y] := by
  have len := a.property
  generalize h : a.val = xs at *
  match xs with
  | [x,y] => exact ⟨x,y,rfl⟩
  | [] | [_] | _ :: _ :: _ :: _ => simp at len

private theorem lookupSteps {s mid finish : State} {tau : Aeneas.Std.Array U64 4#usize} {ev : List Event}
    (h : lookup_challenges s = .ok (tau, mid)) (tail : Steps mid ev finish) :
    Steps s (.draw (lookupPair tau).1 :: .draw (lookupPair tau).2 :: ev) finish := by
  obtain ⟨first, middle, second, h₁, h₂, tauEq, _⟩ := lookup_draws _ _ _ h
  obtain ⟨a,b,firstEq⟩ := pairWords first.value
  obtain ⟨c,d,secondEq⟩ := pairWords second.value
  rw [firstEq, secondEq] at tauEq
  exact .draw h₁ (by simp [fields, firstEq, serializeK, lookupPair, tauEq])
    (.draw h₂ (by simp [fields, secondEq, serializeK, lookupPair, tauEq]) tail)

theorem afterStatements {start finish : State} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    (trace : EvaluationTrace start finish vk st p shape e) :
    ∃ s, absorb_statements start vk st = .ok s ∧ Steps s (evaluationEvents p e) finish := by
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,tau,_, statements, witness, lookup, inverse, _, _, _, _,
    valW, valI, valK, _, _, finalK, _, taus, weights, witnessRounds, _, columns, keyRounds, _⟩ := trace
  refine ⟨_, statements, ?_⟩
  have calls := absorbCommitment witness (lookupSteps lookup (absorbCommitment inverse
    (append (draws weights) (append (roundSteps witnessRounds)
      (absorbExtension valW (absorbExtension valI (absorbExtension valK
        (append (draws columns) (append (roundSteps keyRounds) (absorbExtension finalK (.nil _)))))))))))
  simpa only [evaluationEvents, taus, challengeList, oneValue, Aeneas.Std.Array.to_slice,
    Aeneas.Std.Array.make_val, Slice.from_val, List.cons_append, List.nil_append] using calls

theorem evaluations {start finish : State} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    {Prefix : List (List F) → Prop}
    (statementSteps : ∀ s t, absorb_statements s vk st = .ok t →
      ∃ inputs : List (List F), Prefix inputs ∧ Steps s (inputs.map Operation.absorb) t)
    (trace : EvaluationTrace start finish vk st p shape e) :
    ∃ inputs : List (List F), Prefix inputs ∧ Steps start (inputs.map Operation.absorb ++ evaluationEvents p e) finish := by
  obtain ⟨s, source, following⟩ := afterStatements trace
  obtain ⟨inputs, sourceWords, actual⟩ := statementSteps _ _ source
  exact ⟨inputs, sourceWords, append actual following⟩

private def roundPlan {n : Usize} (rs : List (Aeneas.Std.Array Scalar n)) : List (Operation Unit) :=
  rs.flatMap fun r => [.absorb (extensionWords r.val), .draw ()]

def evaluationPlan (p : Proof) (tables spanVars : Nat) : List (Operation Unit) :=
  [.absorb (commitmentWords p.witness_commitment), .draw (), .draw (),
    .absorb (commitmentWords p.inverse_commitment)] ++
  (List.replicate (8 + 2*tables + spanVars) (.draw ()) ++
  (roundPlan p.rounds.val ++
  ([.absorb (extensionWords [p.witness_value]), .absorb (extensionWords p.inverse_values.val),
    .absorb (extensionWords [p.key_part])] ++
  (List.replicate 2 (.draw ()) ++
  (roundPlan p.key_rounds.val ++ [.absorb (extensionWords [p.key_polynomial_value])])))))

def proofMessages (keyBytes : List RandomOracle.Sponge.Byte) (claims : List Claim) (p : Proof) : Messages where
  key := keyBytes
  claims := claims
  witness := p.witness_commitment.val.map Nightstream.Frame.byteValue
  inverse := p.inverse_commitment.val.map Nightstream.Frame.byteValue
  rounds := p.rounds.val.map fun r => extensionWords r.val
  witnessValue := extensionWords [p.witness_value]
  inverseValues := extensionWords p.inverse_values.val
  keyWeight := extensionWords [p.key_part]
  keyRounds := p.key_rounds.val.map fun r => extensionWords r.val
  keyValue := extensionWords [p.key_polynomial_value]

private theorem operations_rounds {n : Usize} (rs : List (Aeneas.Std.Array Scalar n)) :
    operations ((rs.map fun r => extensionWords r.val).flatMap roundPieces) = roundPlan rs := by
  induction rs with
  | nil => rfl
  | cons _ _ ih => simpa [roundPlan, roundPieces, operations] using ih

private theorem operations_claims (claims : List Claim) :
    operations (claims.map fun c => .absorb c.words) = claims.map (fun c => .absorb c.words) := by
  induction claims with
  | nil => rfl
  | cons _ _ ih => simpa [operations] using ih

theorem argumentOperations (shape : Compression.Rust.Shape) (keyBytes : List RandomOracle.Sponge.Byte) (claims : List Claim)
    (p : Proof) :
    operations (argumentPieces shape (proofMessages keyBytes claims p)) =
      .absorb argumentDomain :: .absorb (RandomOracle.Sponge.byteWords keyBytes) ::
      ((claims.map fun c => .absorb c.words) ++ evaluationPlan p shape.tables shape.spanVars) := by
  have cs := operations_claims claims
  have rs := operations_rounds p.rounds.val
  have ks := operations_rounds p.key_rounds.val
  unfold operations at cs rs ks
  simp [argumentPieces, proofMessages, operations, evaluationPlan, commitmentWords, cs, rs, ks]

private theorem eraseBatch (xs : List Scalar) : (drawEvents xs).map erase = List.replicate xs.length (.draw ()) := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simpa only [drawEvents, List.map_cons, erase, List.length_cons, List.replicate_succ,
      List.cons.injEq, true_and] using ih

private theorem eraseRounds {n : Usize} {s t : State} {rs : List (Aeneas.Std.Array Scalar n)}
    {xs : List Scalar} {claim last : K} (h : CheckedRounds s rs xs claim t last) :
    (roundEvents rs xs).map erase = roundPlan rs := by
  induction h with
  | nil => rfl
  | cons _ _ _ _ ih => simpa [roundEvents, roundPlan, erase] using ih

theorem eraseEvaluations {start finish : State} {vk : key.VerificationKey} {st : Slice Statement}
    {p : Proof} {shape : layout.Layout} {e : verifier.Evaluations}
    (trace : EvaluationTrace start finish vk st p shape e) :
    ∃ n, ns_compress.statement_tables Statement.Insts.Ns_compressCheckClaim st = .ok n ∧
      (evaluationEvents p e).map erase = evaluationPlan p n.val shape.table_witness_vars.val := by
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_, _,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,
    witnessRounds, columns, _, keyRounds, n, tables, xi, lam, beta⟩ := trace
  have psi : e.challenges.psi.val.length = 4 := e.challenges.psi.property
  have count : (challengeList e.challenges).length = 8 + 2*n.val + shape.table_witness_vars.val := by
    simp only [challengeList, List.length_append, List.length_cons, List.length_nil,
      psi, xi, lam, beta]
    omega
  exact ⟨n, tables, by simp [evaluationEvents, evaluationPlan, List.map_append, erase,
    eraseBatch, eraseRounds witnessRounds, eraseRounds keyRounds, count, columns]⟩

#print axioms evaluations
#print axioms eraseEvaluations

end Nightstream.CompressionEvents
