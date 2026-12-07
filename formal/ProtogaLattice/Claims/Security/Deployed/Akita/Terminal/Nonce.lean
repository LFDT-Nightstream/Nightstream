import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.AdaptivePool
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Transcript.FixedKeccak
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.InverseCoverage
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Certificates.Receipts

/-! # Receipt counts and nonce selection -/

namespace ProtogaLattice.Claims.Deployed

universe v

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.IVC

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.IVC.Lane
  ProtogaLattice.Exec.Circuit

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.Lane.CompressSetup

attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open CompressedArgument CompressedVerifiedFile CompressedTranscript

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars = tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2)
  (key : Key) (verifyOpening : VerifyOpening)

open AkitaTerminalReceipts AkitaTerminalDensity AkitaTerminalUniform AkitaTerminalCheck CompressedArgument in
/-- A complete two-row, sixteen-round terminal certificate contains replies at 172,186,884
or more distinct scalar and ring challenge tuples, counting only the first coordinate fork. -/
theorem kind15_terminal_receipt_count (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring)
    (ok : Extracted f budget S C) :
    172186884 ≤ ∑ p ∈ S ×ˢ paths S, (receiptSet f budget C p).card :=
  AkitaTerminalReceipts.receipt_bound f budget S C ok

open AkitaTerminalReceipts AkitaTerminalDensity AkitaTerminalUniform AkitaTerminalCheck CompressedArgument in
/-- A complete two-row, sixteen-round terminal certificate contains replies at 516,560,652
or more distinct scalar and ring challenge tuples, counting all five coordinate forks. -/
theorem kind15_terminal_full_certificate_size (f : Fixed) (budget : ℕ) (S : Finset E) (C : Finset Ring)
    (ok : Extracted f budget S C) :
    516560652 ≤ ∑ p ∈ S ×ˢ paths S, (receiptSet f budget C p).card :=
  AkitaTerminalReceipts.full_receipt_bound f budget S C ok

open AkitaTerminalNonceSupport AkitaTerminalGroupDensity AkitaTerminalDensity AkitaTerminalCheck CompressedArgument in
/-- With one deployed Keccak cursor per scalar path, changing both legal terminal nonces
yields at most 4,194,304 challenge tuples per path. At 46 or more possible ring challenges,
a nonempty scalar grid has acceptance density at most 1/|C|, below the extraction threshold. -/
theorem kind15_terminal_nonce_support (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (start : ScalarPath → AkitaOrdinaryChild.Cursor)
    (fixed : ∀ p c u, Realizes f budget p (g p) c u → cursor u.prepared = some (start p)) :
    acceptedCount S C f budget g ≤ S.card^17 * 4194304 ∧
      (46 ≤ C.card → acceptedCount S C f budget g ≤ S.card^17 * C.card^4) :=
  AkitaTerminalNonceSupport.terminal_support S C f budget g start fixed

open AkitaTerminalPool in
/-- Every admissible terminal tuple has a positive, equally sized fiber of raw messages.
Conditioning preserves the uniform law for every event on that fiber. -/
theorem kind15_terminal_pool_conditioning (t : Vector Choice 5) (event : RingFiber (t.map ring) → Prop) :
    0 < Nat.card (RingFiber (t.map ring)) ∧
      Nat.card Good = alphabet.card^5 * Nat.card (RingFiber (t.map ring)) ∧
      Nat.card {m : Good // event (conditionRing t m)} = alphabet.card^5 * Nat.card {m : RingFiber (t.map ring) // event m} :=
  AkitaTerminalPool.ring_law t event

open AkitaTerminalPool in
/-- Success count and expected whole-message draws under independent uniform retries up to the cap. -/
theorem kind15_terminal_pool_cost (cap : ℕ) (t : Vector Choice 5) :
    Nat.card Good = 2^24 * RoK.FilteredPool.filled (2^131) alphabet.card 312 5 ∧
      AkitaSharedPoolCost.meanDraws group count cap ≤ ((256^5112 : ℕ) : ℚ) / Nat.card Good :=
  AkitaTerminalPool.sampler_cost cap t

open AkitaFoldResponse RoK.PermutationWalk in
/-- The work word and pool occupy 38 consecutive Keccak outputs. The final rate
block retains 48 unread bytes. -/
theorem kind15_terminal_pool_window (start : AkitaOrdinaryChild.Cursor) (r w : ℕ) :
    let input := ((start.word r.toUInt64).word w.toUInt64).state
    let rates := (walk Keccak.keccakF input 38).flatMap (Keccak.rateBytes 136)
    let stream : Stream := ⟨AkitaRecursiveFold.afterWork start r w,8⟩
    (stream.take 5112).1 = (rates.drop 8).take 5112 ∧ (stream.take 5112).2.offset.val = 88 :=
  AkitaTerminalPoolWindow.physical_window start r w

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolUniform RoK in
/-- At a fresh forward query with a fixed consistent history, uniform ideal permutations passing
the work check, filling the pool and avoiding capacity reuse give equal positive mass to every admissible ring tuple.
The loss term counts capacity reuse among all completions of the history, before the work check. -/
theorem kind15_terminal_pool_permutations (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (unseen : x ∉ h.map Prod.fst) (room : (dom h).card+38 ≤ 2^1088)
    (small : 1444+76*(dom h).card < 2^512-1) (t : Vector Choice 5) :
    let accepts := fun (m : Raw) => (group.decodePool AkitaTerminalPool.count m.toList).isSome = true
    let target := fun (m : Raw) => decodeRing m = some (t.map ring)
    0 < Nat.card {q // Accepts h x workPasses target q} ∧
      Nat.card {q // Accepts h x workPasses accepts q} =
        alphabet.card^5 * Nat.card {q // Accepts h x workPasses target q} ∧
      (Nat.card {q : Equiv.Perm State // Agrees q h ∧ ¬ Clean h x (profile q x)} : ℚ) ≤
        ((1444+76*(dom h).card : ℕ):ℚ) / (2^512-1 : ℕ) * Nat.card {q : Equiv.Perm State // Agrees q h} :=
  AkitaTerminalPoolUniform.group_transfer p h old x unseen room small t

open AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding RoK in
/-- Across a fixed menu of nonce pairs at fresh inputs, even a choice made after observing
their outputs can pass work and decode a tuple in the prescribed set on at most the stated fraction of consistent
ideal permutations. Two free absorb lanes let the nonce writes determine each input directly. -/
theorem kind15_terminal_nonce_grinding (p : World) (h : History) (old : Agrees p h) (start : AkitaOrdinaryChild.Cursor)
    (room : start.lane+2 ≤ 17) (nonces : Finset AkitaTerminalNonceSupport.Nonces)
    (unseen : ∀ n ∈ nonces, input start n ∉ h.map Prod.fst) (size : (dom h).card+38 ≤ 2^1088)
    (targets : Finset Tuple) :
    (∀ n ∈ nonces, input start n =
      stateBytes ((start.state.set! start.lane n.1.val.toUInt64).set! (start.lane+1) n.2.val.toUInt64)) ∧
    (Nat.card {q : World // ∃ n ∈ nonces, Hit h (input start n) targets q} : ℚ) ≤
      nonces.card * (cost h targets * Nat.card {q : World // Agrees q h}) :=
  AkitaTerminalPoolGrinding.nonce_menu p h old start room nonces unseen size targets

open AkitaTerminalPoolReplay AkitaTerminalNonceSupport AkitaTerminalPool
  AkitaTerminalPoolGrinding AkitaTerminalPoolOrbit in
/-- One reader implements the work test and terminal group decoder for a supplied permutation
step. Fixed Keccak gives the deployed nonce sampler. In the ideal game its successful target
decodes are precisely the hits counted for permutations consistent with the earlier history. -/
theorem kind15_terminal_nonce_reader (h : History) (start : AkitaOrdinaryChild.Cursor) (n : Nonces) (targets : Finset Tuple) :
    let x := ((start.word n.1.val.toUInt64).word n.2.val.toUInt64).state
    (reader Keccak.keccakF (Keccak.rateBytes 136) x).map Vector.get = sample start n ∧
      ∀ q : World, Hit h (input start n) targets q ↔ RoK.Agrees q h ∧
        ∃ t ∈ targets, reader q (fun s => List.ofFn s.1) (input start n) = some (t.map ring) :=
  AkitaTerminalPoolReplay.transport h start n targets

open AkitaTerminalFixedKeccak AkitaTerminalPoolGrinding in
/-- A raw oracle queried once at the public zero state matches the fixed Keccak output with
certainty. A uniform ideal permutation matches it on exactly one in 2^1600 permutations. -/
theorem kind15_fixed_keccak_probe :
    probe.QueryBound 1 ∧ probe.run native = true ∧
      2^1600 * Nat.card {p : World // probe.run (fun a => p (stateBytes a)) = true} = Nat.card World :=
  AkitaTerminalFixedKeccak.fixed_probe

open RoK RoK.PermutationCheckpoint AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalAdaptivePool in
/-- After a bounded adaptive two-way query prefix, charge successful repeated inputs explicitly and bound the fresh nonce menus. -/
theorem kind15_adaptive_nonce_grinding {limit targets Q : ℕ}
    (a : OracleComp (PermQuery State) State (Plan limit targets)) (h : AkitaTerminalPoolOrbit.History)
    (bound : a.QueryBound Q) (room : (dom h).card+Q+38 ≤ 2^1088) :
    worlds h (finish Won a h) ≤ worlds h (finish Prior a h) +
      rate limit targets ((dom h).card+Q) * worlds h (fun _ => True) :=
  AkitaTerminalAdaptivePool.grinding a h bound room

open AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalWorldMap in
/-- At fixed history and input, changing the terminal tuple preserves every event count between the clean, work-passing fibers of complete ideal permutations. -/
theorem kind15_terminal_world_conditioning (h : History) (x : State) (a b : Tuple) (event : Fiber h x b → Prop) :
    Nat.card {q : Fiber h x a // event (retarget h x a b q)} = Nat.card {q : Fiber h x b // event q} :=
  AkitaTerminalWorldMap.continuation_law h x a b event

open RoK AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalWorldMap AkitaTerminalPoolSimulation in
/-- Simulating an arbitrary continuation in the changed world uses exactly 38 additional permutation queries. -/
theorem kind15_terminal_continuation_queries {α : Type} (h : History) (x : State) (a b : Tuple) (q : Fiber h x a)
    (rest : OracleComp (PermQuery State) State α) :
    (simulate x a b rest).runCount (PermQuery.answer q.val) =
      (rest.runCount (PermQuery.answer (retarget h x a b q).val)).map some (·+38) :=
  AkitaTerminalPoolSimulation.query_cost h x a b q rest

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily in
/-- Every trial in a fixed bin returns its selected coordinate and preserves all four sibling challenges. -/
theorem kind15_terminal_coordinate_values (h : History) (x : State) (base : Tuple) (i : Fin 5) (b : Bin h x base) (c : Choice) :
    (tuple (coordinates h x base i (b,c))).get i = c ∧
      ∀ j, (tuple (coordinates h x base i (b,c))).get (i.succAbove j) = b.2 j :=
  AkitaTerminalForkFamily.coordinate_values h x base i b c

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily in
/-- Among all consistent worlds passing freshness, work and pool decoding, at most a k/|C| fraction accept in bins with at most k accepting choices. -/
theorem kind15_terminal_sparse_forks (h : History) (x : State) (base : Tuple) (i : Fin 5) (accept : GoodWorld h x → Prop) (k : ℕ) :
    alphabet.card * Nat.card {w // RoK.RetryBins.Sparse (coordinates h x base i) accept k w} ≤
      k * Nat.card (GoodWorld h x) :=
  AkitaTerminalForkFamily.thin h x base i accept k

open RoK.RetryBins AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily AkitaTerminalForkTrials in
/-- For more than k accepting choices, bound the mean capped draws and count tapes that find no distinct accepted choice. -/
theorem kind15_terminal_fork_retries {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (accept : GoodWorld h x → Bool) (cap k : ℕ) (positive : 0 < k)
    (many : k < (successes (coordinates h x base i) (fun w => accept w=true) b).card) :
    let pass := test i b current accept
    mean pass cap ≤ ((2^131 : ℕ) : ℚ)/k ∧
      Nat.card {tape : Fin cap → AkitaTerminalForkTrials.Word // ∀ j, pass (tape j)=false} ≤ (2^131-k)^cap :=
  AkitaTerminalForkTrials.retry i b current accept cap k positive many

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily in
/-- The work and pool reader in the changed permutation returns the five prescribed ring challenges. -/
theorem kind15_terminal_coordinate_reader (h : History) (x : State) (base : Tuple) (i : Fin 5) (b : Bin h x base) (c : Choice) :
    let w := coordinates h x base i (b,c)
    AkitaTerminalPoolReplay.reader w.val (fun s => List.ofFn s.1) x = some ((proposal i b.2 c).map ring) :=
  AkitaTerminalForkFamily.coordinate_reader h x base i b c

open RoK AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding AkitaTerminalForkFamily
  AkitaTerminalForkTrials AkitaTerminalObservedFork in
/-- Capped retries using only the observed permutation. Every returned word changes one coordinate and
passes the continuation. Count failing tapes and bound the mean number of forward and inverse calls. -/
theorem kind15_terminal_observed_fork {h : History} {x : State} {base : Tuple} (i : Fin 5) (b : Bin h x base) (current : Choice)
    (verify : Verifier) (Q : ℕ) (bounded : verify.QueryBound Q) (n k : ℕ) (positive : 0 < k)
    (many : k < (RetryBins.successes (coordinates h x base i) (fun w => AkitaTerminalForkTrials.accepted verify w=true) b).card) :
    let run := fun tape => (draws x base i b.2 current verify n tape).runCount
      (PermQuery.answer (coordinates h x base i (b,current)).val)
    (∀ tape r, (run tape).1 = some r → ∃ c : Choice, c.val = r ∧ c ≠ current ∧
      AkitaTerminalForkTrials.accepted verify (coordinates h x base i (b,c)) = true) ∧
    Nat.card {tape // (run tape).1 = none} ≤ (2^131-k)^n ∧
    ((∑ tape, (run tape).2 : ℕ) : ℚ) / ((2^131 : ℕ) : ℚ)^n ≤ (38+Q : ℕ) * (((2^131 : ℕ) : ℚ)/k) :=
  AkitaTerminalObservedFork.capped i b current verify Q bounded n k positive many

open AkitaTerminalPool AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaTerminalForkFamily AkitaTerminalForkTrials AkitaTerminalObservedGroup in
/-- For a fixed checkpoint, count pairs of good permutations and uniform tapes where the verifier
accepts but at least one of the five searches finds no accepting change to its own coordinate. -/
theorem kind15_terminal_group_fork_failure (h : History) (x : State) (base : Tuple) (verify : Verifier)
    (Q : ℕ) (bounded : verify.QueryBound Q) (n k : ℕ) (positive : 0 < k) :
    alphabet.card * Nat.card {z // Failed (h := h) (x := x) base verify n z} ≤
      Nat.card (GoodWorld h x) * (5*k*(2^131)^n + alphabet.card*(5*(2^131-k)^n)) :=
  AkitaTerminalObservedGroup.group_failure h x base verify Q bounded n k positive

open AkitaTerminalNonceInputs in
/-- At most seventeen rate-word positions can hold the ten-bit terminal work nonce. -/
theorem kind15_terminal_nonce_input_count : menu.card ≤ 17*2^1546 :=
  AkitaTerminalNonceInputs.tag_count

open AkitaTerminalInverseCoverage in
/-- Bound first discovery of a nonce-shaped input by an inverse query from empty history. -/
theorem kind15_terminal_inverse_query_loss (Q : ℕ) (room : Q ≤ 2^1600) :
    inverseLoss Q ≤ Q * ((17*2^1546 : ℕ) : ℚ) / ((2^1600+1-Q : ℕ) : ℚ) :=
  AkitaTerminalInverseCoverage.inverse_loss_le Q room

end ProtogaLattice.Claims.Deployed
