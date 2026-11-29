import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace

/-! Lemmas of the byte verifier `verifierRun`, of the replay with two answer functions of an ideal
sponge and of the transcript of a prover, with no schedule (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Section 8.2 `[KECCAK]`, Lemma 10.14, Appendix E.1 and Lemma
10.47; `Replay/VerifierRun.lean`, `Replay/VerifierRunTwin.lean`, `Replay/SoundModel.lean`).

- `Verifier.askCount_erase`, `Verifier.digestCount_erase`: the counts of the queries of the
  verifier read the erased operations only.
- `size_digestInput`, `size_eInput`, `size_tInput`, `size_eBytes`, `size_tBytes`: the bytes that
  the terminal hashes have a closed size. For `Common.terminal` they have 544 bytes and 4128 bytes
  (`size_eInput_terminal`, `size_tInput_terminal`).
- `lastBlocks_of_ok`, `lastBlocks_unique`: last blocks that pass the checks (128) and (129) of
  the terminal are the last blocks of the code. `verifierRun_blocks`: their bytes are queries of
  the verifier.
- `AgreeOn events a a'`: the answer functions `a` and `a'` agree at each squeeze of `events`.
  `Public.reideal pub ideal` is the public input with the answers `ideal` in its sponge.
  `runFrom_reideal`, `stateBefore_reideal`: a run with no stop gives the same result and the same
  state for two answer functions that agree on the events of its last state.
- `Replayer.Absorbs`, `runFrom_absorbs`: an operation that is not a work and not a draw adds only
  absorbs to the events of the sponge. `squeeze_absorbs`, `squeeze_squeezes`: suffixes of events.
- `Extract.wireAddress proof stages k`: the messages `0, …, k` of a proof as a key, with
  `path_parts`, `final_length`, `final_wire`, `final_reply` for the transcript of a prover. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf spongeOf)
open Replayer

section Counts

theorem isWork_erase (op : Op) : isWork op.erase = isWork op := by cases op <;> rfl

theorem Op.isTerminal_erase (op : Op) : op.erase.isTerminal = op.isTerminal := by
  cases op <;> rfl

theorem Verifier.askCount_erase : ∀ (l : List (Op × ℕ)) (covered : Bool),
    Verifier.askCount (l.map eraseAt) covered = Verifier.askCount l covered
  | [], _ => rfl
  | x :: l, covered => by
      show (if isWork x.1.erase then Verifier.askCount (l.map eraseAt) true + 1
        else if isDraw x.1.erase then
          Verifier.askCount (l.map eraseAt) true + (if covered then 0 else 1)
        else Verifier.askCount (l.map eraseAt) false) =
        (if isWork x.1 then Verifier.askCount l true + 1
        else if isDraw x.1 then Verifier.askCount l true + (if covered then 0 else 1)
        else Verifier.askCount l false)
      rw [isWork_erase, isDraw_erase, Verifier.askCount_erase l true,
        Verifier.askCount_erase l false]

theorem Verifier.digestCount_erase : ∀ l : List (Op × ℕ),
    Verifier.digestCount (l.map eraseAt) = Verifier.digestCount l
  | [] => rfl
  | x :: l => by
      show Verifier.digestCount (l.map eraseAt) + (if x.1.erase.isTerminal then 2 else 0) =
        Verifier.digestCount l + (if x.1.isTerminal then 2 else 0)
      rw [Op.isTerminal_erase, Verifier.digestCount_erase l]

end Counts

section Sizes

theorem size_foldl_bytes {α : Type} (g : α → ByteArray) (n : ℕ) :
    ∀ (l : List α) (init : ByteArray), (∀ a ∈ l, (g a).size = n) →
      (l.foldl (fun out a => out ++ g a) init).size = init.size + l.length * n
  | [], _, _ => by simp
  | a :: l, init, sized => by
      rw [List.foldl_cons, size_foldl_bytes g n l _ fun x member =>
        sized x (List.mem_cons_of_mem a member), ByteArray.size_append,
        sized a List.mem_cons_self, List.length_cons]
      ring

theorem size_foldl_array {α β : Type} (g : α → Array β) (n : ℕ) :
    ∀ (l : List α) (init : Array β), (∀ a ∈ l, (g a).size = n) →
      (l.foldl (fun out a => out ++ g a) init).size = init.size + l.length * n
  | [], _, _ => by simp
  | a :: l, init, sized => by
      rw [List.foldl_cons, size_foldl_array g n l _ fun x member =>
        sized x (List.mem_cons_of_mem a member), Array.size_append,
        sized a List.mem_cons_self, List.length_cons]
      ring

theorem Setup.size_littleEndian (count value : ℕ) :
    (Setup.littleEndian count value).size = count := by
  simp [Setup.littleEndian, ByteArray.size]

theorem size_digestHeader :
    ("akita-pcs/field-digest/v8".toUTF8 ++ ByteArray.mk (Array.replicate 7 0)).size = 32 := by
  decide

/-- The bytes that `fieldDigest` hashes: 32 bytes of the tag and 8 bytes for each word. -/
theorem size_digestInput (values : Array Fq) :
    (digestInput values).size = 32 + 8 * values.size := by
  unfold digestInput
  rw [← Array.foldl_toList, size_foldl_bytes _ 8 _ _ fun a _ => Setup.size_littleEndian 8 _,
    size_digestHeader, Array.length_toList, Nat.mul_comm]

theorem size_eInput {d : ℕ} [NeZero d] (y : Rq d) : (eInput y).size = 32 + 8 * d := by
  rw [eInput, size_digestInput, Poly.size_ofFn]

theorem size_tInput (S : Shape) (rows : ℕ → Rq S.innerDegree) :
    (tInput S rows).size = 32 + 8 * (S.innerRank * S.innerDegree) := by
  rw [tInput, size_digestInput, size_foldl_array _ S.innerDegree _ _ fun r _ =>
    Poly.size_ofFn _ _, List.length_range]
  simp

/-- The bytes of the last block of `e` of the shape `Common.terminal` that the terminal hashes: 544 bytes. -/
theorem size_eInput_terminal (y : Rq Common.terminal.innerDegree) : (eInput y).size = 544 :=
  size_eInput y

/-- The bytes of the last block of `t` of the shape `Common.terminal` that the terminal hashes: 4128 bytes. -/
theorem size_tInput_terminal (rows : ℕ → Rq Common.terminal.innerDegree) :
    (tInput Common.terminal rows).size = 4128 :=
  size_tInput Common.terminal rows

theorem size_eBytes (S : Shape) (eLast : Array Fq) :
    (eBytes S eLast).size = 32 + 8 * S.innerDegree := by
  rw [eBytes, size_digestInput, Poly.canon, Poly.size_ofFn]

theorem size_tBytes (S : Shape) (tLast : List (Array Fq)) :
    (tBytes S tLast).size = 32 + 8 * (tLast.length * S.innerDegree) := by
  rw [tBytes, size_digestInput, size_foldl_array _ S.innerDegree _ _ fun x _ => by
    rw [Poly.canon, Poly.size_ofFn]]
  simp

theorem length_mapM {α β : Type} (f : α → Option β) : ∀ (l : List α) {out : List β},
    l.mapM f = some out → out.length = l.length
  | [], out, found => by
      cases found
      rfl
  | a :: l, out, found => by
      rw [List.mapM_cons] at found
      cases first : f a with
      | none =>
          rw [first] at found
          cases found
      | some b =>
          rw [first] at found
          cases rest : l.mapM f with
          | none =>
              rw [rest] at found
              cases found
          | some tail =>
              rw [rest] at found
              cases found
              exact congrArg Nat.succ (length_mapM f l rest)

/-- The last block of `t` of the code has one ring element for each row of `A`. -/
theorem lastBlocks_length (S : Shape) {cap : ℕ} {P : Golomb.Params} {setup : Array Fq}
    {msgs : TerminalMessages} {ch : TerminalChallenges} {eLast : Array Fq}
    {tLast : List (Array Fq)}
    (found : lastBlocks S cap P setup msgs ch = some (eLast, tLast)) :
    tLast.length = S.innerRank := by
  unfold lastBlocks at found
  split at found
  · cases found
  · split at found
    · split at found
      · split at found
        · cases found
        · split at found
          · cases found
          · split at found
            · cases found
            · rename_i rows
              cases found
              exact (length_mapM _ _ rows).trans List.length_range
      · cases found
    · cases found

end Sizes

section Blocks

variable (S : Shape) {E : Type} [CommRing E] [Algebra Zq E] [Degree2 E]

/-- A terminal that accepts has a payload that decodes and last blocks. -/
theorem lastBlocks_of_ok {digest : ByteArray → ByteArray} {cap : ℕ} {P : Golomb.Params}
    {setup : Array Fq} {msgs : TerminalMessages} {ch : TerminalChallenges} {out : TerminalValues}
    (ok : terminalRun S digest cap P setup msgs ch = .ok out) :
    ∃ blocks z, Golomb.decode P msgs.payload = some z ∧
      lastBlocks S cap P setup msgs ch = some blocks := by
  unfold terminalRun at ok
  cases decoded : Golomb.decode P msgs.payload with
  | none =>
      rw [decoded] at ok
      cases ok
  | some z =>
      rw [decoded] at ok
      dsimp only at ok
      unfold terminalChecks at ok
      by_cases norm : centeredNormSq z ≤ cap
      · by_cases valid : ch.fold.length = S.blocks ∧
            ch.fold.all (sparseValid S.innerDegree) = true
        · rw [ite_eq_left norm, ite_eq_left valid] at ok
          cases inverse : Poly.inverse (Nat.log 2 S.innerDegree)
              (challenge S ch (S.blocks - 1)) with
          | none =>
              rw [inverse] at ok
              cases ok
          | some inv =>
              rw [inverse] at ok
              dsimp only at ok
              cases recovered : recover S (challenge S ch (S.blocks - 1)) inv (folded S msgs ch)
                  (reduced S ch z) with
              | none =>
                  rw [recovered] at ok
                  cases ok
              | some eLast =>
                  rw [recovered] at ok
                  dsimp only at ok
                  cases rows : tLastOf S msgs ch inv
                      ((List.range S.innerRank).map (aRow S setup z)) with
                  | none =>
                      rw [rows] at ok
                      cases ok
                  | some tLast =>
                      exact ⟨(eLast, tLast), z, rfl, by
                        simp only [lastBlocks, decoded, norm, valid, and_self, ↓reduceIte,
                          inverse, recovered, rows]⟩
        · rw [ite_eq_left norm, ite_eq_right valid] at ok
          cases ok
      · rw [ite_eq_right norm] at ok
        cases ok

/-- Last blocks that pass the checks (128) and (129) of the terminal are the last blocks of the
code: the bytes that the terminal hashes for them are `eBytes` and `tBytes` of the blocks of the
code. -/
theorem lastBlocks_unique (quarter : 4 * (S.innerDegree / 4) = S.innerDegree)
    (blocks : 1 ≤ S.blocks) (power : 2 ^ Nat.log 2 S.innerDegree = S.innerDegree) {cap : ℕ}
    {P : Golomb.Params} {setup : Array Fq} {msgs : TerminalMessages} {ch : TerminalChallenges}
    {eBlock : Array Fq} {tBlock : List (Array Fq)} {z : Array ℤ}
    (found : lastBlocks S cap P setup msgs ch = some (eBlock, tBlock))
    (decoded : Golomb.decode P msgs.payload = some z) {eLast : Rq S.innerDegree}
    {tLast : ℕ → Rq S.innerDegree}
    (evaluation : ∑ i, challengesOf S ch i * partialsOf S msgs eLast i =
      traceContract (subfield (E := E) quarter).toRingHom
        (fun x : Fin S.blockLength => eqAt ((positionPoint S ch.point).map Ext.into) x)
        (gadget S.sourceBase (zSource S z)))
    (inner : (matrixOf S setup).mulVec (zSource S z) =
      ∑ i, challengesOf S ch i • stateOf S msgs tLast i) :
    eInput eLast = eBytes S eBlock ∧ tInput S tLast = tBytes S tBlock := by
  unfold lastBlocks at found
  rw [decoded] at found
  dsimp only at found
  split at found
  swap
  · cases found
  split at found
  swap
  · cases found
  split at found
  · cases found
  rename_i inv invFound
  split at found
  · cases found
  rename_i block recovered
  split at found
  · cases found
  rename_i rowBlocks rows
  cases found
  have inverse := inverse_mul' power invFound
  obtain rfl := recover_eq S recovered
  have rowsSome : tLastOf S msgs ch inv ((List.range S.innerRank).map (aRow S setup z)) =
      some ((List.range S.innerRank).map fun r => Poly.mul S.innerDegree inv
        (Poly.sub S.innerDegree (aRow S setup z r) (tPartial S msgs ch r))) := by
    refine mapM_some _ _ _ fun r member => ?_
    rw [List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range (List.mem_range.mp member), Option.map_some, Option.getD_some]
    exact recover_some S inverse
  rw [rowsSome] at rows
  obtain rfl := Option.some.inj rows
  have eSame : eLast = Poly.toRq S.innerDegree (Poly.mul S.innerDegree inv
      (Poly.sub S.innerDegree (reduced S ch z) (folded S msgs ch))) :=
    (solution_iff S inverse eLast).mp
      (((sum_partials (S := S) blocks msgs ch eLast).symm.trans evaluation).trans
        (toRq_reduced (E := E) S quarter ch z).symm)
  have tSame : ∀ r < S.innerRank, tLast r = Poly.toRq S.innerDegree (Poly.mul S.innerDegree inv
      (Poly.sub S.innerDegree (aRow S setup z r) (tPartial S msgs ch r))) := fun r small => by
    have row := congrFun inner ⟨r, small⟩
    rw [sum_state (S := S) blocks] at row
    exact (solution_iff S inverse (tLast r)).mp
      (row.symm.trans (toRq_aRow S setup z ⟨r, small⟩).symm)
  refine ⟨?_, ?_⟩
  · show digestInput (Poly.ofFn S.innerDegree fun k => Fq.ofNat (coeff eLast k).val) =
      digestInput (Poly.canon S.innerDegree _)
    rw [eSame, Poly.canon_toRq]
  · unfold tInput tBytes
    rw [List.foldl_map]
    congr 1
    refine List.foldl_ext _ _ _ fun out r member => ?_
    rw [tSame r (List.mem_range.mp member), Poly.canon_toRq]

end Blocks

section Queries

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
  {messages : Array Message} {rest : ℕ}

/-- An accepted proof: the statement has the shape of the schedule row, the layout takes the
plan, and the replay of the decoded messages has no stop. -/
theorem replay_of_accepted
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) :
    pub.shaped = true ∧
      script pub.layout pub.plan = .ok (pub.withOracles fs hash).sealed.ops ∧
      (replay (pub.withOracles fs hash).sealed (pub.withOracles fs hash).sealed.ops proof
        messages).1 = none := by
  obtain ⟨shaped, ran⟩ := (verifyProof_accept_iff _ _).mp accepted
  have scripted : script (pub.withOracles fs hash).sealed.layout
      (pub.withOracles fs hash).sealed.plan = .ok (pub.withOracles fs hash).sealed.ops :=
    verifyProof_scripted ran
  refine ⟨shaped, scripted, ?_⟩
  rw [verifyProof_script _ proof scripted] at ran
  obtain ⟨messages', rest', decoded', -, stops⟩ := (verifyBytes_accept _ _ _).mp ran
  rw [decoded] at decoded'
  cases decoded'
  rcases stop : (replay (pub.withOracles fs hash).sealed (pub.withOracles fs hash).sealed.ops
    proof messages).1 with _ | (_ | _ | _)
  · rfl
  · exact absurd stop (stops _ _).1
  · exact absurd stop (stops _ _).2.1
  · exact absurd stop (stops _ "").2.2

theorem terminalWith_ok {i level : ℕ} {r : Option (Except String TerminalValues)}
    {s : Replayer} (ok : (((terminalWith i level r).run).run s).1 = .ok ()) :
    ∃ out, r = some (.ok out) := by
  rcases r with _ | _ | out
  · cases ok
  · cases ok
  · exact ⟨out, rfl⟩

theorem inr_strOf_congr {Fs : Type} {a b : ByteArray} (same : a = b) (short : a.size ≤ D) :
    (Sum.inr (strOf a short) : Fs ⊕ Sponge.Str D) = Sum.inr (strOf b (same ▸ short)) := by
  subst same
  rfl

/-- For an accepted proof and the terminal of its script: the setup prefix of the terminal, the
response of its payload and the last blocks of the code, whose bytes are queries of the
verifier. -/
theorem verifierRun_blocks
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    {c level : ℕ}
    (at_ : (pub.withOracles fs hash).sealed.ops[c]? = some (.terminal level)) :
    ∃ (setup eBlock : Array Fq) (tBlock : List (Array Fq)) (z : Array ℤ),
      (pub.withOracles fs hash).sealed.setupFor pub.layout.terminal.setupCount = some setup ∧
      Golomb.decode pub.layout.terminal.params (terminalMessagesIn (stateBefore
        (pub.withOracles fs hash).sealed proof messages (pub.withOracles fs hash).sealed.ops c)
        level).payload = some z ∧
      lastBlocks pub.layout.terminal.shape pub.layout.terminal.limit pub.layout.terminal.params
        setup
        (terminalMessagesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
          (pub.withOracles fs hash).sealed.ops c) level)
        (terminalChallengesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
          (pub.withOracles fs hash).sealed.ops c) level) = some (eBlock, tBlock) ∧
      (∀ short, Sum.inr (strOf (eBytes pub.layout.terminal.shape eBlock) short) ∈
        (verifierRun pub proof).trace fs hash) ∧
      ∀ short, Sum.inr (strOf (tBytes pub.layout.terminal.shape tBlock) short) ∈
        (verifierRun pub proof).trace fs hash := by
  obtain ⟨shaped, scripted, none_⟩ := replay_of_accepted pub proof fs hash accepted decoded
  obtain ⟨before, stepped⟩ :=
    replay_step_ok (pub.withOracles fs hash).sealed proof messages none_ at_
  rw [step_terminal] at stepped
  obtain ⟨out, value⟩ := terminalWith_ok stepped
  have value' : ((pub.withOracles fs hash).sealed.setupFor pub.layout.terminal.setupCount).map
      (fun setup => terminalRun pub.layout.terminal.shape (digestOf hash)
        pub.layout.terminal.limit pub.layout.terminal.params setup
        (terminalMessagesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
          (pub.withOracles fs hash).sealed.ops c) level)
        (terminalChallengesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
          (pub.withOracles fs hash).sealed.ops c) level)) = some (.ok out) := value
  cases expanded : (pub.withOracles fs hash).sealed.setupFor
      pub.layout.terminal.setupCount with
  | none =>
      rw [expanded] at value'
      cases value'
  | some setup =>
      rw [expanded, Option.map_some] at value'
      obtain ⟨⟨eBlock, tBlock⟩, z, decodedZ, found⟩ :=
        lastBlocks_of_ok _ (Option.some.inj value')
      have listed : blocksIn pub.sealed (stateBefore (pub.withOracles fs hash).sealed proof
          messages (pub.withOracles fs hash).sealed.ops c) level = some (eBlock, tBlock) :=
        (congrArg (fun o : Option (Array Fq) => o.bind fun setup =>
          lastBlocks pub.layout.terminal.shape pub.layout.terminal.limit
            pub.layout.terminal.params setup
            (terminalMessagesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
              (pub.withOracles fs hash).sealed.ops c) level)
            (terminalChallengesIn (stateBefore (pub.withOracles fs hash).sealed proof messages
              (pub.withOracles fs hash).sealed.ops c) level)) expanded).trans found
      obtain ⟨eAsked, tAsked⟩ := verifierRun_digests pub proof fs hash shaped scripted decoded
        at_ before listed
      exact ⟨setup, eBlock, tBlock, z, rfl, decodedZ, found, eAsked, tAsked⟩

end Queries

section Agree

/-- The answer functions `a` and `a'` agree at each squeeze of `events`. -/
def AgreeOn (events : List Duplex.Event) (a a' : List Duplex.Event → ℕ → ByteArray) : Prop :=
  ∀ before count, (Duplex.Event.squeeze count :: before) <:+ events →
    a before count = a' before count

variable {events early : List Duplex.Event} {a a' : List Duplex.Event → ℕ → ByteArray}

theorem AgreeOn.refl (events : List Duplex.Event) (a : List Duplex.Event → ℕ → ByteArray) :
    AgreeOn events a a := fun _ _ _ => rfl

theorem AgreeOn.symm (agree : AgreeOn events a a') : AgreeOn events a' a :=
  fun before count inside => (agree before count inside).symm

theorem AgreeOn.suffix (suffix : early <:+ events) (agree : AgreeOn events a a') :
    AgreeOn early a a' :=
  fun before count inside => agree before count (inside.trans suffix)

/-- Two tables with the same answers at the base of each squeeze of the events give answer
functions that agree on the events. -/
theorem agreeOn_answerOf {L B C S : ℕ} {fs fs' : Sponge.Base L B C → Sponge.Y S C}
    (same : ∀ before count (base : Sponge.Base L B C) (sub : Sponge.Sub S C),
      (Duplex.Event.squeeze count :: before) <:+ events →
      split before count = some (base, sub) → fs base = fs' base) :
    AgreeOn events (answerOf fs) (answerOf fs') := by
  intro before count inside
  cases found : (split before count : Option (Sponge.Base L B C × Sponge.Sub S C)) with
  | none => rw [Sponge.answerOf_none fs found, Sponge.answerOf_none fs' found]
  | some pair =>
      obtain ⟨base, sub⟩ := pair
      rw [Sponge.answerOf_some fs found, Sponge.answerOf_some fs' found,
        same before count base sub inside found]

end Agree

/-- The public input with the answers `ideal` in its sponge. -/
abbrev Public.reideal (pub : Public) (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    Public :=
  pub.withSponge (pub.sponge.reideal ideal)

theorem Public.reideal_self {pub : Public} {a : List Duplex.Event → ℕ → ByteArray}
    (ideal : pub.sponge.ideal = some a) : pub.reideal (some a) = pub := by
  have sponge : pub.sponge.reideal (some a) = pub.sponge := by
    rw [← ideal]
    rfl
  show ({ pub with sponge := pub.sponge.reideal (some a) } : Public) = pub
  rw [sponge]

/-- The sponge of the code with the answers of a table is the empty sponge with these answers. -/
theorem Public.withSponge_spongeOf {L B C S : ℕ} (pub : Public)
    (fs : Sponge.Base L B C → Sponge.Y S C) :
    pub.withSponge (spongeOf fs) = (pub.withSponge Duplex.empty).reideal (some (answerOf fs)) :=
  rfl

namespace Replayer

theorem core_reideal (s : Replayer) (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    core (reideal s ideal) = core s := rfl

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- An operation that is not a work with bits and not a draw asks nothing. -/
theorem asks_none (s : Replayer) {op : Op}
    (quiet : ¬((∃ site level bits, op = .work site level bits ∧ bits ≠ 0) ∨ isDraw op = true)) :
    asks proof messages s op = none := by
  cases op with
  | work site level bits =>
      have zero : bits = 0 := by
        by_contra positive
        exact quiet (Or.inl ⟨site, level, bits, rfl, positive⟩)
      simp only [asks, zero, ↓reduceIte]
  | challenge key count => exact absurd (Or.inr rfl) quiet
  | squeeze level group G => exact absurd (Or.inr rfl) quiet
  | _ => rfl

/-- A run with no stop gives the same result and the same state for two answer functions that
agree at each squeeze of the events of its last state. -/
theorem runFrom_reideal : ∀ (l : List (Op × ℕ)) (s : Replayer)
    {a a' : List Duplex.Event → ℕ → ByteArray}, s.sponge.ideal = some a →
    (runFrom pub proof messages l s).1 = .ok () →
    AgreeOn (runFrom pub proof messages l s).2.sponge.events a a' →
    runFrom pub proof messages l (reideal s (some a')) =
      (.ok (), reideal (runFrom pub proof messages l s).2 (some a'))
  | [], _, _, _, _, _, _ => rfl
  | x :: l, s, a, a', ideal, ok, agree => by
      obtain ⟨stepped, tail⟩ := (runFrom_cons_fst pub proof messages x l s).mp ok
      rw [runFrom_cons_snd pub proof messages x l s stepped] at agree ⊢
      obtain ⟨grown, later⟩ := runFrom_suffix pub proof messages l
        (((step pub proof messages x.2 x.1).run).run s).2
      have blind : BlindAt (step pub proof messages x.2 x.1) s (some a') := by
        refine step_reideal pub proof messages x.2 x.1 s ideal fun p asked => ?_
        by_cases squeezes : (∃ site level bits, x.1 = .work site level bits ∧ bits ≠ 0) ∨
            isDraw x.1 = true
        · obtain ⟨events, count, found, after⟩ :=
            step_asked pub proof messages x.2 x.1 s squeezes stepped
          obtain rfl : p = (events, count) := Option.some.inj (asked.symm.trans found)
          refine agree events count ⟨grown, ?_⟩
          rw [later, after]
        · rw [asks_none proof messages s squeezes] at asked
          cases asked
      have kept : (((step pub proof messages x.2 x.1).run).run s).2.sponge.ideal = some a :=
        (Eq.symm (step_kept pub proof messages x.2 x.1 s)).trans ideal
      unfold BlindAt at blind
      rw [stepped] at blind
      rw [runFrom_cons, blind]
      exact runFrom_reideal l _ kept tail agree

end Replayer

section States

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  {a a' : List Duplex.Event → ℕ → ByteArray}

theorem channelStart_reideal (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    channelStart (pub.reideal ideal) = reideal (channelStart pub) ideal :=
  congrArg (fun d => (⟨d, 0, {}, {}, {}, {}⟩ : Replayer))
    (channel_reideal pub.session pub.descriptor pub.sponge ideal)

variable {pub}

/-- The run before the operation `c` with the answers `a'` in the sponge of the public input: it
has no stop, and its last state is the state of the run with the answers `a`, when `a` and `a'`
agree on the events of this state. -/
theorem stateBefore_reideal (ideal : pub.sponge.ideal = some a) (c : ℕ)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (agree : AgreeOn (stateBefore pub proof messages pub.ops c).sponge.events a a') :
    (runFrom (pub.reideal (some a')) proof messages
        ((pub.reideal (some a')).ops.zipIdx.toList.take c)
        (channelStart (pub.reideal (some a')))).1 = .ok () ∧
      stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops c =
        reideal (stateBefore pub proof messages pub.ops c) (some a') := by
  have start : (channelStart pub).sponge.ideal = some a := by
    simp only [channelStart, channel, Duplex.absorb_ideal]
    exact ideal
  have run := runFrom_reideal pub proof messages _ (channelStart pub) start ran agree
  have moved : runFrom (pub.reideal (some a')) proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart (pub.reideal (some a'))) =
      (.ok (), reideal (stateBefore pub proof messages pub.ops c) (some a')) := by
    rw [channelStart_reideal]
    exact (runFrom_withSponge pub proof messages _ _ _).trans run
  exact ⟨congrArg Prod.fst moved, congrArg Prod.snd moved⟩

end States

namespace Replayer

/-- The events of the second sponge are new absorbs and the events of the first. -/
def Absorbs (a b : Duplex) : Prop :=
  ∃ new : List ByteArray, b.events = new.map Duplex.Event.absorb ++ a.events

theorem absorbs_path : Path Absorbs :=
  ⟨fun _ => ⟨[], rfl⟩, fun ⟨x, hx⟩ ⟨y, hy⟩ =>
    ⟨y ++ x, by rw [hy, hx, List.map_append, List.append_assoc]⟩⟩

theorem absorbs_absorb (bytes : ByteArray) : Moves Absorbs (absorb bytes) := fun s =>
  ⟨[bytes], Duplex.absorb_events s.sponge bytes⟩

macro "replay_absorbs_step" : tactic => `(tactic| repeat' (first
  | with_reducible exact moves_pure absorbs_path _
  | with_reducible exact moves_throw absorbs_path _
  | with_reducible exact moves_get absorbs_path
  | with_reducible exact absorbs_absorb _
  | with_reducible exact moves_message absorbs_path _ _
  | with_reducible exact moves_recorded absorbs_path _
  | with_reducible exact moves_first absorbs_path _
  | with_reducible exact moves_pointBefore absorbs_path _
  | with_reducible exact moves_record absorbs_path _ _
  | with_reducible exact moves_value absorbs_path _ _ _
  | with_reducible exact moves_terminalWith absorbs_path _ _ _
  | with_reducible exact moves_checkWith absorbs_path _ _ _ _ _
  | with_reducible exact moves_mapM absorbs_path (fun _ => moves_recorded absorbs_path _) _
  | with_reducible exact moves_decodeExts absorbs_path _
  | (with_reducible refine moves_modify absorbs_path fun _ => ?_; rfl)
  | refine moves_bind absorbs_path ?_ fun _ => ?_
  | split))

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The step of an operation that is not a work and not a draw adds only absorbs. -/
theorem step_absorbs (i : ℕ) (op : Op) (quiet : isWork op = false) (calm : isDraw op = false) :
    Moves Absorbs (step pub proof messages i op) := by
  cases op <;> first
    | exact Bool.noConfusion quiet
    | exact Bool.noConfusion calm
    | (simp only [step]; replay_absorbs_step)

/-- A run of operations that are not works and not draws adds only absorbs. -/
theorem runFrom_absorbs : ∀ (l : List (Op × ℕ)) (s : Replayer),
    (∀ x ∈ l, isWork x.1 = false ∧ isDraw x.1 = false) →
    Absorbs s.sponge (runFrom pub proof messages l s).2.sponge
  | [], _, _ => absorbs_path.refl _
  | x :: l, s, quiet => by
      have stepped := step_absorbs pub proof messages x.2 x.1 (quiet x List.mem_cons_self).1
        (quiet x List.mem_cons_self).2 s
      rw [runFrom_cons]
      rcases found : ((step pub proof messages x.2 x.1).run).run s with ⟨_ | _, s₁⟩
      · rw [found] at stepped
        exact stepped
      · rw [found] at stepped
        exact absorbs_path.trans stepped
          (runFrom_absorbs l s₁ fun y member => quiet y (List.mem_cons_of_mem _ member))

end Replayer

section Lists

variable {count : ℕ} {before : List Duplex.Event}

theorem absorbs_events_trans {x y z : List Duplex.Event} :
    (∃ n : List ByteArray, y = n.map Duplex.Event.absorb ++ x) →
    (∃ n : List ByteArray, z = n.map Duplex.Event.absorb ++ y) →
    ∃ n : List ByteArray, z = n.map Duplex.Event.absorb ++ x
  | ⟨n, h⟩, ⟨m, g⟩ => ⟨m ++ n, by rw [g, h, List.map_append, List.append_assoc]⟩

/-- A suffix of absorbs and a list that starts with a squeeze is a suffix of the list. -/
theorem squeeze_absorbs : ∀ (new : List ByteArray) {rest : List Duplex.Event},
    (Duplex.Event.squeeze count :: before) <:+ (new.map Duplex.Event.absorb ++ rest) →
    (Duplex.Event.squeeze count :: before) <:+ rest
  | [], _, inner => inner
  | b :: new, rest, inner => by
      rw [List.map_cons, List.cons_append, List.suffix_cons_iff] at inner
      rcases inner with same | later
      · exact Duplex.Event.noConfusion (List.cons.inj same).1
      · exact squeeze_absorbs new later

/-- A suffix of squeezes and a list `base` that starts with a squeeze: the events after its
first squeeze are squeezes and `base`, or it is a suffix of `base`. -/
theorem squeeze_squeezes {base : List Duplex.Event} : ∀ (counts : List ℕ),
    (Duplex.Event.squeeze count :: before) <:+ (counts.map Duplex.Event.squeeze ++ base) →
    (∃ later : List ℕ, before = later.map Duplex.Event.squeeze ++ base) ∨
      (Duplex.Event.squeeze count :: before) <:+ base
  | [], inner => Or.inr inner
  | c :: counts, inner => by
      rw [List.map_cons, List.cons_append, List.suffix_cons_iff] at inner
      rcases inner with same | later
      · exact Or.inl ⟨counts, (List.cons.inj same).2⟩
      · exact squeeze_squeezes counts later

end Lists

theorem channelStart_absorbs (pub : Public) : Absorbs pub.sponge (channelStart pub).sponge :=
  ⟨[protocolTag ++ bytesMsg pub.descriptor, bytesMsg pub.session, sessionId], by
    show (channel pub.session pub.descriptor pub.sponge).events = _
    unfold channel
    rw [Duplex.absorb_events, Duplex.absorb_events, Duplex.absorb_events]
    rfl⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay

namespace NightstreamFPrime.Spec.Compression.Akita.Extract

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

variable {Wire Reply : Type} {stages : ℕ}

/-- The key of the stage `k` of a proof: its messages `0, …, k`. -/
def wireAddress (proof : ℕ → Wire) (stages k : ℕ) : Address Wire stages :=
  ⟨proof 0, (List.range (min k stages)).map fun j => proof (j + 1), by
    rw [List.length_map, List.length_range]
    exact Nat.min_le_right k stages⟩

theorem wireAddress_congr {proof other : ℕ → Wire} {k : ℕ}
    (same : ∀ j ≤ k, proof j = other j) (stages : ℕ) :
    wireAddress proof stages k = wireAddress other stages k := by
  refine Address.ext (same 0 (Nat.zero_le k)) ?_
  show (List.range (min k stages)).map _ = (List.range (min k stages)).map _
  refine List.map_congr_left fun j member => same (j + 1) ?_
  have below := List.mem_range.mp member
  omega

variable [Nonempty Reply] {accept : Prefix Wire Reply stages → Prop}

/-- The stage input of the stage `level` of a proof for a key table: the first message, then for
each earlier stage the answer of the table at its key and the next message. -/
theorem path_parts (proof : ℕ → Wire) (table : Address Wire stages → Reply) :
    ∀ level, level ≤ stages →
      ((transcript stages accept).path proof table level).first = proof 0 ∧
        ((transcript stages accept).path proof table level).rest =
          (List.range level).map fun j => (table (wireAddress proof stages j), proof (j + 1))
  | 0, _ => ⟨rfl, rfl⟩
  | level + 1, inside => by
      obtain ⟨first, rest⟩ := path_parts proof table level (Nat.le_of_succ_le inside)
      have length : ((transcript stages accept).path proof table level).rest.length = level := by
        rw [rest, List.length_map, List.length_range]
      have room : ((transcript stages accept).path proof table level).rest.length < stages :=
        length.trans_lt inside
      have address : ((transcript stages accept).path proof table level).address =
          wireAddress proof stages level := by
        refine Address.ext first ?_
        show ((transcript stages accept).path proof table level).rest.map Prod.snd =
          (List.range (min level stages)).map fun j => proof (j + 1)
        rw [rest, List.map_map, Nat.min_eq_left (Nat.le_of_succ_le inside)]
        rfl
      have step : (transcript stages accept).path proof table (level + 1) =
          ((transcript stages accept).path proof table level).snoc
            (table ((transcript stages accept).path proof table level).address,
              proof (((transcript stages accept).path proof table level).rest.length + 1)) room :=
        transcript_step proof _ _ room
      rw [step]
      refine ⟨first, ?_⟩
      show ((transcript stages accept).path proof table level).rest ++
          [(table ((transcript stages accept).path proof table level).address,
            proof (((transcript stages accept).path proof table level).rest.length + 1))] = _
      rw [length, address, rest, List.range_succ, List.map_append]
      rfl

variable (prover : OracleComp (Address Wire stages) Reply (ℕ → Wire))
  (table : Address Wire stages → Reply)

/-- The transcript of a prover has each stage. -/
theorem final_length : ((transcript stages accept).final prover table).rest.length = stages :=
  (congrArg List.length
    (path_parts (accept := accept) (prover.run table) table stages (Nat.le_refl _)).2).trans
    (by rw [List.length_map, List.length_range])

/-- The wire message `k` of the transcript of a prover is the message `k` of its proof. -/
theorem final_wire {k : ℕ} (le : k ≤ stages) :
    ((transcript stages accept).final prover table).wire k = prover.run table k := by
  obtain ⟨first, rest⟩ :=
    path_parts (accept := accept) (prover.run table) table stages (Nat.le_refl _)
  cases k with
  | zero => exact first
  | succ k =>
      show (((transcript stages accept).path (prover.run table) table stages).rest[k]?.map
        Prod.snd).getD _ = _
      rw [rest, List.getElem?_map, List.getElem?_range le]
      rfl

/-- The answer `k` of the transcript of a prover is the answer of the table at the key of the
messages `0, …, k` of its proof. -/
theorem final_reply {k : ℕ} (below : k < stages) :
    ((transcript stages accept).final prover table).reply k =
      some (table (wireAddress (prover.run table) stages k)) := by
  show ((transcript stages accept).path (prover.run table) table stages).rest[k]?.map Prod.fst = _
  rw [(path_parts (accept := accept) (prover.run table) table stages (Nat.le_refl _)).2,
    List.getElem?_map, List.getElem?_range below]
  rfl

end NightstreamFPrime.Spec.Compression.Akita.Extract
