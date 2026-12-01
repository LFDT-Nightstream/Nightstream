import NightstreamFPrime.Spec.Compression.Akita.Replay.Vector30

/-! The seed link of the byte verifier of a row of `key30.aks`, the shipped key: `verifyProof`,
which reads its setup from the seed, is the open verifier `verifyOpen` on the expansion of the
seed, and this expansion is the flat vector `paged` of the page streams of the seed (Akita
revision `d50f700`, `akita-types/src/proof/setup.rs`, `derive_public_matrix_prefix`,
`setup/range.rs`, `PublicMatrixDerivation::Shake256PagedV1`; ePrint 2026/1983, revision of
2026-11-23, Section 4.3 with (36), Lemma 9.1 and Theorem 10.46 with (210); `SECURITY_MODEL.md`,
`[KECCAK]`; `Replay/Prefix.lean` has `pageStream`, `paged` and `page_expand`,
`Replay/Break30.lean` has `expand_pages` and `expand_prefix`, and `Replay/Vector30.lean` has
`Lost30` and `verifyOpen_paged30`).

- `seedStreams seed pages` is the word streams of the pages of the seed: the first `4096 + 64`
  words of the SHAKE256 stream of each page (`pageStream`). `seedFlat30 seed` is `paged` of the
  2048 streams.
- `expand_paged`, `expand_ofFn`, `withVector_seed`: when `Setup.expand` gives the elements of
  whole pages for the seed, they are the canonical words of `paged (seedStreams seed pages)`.
- `Op.setupCounts`, `Replayer.step_setup`, `Replayer.runFrom_setup`, `runProof_setup`: the replay
  reads the setup array of the public input only through `Public.setupFor`, at the count of each
  `fused.end` check and at the count of the terminal.
- `counts30`: the counts of the script of `layout30` are counts of whole pages, at most 2048.
- `verifyProof_expanded30`: `verifyProof pub` is `verifyOpen { pub with setup := wide }` for the
  expansion `wide` of the seed. `verifyProof_oracles30` is the same with the two oracles.
- `wordsOf_ringOf`, `setupRows_iff30`: the setup rows of a public input are the array
  `setupRows30` exactly when they satisfy `Registered30`, have the size of the payload and are
  canonical words. `withSetup_seed30`: then the public input `pub.withSetup r (seedFlat30 seed)`
  of the experiment of `verifyOpen_paged30` is `{ pub with setup := wide }`.
- `verifyProof_seed30`, `lost30_seed`: at the streams of the seed, the verifier of the experiment
  of `verifyOpen_paged30` is `verifyProof`, and the event `Lost30` is "`verifyProof` accepts and
  the extractor returns no first certificate".

These statements have no probability. The streams of one seed are fixed words: a bound for one
seed needs the assumption that its streams are uniform (`[KECCAK]`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open Replayer

/-- The public input with the setup array `setup`. `Public.sealed` is the public input with the
empty array, and `Public.withVector` is the public input with the array of a flat vector. -/
def Public.withArray (pub : Public) (setup : Array Fq) : Public := { pub with setup }

section Pages

theorem get_of_lt {a : Array Fq} {i : ℕ} (inside : i < a.size) : Poly.get a i = a[i] := by
  unfold Poly.get
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem inside, Option.getD_some]

theorem get_append_right (a e : Array Fq) (i : ℕ) :
    Poly.get (a ++ e) (a.size + i) = Poly.get e i := by
  simp only [Poly.get, Array.getD_eq_getD_getElem?,
    Array.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]

/-- An element of the result of the loop of `Setup.expand` is the element of its page. -/
theorem pagesFrom_get {g : ℕ → Option (Array Fq)} {c : ℕ} :
    ∀ {l : List ℕ}, (∀ j ∈ l, ∀ e, g j = some e → e.size = c) → ∀ {init out : Array Fq},
      pagesFrom g l init = some out → ∀ (n : ℕ) (inside : n < l.length) {i : ℕ}, i < c →
        ∃ e, g l[n] = some e ∧ Poly.get out (init.size + n * c + i) = Poly.get e i
  | [], _, _, _, _, n, inside, _, _ => absurd inside (Nat.not_lt_zero n)
  | j :: l, sized, init, out, found, n, inside, i, small => by
      rw [pagesFrom_cons] at found
      cases page : g j with
      | none =>
          rw [page] at found
          cases found
      | some e =>
          rw [page] at found
          have width := sized j List.mem_cons_self e page
          have tail : ∀ k ∈ l, ∀ e, g k = some e → e.size = c :=
            fun k member => sized k (List.mem_cons_of_mem _ member)
          cases n with
          | zero =>
              refine ⟨e, page, ?_⟩
              rw [Nat.zero_mul, Nat.add_zero, (pagesFrom_grow tail found).2 _
                (by rw [Array.size_append, width]; omega), get_append_right]
          | succ n =>
              obtain ⟨e', at_, same⟩ :=
                pagesFrom_get tail found n (Nat.lt_of_succ_lt_succ inside) small
              refine ⟨e', at_, ?_⟩
              have index : init.size + (n + 1) * c + i = (init ++ e).size + n * c + i := by
                rw [Array.size_append, width, Nat.add_one_mul]
                omega
              rw [index, same]

/-- The word streams of the pages of a seed: the first `4096 + 64` words of 64 bits of the
SHAKE256 stream of each page, the words that `Setup.page` reads for a whole page. -/
def seedStreams (seed : ByteArray) (pages : ℕ) : Fin pages → Fin (Setup.pageSize + 64) → Word :=
  fun j => pageStream seed j (Setup.pageSize + 64)

/-- An element of a whole page of the code is the entry of the expansion of the specification of
the stream of the page, and its word is canonical. -/
theorem page_get (seed : ByteArray) (j : ℕ) {e : Array Fq}
    (found : Setup.page seed j Setup.pageSize = some e) {i : ℕ} (small : i < Setup.pageSize) :
    (Poly.get e i).toZq = Akita.Setup.expand (N := Setup.pageSize)
        (pageStream seed j (Setup.pageSize + 64)) ⟨i, small⟩ ∧
      (Poly.get e i).word.toNat < fieldModulus := by
  obtain ⟨list, size⟩ := page_toList seed j _ found
  have inside : i < e.size := size ▸ small
  have expanded := page_expand seed j _ found
  rw [get_of_lt inside]
  constructor
  · have at_ := List.getElem_of_eq expanded (i := i)
      (by rw [List.length_map, Array.length_toList]; exact inside)
    rw [List.getElem_map, List.getElem_ofFn, Array.getElem_toList] at at_
    exact at_
  · have member : e[i] ∈ e.toList := by simp
    rw [list] at member
    obtain ⟨w, -, decoded⟩ := List.mem_filterMap.mp (List.mem_of_mem_take member)
    obtain ⟨same, canonical⟩ := Fq.ofWord?_canonical decoded
    rw [same]
    exact canonical

/-- The setup expansion of the code for whole pages is the flat vector `paged` of the streams of
the pages of the seed, in canonical words. -/
theorem expand_paged (seed : ByteArray) (pages : ℕ) {wide : Array Fq}
    (found : Setup.expand seed (pages * Setup.pageSize) = some wide) :
    wide.size = pages * Setup.pageSize ∧ ∀ p : Fin (pages * Setup.pageSize),
      (Poly.get wide p).toZq = paged (seedStreams seed pages) p ∧
        (Poly.get wide p).word.toNat < fieldModulus := by
  rw [expand_pages] at found
  have sized : ∀ j ∈ List.range pages, ∀ e, Setup.page seed j Setup.pageSize = some e →
      e.size = Setup.pageSize := fun j _ e page => (page_toList seed j _ page).2
  have zero : (#[] : Array Fq).size = 0 := rfl
  have size := (pagesFrom_grow sized found).1
  rw [List.length_range, zero, Nat.zero_add] at size
  refine ⟨size, fun p => ?_⟩
  have positive : 0 < Setup.pageSize := by decide
  have block : (p : ℕ) / Setup.pageSize < pages := (Nat.div_lt_iff_lt_mul positive).mpr p.isLt
  have rest : (p : ℕ) % Setup.pageSize < Setup.pageSize := Nat.mod_lt _ positive
  obtain ⟨e, page, same⟩ := pagesFrom_get sized found ((p : ℕ) / Setup.pageSize)
    (by rw [List.length_range]; exact block) rest
  rw [List.getElem_range] at page
  rw [zero, Nat.zero_add, Nat.div_add_mod'] at same
  rw [same, paged_apply]
  exact page_get seed _ page rest

/-- A canonical word is the word of its element of `Z_q`. -/
theorem ofNat_toZq {a : Fq} (canonical : a.word.toNat < fieldModulus) :
    Fq.ofNat a.toZq.val = a := by
  unfold Fq.toZq Fq.ofNat
  rw [ZMod.val_natCast, Nat.mod_mod, Nat.mod_eq_of_lt canonical, UInt64.ofNat_toNat]

/-- The setup expansion of the code for whole pages is the array of the canonical words of
`paged (seedStreams seed pages)`. -/
theorem expand_ofFn (seed : ByteArray) (pages : ℕ) {wide : Array Fq}
    (found : Setup.expand seed (pages * Setup.pageSize) = some wide) :
    wide = Array.ofFn fun p : Fin (pages * Setup.pageSize) =>
      Fq.ofNat (paged (seedStreams seed pages) p).val := by
  obtain ⟨size, each⟩ := expand_paged seed pages found
  refine Array.ext (by rw [size, Array.size_ofFn]) fun i inside _ => ?_
  obtain ⟨value, canonical⟩ := each ⟨i, size ▸ inside⟩
  rw [Array.getElem_ofFn, ← value, ofNat_toZq canonical]
  exact (get_of_lt inside).symm

/-- The public input with the setup array of the flat vector of the streams of its seed is the
public input with the expansion of the seed. -/
theorem withVector_seed (pub : Public) (pages : ℕ) {wide : Array Fq}
    (found : Setup.expand pub.seed (pages * Setup.pageSize) = some wide) :
    pub.withVector (paged (seedStreams pub.seed pages)) = pub.withArray wide :=
  congrArg pub.withArray (expand_ofFn pub.seed pages found).symm

/-- With the expansion of the seed for `b` whole pages as the setup array, the setup prefix of
`a ≤ b` whole pages is the setup prefix of the seed. -/
theorem setupFor_expanded (pub : Public) {a b : ℕ} (le : a ≤ b) (positive : 0 < a)
    {wide : Array Fq} (found : Setup.expand pub.seed (b * Setup.pageSize) = some wide) :
    (pub.withArray wide).setupFor (a * Setup.pageSize) =
      (pub.withArray #[]).setupFor (a * Setup.pageSize) := by
  obtain ⟨short, expanded, size, same⟩ := expand_prefix pub.seed le found
  have whole := (expand_paged pub.seed b found).1
  have covered : a * Setup.pageSize ≤ wide.size := by
    rw [whole]
    exact Nat.mul_le_mul_right _ le
  have sealed := setupFor_sealed pub (count := a * Setup.pageSize)
    (Nat.mul_pos positive (by decide : 0 < Setup.pageSize))
  rw [show pub.withArray #[] = pub.sealed from rfl, sealed, expanded]
  show (if a * Setup.pageSize ≤ wide.size then some (wide.extract 0 (a * Setup.pageSize))
    else _) = some short
  rw [ite_eq_left covered]
  refine congrArg some (Array.ext ?_ fun i inside _ => ?_)
  · rw [Array.size_extract, size]
    omega
  · have below : i < a * Setup.pageSize := by
      rw [Array.size_extract] at inside
      omega
    have left := get_of_lt (a := short) (i := i) (by rw [size]; exact below)
    have right := get_of_lt (a := wide) (i := 0 + i) (by omega)
    rw [Array.getElem_extract, ← left, ← right, Nat.zero_add]
    exact (same i below).symm

end Pages

/-- The counts of the setup prefixes that the step of an operation reads: the count of the fold
of a `fused.end` check, and the count `terminal` of the terminal. -/
def Op.setupCounts (terminal : ℕ) : Op → List ℕ
  | .check _ (.fused _ F) => [F.setupCount]
  | .terminal _ => [terminal]
  | _ => []

theorem Op.setupCounts_erase (terminal : ℕ) (op : Op) :
    op.erase.setupCounts terminal = op.setupCounts terminal := by
  cases op <;> rfl

namespace Replayer

section Reads

variable (pub : Public) (a b : Array Fq) (proof : ByteArray) (messages : Array Message)

local notation "pubA" => Public.withArray pub a

local notation "pubB" => Public.withArray pub b

theorem checkStep_congr {pub pub' : Public} (i : ℕ) (key : Key) (check : Check)
    (value : ∀ s, stageValue pub s check = stageValue pub' s check)
    (held : holds pub check = holds pub' check) :
    checkStep pub i key check = checkStep pub' i key check := by
  have with_ : ∀ staged, checkWith pub i key check staged = checkWith pub' i key check staged := by
    intro staged
    cases staged with
    | some out => rfl
    | none => simp only [checkWith, held]
  simp only [checkStep, with_, value]

/-- The step of an operation reads the setup array of the public input only through
`Public.setupFor` at the counts `Op.setupCounts`. -/
theorem step_setup (i : ℕ) (op : Op)
    (same : ∀ count ∈ op.setupCounts pub.layout.terminal.setupCount,
      (pubA).setupFor count = (pubB).setupFor count) :
    step pubA proof messages i op = step pubB proof messages i op := by
  cases op with
  | check key check =>
      cases check with
      | fused level F =>
          have value : ∀ s, stageValue pubA s (.fused level F) =
              stageValue pubB s (.fused level F) := fun s => by
            show ((pubA).setupFor F.setupCount).map _ = ((pubB).setupFor F.setupCount).map _
            rw [same F.setupCount List.mem_cons_self]
          refine checkStep_congr i key _ value ?_
          show (get >>= fun s => pure (((stageValue pubA s (.fused level F)).map
              StageOut.accepts).getD false) : ReplayM Bool) = get >>= fun s => pure
            (((stageValue pubB s (.fused level F)).map StageOut.accepts).getD false)
          simp only [value]
      | _ => rfl
  | terminal level =>
      have value : ∀ s, terminalValue pubA s level = terminalValue pubB s level := fun s => by
        show ((pubA).setupFor pub.layout.terminal.setupCount).map _ =
          ((pubB).setupFor pub.layout.terminal.setupCount).map _
        rw [same _ List.mem_cons_self]
        rfl
      show (get >>= fun s => terminalWith i level (terminalValue pubA s level) : ReplayM Unit) =
        get >>= fun s => terminalWith i level (terminalValue pubB s level)
      simp only [value]
  | _ => rfl

/-- A run reads the setup array of the public input only through `Public.setupFor` at the counts
of its operations. -/
theorem runFrom_setup : ∀ (l : List (Op × ℕ)) (s : Replayer),
    (∀ x ∈ l, ∀ count ∈ x.1.setupCounts pub.layout.terminal.setupCount,
      (pubA).setupFor count = (pubB).setupFor count) →
      runFrom pubA proof messages l s = runFrom pubB proof messages l s
  | [], _, _ => rfl
  | x :: l, s, same => by
      rw [runFrom_cons, runFrom_cons,
        step_setup pub a b proof messages x.2 x.1 (same x List.mem_cons_self)]
      rcases ((step pubB proof messages x.2 x.1).run).run s with ⟨_ | _, s₁⟩
      · rfl
      · exact runFrom_setup l s₁ fun y member => same y (List.mem_cons_of_mem _ member)

end Reads

end Replayer

section Open

variable (pub : Public) (a b : Array Fq) (proof : ByteArray)

/-- The replay reads the setup array of the public input only through `Public.setupFor`, at the
counts of the operations of its script: two setup arrays with the same setup prefixes at these
counts give the same outcome. -/
theorem runProof_setup
    (same : ∀ ops, script pub.layout pub.plan = .ok ops → ∀ op ∈ ops.toList,
      ∀ count ∈ op.setupCounts pub.layout.terminal.setupCount,
        (pub.withArray a).setupFor count = (pub.withArray b).setupFor count) :
    runProof (pub.withArray a) proof = runProof (pub.withArray b) proof := by
  cases scripted : script pub.layout pub.plan with
  | error reason =>
      rw [verifyProof_plan (pub.withArray a) proof scripted,
        verifyProof_plan (pub.withArray b) proof scripted]
  | ok ops =>
      rw [verifyProof_script (pub.withArray a) proof scripted,
        verifyProof_script (pub.withArray b) proof scripted]
      congr 1
      funext messages
      unfold verdict
      rw [replay_stop, replay_stop]
      have run := runFrom_setup pub a b proof messages ops.zipIdx.toList (channelStart pub)
        fun x member count inside => by
          obtain ⟨op, index⟩ := x
          rw [Array.toList_zipIdx] at member
          obtain ⟨below, at_⟩ := List.mem_zipIdx' member
          refine same ops scripted op ?_ count inside
          rw [at_]
          exact List.getElem_mem below
      show verdictOf (match (runFrom (pub.withArray a) proof messages ops.zipIdx.toList
          (channelStart pub)).1 with
        | .ok () => none
        | .error stop => some stop) _ messages = _
      rw [run]
      rfl

/-- `verifyOpen` reads the setup array of the public input only through `Public.setupFor`, at
the counts of the operations of its script. -/
theorem verifyOpen_setup
    (same : ∀ ops, script pub.layout pub.plan = .ok ops → ∀ op ∈ ops.toList,
      ∀ count ∈ op.setupCounts pub.layout.terminal.setupCount,
        (pub.withArray a).setupFor count = (pub.withArray b).setupFor count) :
    verifyOpen (pub.withArray a) proof = verifyOpen (pub.withArray b) proof := by
  show (if pub.shaped then runProof (pub.withArray a) proof else _) =
    (if pub.shaped then runProof (pub.withArray b) proof else _)
  rw [runProof_setup pub a b proof same]

end Open

section Counts

/-- The counts of the setup prefixes that the script of `layout30` reads, in the order of its
operations: the `fused.end` check of each of the seven levels, and the terminal. -/
def counts30 : List ℕ := [65536, 2097152, 1572864, 327680, 262144, 262144, 131072, 131072]

theorem counts30_w26 :
    (skeleton (layout30 Key30.w26 0 0)).flatMap (Op.setupCounts 131072) = counts30 := by
  decide +kernel

theorem counts30_w27 :
    (skeleton (layout30 Key30.w27 0 0)).flatMap (Op.setupCounts 131072) = counts30 := by
  decide +kernel

/-- Each count of `counts30` is a count of whole pages, at most the 2048 pages of `2^23`
elements. -/
theorem counts30_pages : ∀ count ∈ counts30,
    count % Setup.pageSize = 0 ∧ 0 < count ∧ count ≤ 2048 * Setup.pageSize := by
  decide

variable {r : Key30.Row}

/-- Each setup prefix that the replay of a script of `layout30` reads has a count of whole pages,
at most 2048 pages. -/
theorem script30_counts (member : r ∈ Key30.rows) {zMax rice : ℕ} {plan : Array Run}
    {ops : Array Op} (scripted : script (layout30 r zMax rice) plan = .ok ops) {op : Op}
    (listed : op ∈ ops.toList) {count : ℕ}
    (reads : count ∈ op.setupCounts (layout30 r zMax rice).terminal.setupCount) :
    ∃ k, 0 < k ∧ k ≤ 2048 ∧ count = k * Setup.pageSize := by
  have erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, skeleton30]
  have closed : (skeleton (layout30 r 0 0)).flatMap (Op.setupCounts 131072) = counts30 := by
    simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
    rcases member with rfl | rfl
    · exact counts30_w26
    · exact counts30_w27
  rw [terminal30_reach] at reads
  have inside : count ∈ counts30 := by
    rw [← closed, ← erased]
    exact List.mem_flatMap.mpr ⟨op.erase, List.mem_map_of_mem listed,
      by rw [Op.setupCounts_erase]; exact reads⟩
  obtain ⟨whole, positive, small⟩ := counts30_pages count inside
  unfold Setup.pageSize at whole small ⊢
  exact ⟨count / 4096, by omega, by omega, by omega⟩

end Counts

section Seed

variable {r : Key30.Row}

/-- The seed link of the byte verifier of a row of `key30.aks`: `verifyProof`, which reads its
setup from the seed only, is the open verifier `verifyOpen` on the public input with the
expansion `wide` of the seed as its setup array. `found`: `Setup.expand` gives the `2^23`
elements for the seed. The replay reads the setup array only through `Public.setupFor`
(`verifyOpen_setup`), at counts of whole pages that `wide` has (`script30_counts`), and there the
prefix of `wide` is the expansion of the seed (`setupFor_expanded`). -/
theorem verifyProof_expanded30 (member : r ∈ Key30.rows) (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide) (proof : ByteArray) :
    verifyProof pub proof = verifyOpen (pub.withArray wide) proof := by
  have pages : 2 ^ Key30.setupVars = 2048 * Setup.pageSize := by decide
  rw [pages] at found
  refine (verifyOpen_setup pub wide #[] proof fun ops scripted op listed count reads => ?_).symm
  rw [layout] at scripted reads
  obtain ⟨k, positive, le, rfl⟩ := script30_counts member scripted listed reads
  exact setupFor_expanded pub le positive found

/-- `verifyProof_expanded30` with the sponge of a table `fs` and the digest of a table `hash`. -/
theorem verifyProof_oracles30 {L B C S D : ℕ} (member : r ∈ Key30.rows) (pub : Public)
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice) {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide)
    (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (proof : ByteArray) :
    verifyProof (pub.withOracles fs hash) proof =
      verifyOpen ((pub.withArray wide).withOracles fs hash) proof :=
  verifyProof_expanded30 member (pub.withOracles fs hash) layout found proof

end Seed

section Rows

variable {d count : ℕ} [NeZero d]

/-- The words of the ring elements of an array of `count·d` canonical words are the array. -/
theorem wordsOf_ringOf {data : Array Fq} (size : data.size = count * d)
    (canonical : ∀ a ∈ data, a.word.toNat < fieldModulus) :
    wordsOf (fun j : Fin count => ringOf d data j) = data := by
  have length : (wordsOf fun j : Fin count => ringOf d data j).size = count * d :=
    Array.size_ofFn
  refine Array.ext (length.trans size.symm) fun i inside here => ?_
  have below : i < count * d := by
    rw [← length]
    exact inside
  have positive := NeZero.pos d
  have block : i / d < count := (Nat.div_lt_iff_lt_mul positive).mpr below
  have rest : i % d < d := Nat.mod_lt _ positive
  have split : d * (i / d) + i % d = i := Nat.div_add_mod i d
  have next : d * (i / d + 1) = d * (i / d) + d := Nat.mul_add_one _ _
  have word : wordAt (fun j : Fin count => ringOf d data j) i = data[i].toZq := by
    unfold wordAt
    rw [dite_eq_left block]
    show coeff (ringOf d data (i / d)) (i % d) = _
    unfold ringOf
    rw [coeff_ofCoeffs _ rest]
    unfold chunk
    simp only [List.getD_eq_getElem?_getD, Array.getElem?_toList, Array.getElem?_extract]
    rw [ite_eq_left (by omega), split, Array.getElem?_eq_getElem here, Option.getD_some]
  have at_ : (wordsOf fun j : Fin count => ringOf d data j)[i] =
      Fq.ofNat (wordAt (fun j : Fin count => ringOf d data j) i).val := by
    simp only [wordsOf, Array.getElem_ofFn]
  rw [at_, word, ofNat_toZq (canonical _ (Array.getElem_mem here))]

theorem wordsOf_canonical (rows : Fin count → Rq d) :
    ∀ a ∈ wordsOf rows, a.word.toNat < fieldModulus := by
  intro a member
  obtain ⟨i, rfl⟩ := Array.mem_ofFn.mp member
  exact Fq.ofNat_canonical _

end Rows

section Payload

/-- The count of the words of a payload. -/
def payloadCount : Option ChainShape → ℕ → ℕ → ℕ
  | none, d, count => count * d
  | some c, _, _ => c.secondRank * c.secondDegree

theorem payloadWords_size : ∀ (chain : Option ChainShape) (d count : ℕ) [NeZero d]
    (rows : Payload d count chain),
    (payloadWords chain d count rows).size = payloadCount chain d count
  | none, _, _, _, _ => Array.size_ofFn
  | some _, _, _, _, _ => Array.size_ofFn

theorem payloadWords_canonical : ∀ (chain : Option ChainShape) (d count : ℕ) [NeZero d]
    (rows : Payload d count chain),
    ∀ a ∈ payloadWords chain d count rows, a.word.toNat < fieldModulus
  | none, _, _, _, rows => wordsOf_canonical rows
  | some _, _, _, _, rows => wordsOf_canonical rows

/-- `payloadWords` is a left inverse of `payloadOf` on the arrays of canonical words with the
count of the payload. -/
theorem payloadWords_payloadOf : ∀ (chain : Option ChainShape) (d count : ℕ) [NeZero d]
    (data : Array Fq), data.size = payloadCount chain d count →
    (∀ a ∈ data, a.word.toNat < fieldModulus) →
      payloadWords chain d count (payloadOf chain d count data) = data
  | none, _, _, _, _, size, canonical => wordsOf_ringOf size canonical
  | some _, _, _, _, _, size, canonical => wordsOf_ringOf size canonical

end Payload

section Registered

variable {r : Key30.Row}

/-- The payload of the setup commitment of each row of `key30.aks` has 32 words. -/
theorem rowCount30 (r : Key30.Row) :
    payloadCount ((Key30.level₁ r).shape 0).chain ((Key30.level₁ r).shape 0).outerDegree
      (((Key30.level₁ r).shape 0).slices * ((Key30.level₁ r).shape 0).outerRank) = 32 :=
  rfl

/-- The setup rows of a public input are the array `setupRows30` of the Lean commitment exactly
when their payload is the Lean commitment (`Registered30`), they have 32 words, and each word
is canonical. -/
theorem setupRows_iff30 (r : Key30.Row) (pub : Public) :
    pub.setupRows = setupRows30 r pub ↔
      Registered30 r pub ∧ pub.setupRows.size = 32 ∧
        ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus := by
  constructor
  · intro rows
    refine ⟨?_, ?_, ?_⟩
    · unfold Registered30
      rw [rows]
      exact payloadOf_setupRows30 r pub
    · rw [rows, ← rowCount30 r]
      unfold setupRows30
      exact payloadWords_size _ _ _ _
    · rw [rows]
      unfold setupRows30
      exact payloadWords_canonical _ _ _ _
  · rintro ⟨registered, size, canonical⟩
    unfold setupRows30
    rw [← registered]
    exact (payloadWords_payloadOf _ _ _ _ (size.trans (rowCount30 r).symm) canonical).symm

end Registered

section Link

variable {r : Key30.Row}

/-- The flat setup vector of the code for the streams of the 2048 pages of a seed. -/
def seedFlat30 (seed : ByteArray) : Fin (2048 * Setup.pageSize) → Zq :=
  paged (seedStreams seed 2048)

/-- The setup prefix of level 1 and the table of the setup prefix of `2^23` elements for the seed
are those for the expansion of the seed as the setup array. -/
theorem setup30_expanded (member : r ∈ Key30.rows) (pub : Public) {wide : Array Fq}
    (found : Setup.expand pub.seed (2048 * Setup.pageSize) = some wide) :
    setup30 r (pub.withArray wide) 1 = setup30 r pub.sealed 1 ∧
      flat30 (pub.withArray wide) = flat30 pub.sealed := by
  have pages : 2 ^ Key30.setupVars = 2048 * Setup.pageSize := by decide
  constructor
  · unfold setup30
    rw [fold30_reach r member 1, show reach30 1 = 512 * Setup.pageSize from by decide,
      setupFor_expanded pub (by decide) (by decide) found]
    rfl
  · unfold flat30
    rw [pages, setupFor_expanded pub (le_refl 2048) (by decide) found]
    rfl

/-- `Registered30` for the seed is `Registered30` for the expansion of the seed as the setup
array. -/
theorem registered30_expanded (member : r ∈ Key30.rows) (pub : Public) {wide : Array Fq}
    (found : Setup.expand pub.seed (2048 * Setup.pageSize) = some wide)
    (registered : Registered30 r pub.sealed) : Registered30 r (pub.withArray wide) := by
  obtain ⟨one, flat⟩ := setup30_expanded member pub found
  unfold Registered30
  rw [one, flat]
  exact registered

/-- The public input of the experiment of `verifyOpen_paged30` at the streams of the seed is the
public input with the expansion of the seed as its setup array, when the setup rows of the public
input satisfy `Registered30` for the seed, have 32 words, and each word is canonical. -/
theorem withSetup_seed30 (member : r ∈ Key30.rows) (pub : Public) {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r pub.sealed) (size : pub.setupRows.size = 32)
    (canonical : ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus) :
    pub.withSetup r (seedFlat30 pub.seed) = pub.withArray wide := by
  have pages : 2 ^ Key30.setupVars = 2048 * Setup.pageSize := by decide
  rw [pages] at found
  have rows : (pub.withArray wide).setupRows = setupRows30 r (pub.withArray wide) :=
    (setupRows_iff30 r _).mpr ⟨registered30_expanded member pub found registered, size, canonical⟩
  show (pub.withVector (paged (seedStreams pub.seed 2048))).registered r = _
  rw [withVector_seed pub 2048 found]
  exact congrArg (fun words => ({ pub.withArray wide with setupRows := words } : Public))
    rows.symm

/-- The hypotheses `registered`, `size` and `canonical` of `withSetup_seed30` hold for the public
input with the setup rows of the Lean commitment of the setup prefix of its seed. -/
theorem seed30_guard (r : Key30.Row) (pub : Public) :
    Registered30 r (pub.sealed.registered r).sealed ∧
      (pub.sealed.registered r).setupRows.size = 32 ∧
      ∀ a ∈ (pub.sealed.registered r).setupRows, a.word.toNat < fieldModulus := by
  refine ⟨registered30 r pub.sealed, ?_, ?_⟩
  · show (setupRows30 r pub.sealed).size = 32
    unfold setupRows30
    exact (payloadWords_size _ _ _ _).trans (rowCount30 r)
  · show ∀ a ∈ setupRows30 r pub.sealed, a.word.toNat < fieldModulus
    unfold setupRows30
    exact payloadWords_canonical _ _ _ _

/-- The verifier of the experiment of `verifyOpen_paged30` at the streams of the seed is the byte
verifier `verifyProof`: `verifyOpen` for the public input `pub.withSetup r (seedFlat30 pub.seed)`
with the sponge of `fs` and the digest of `hash` is `verifyProof` for `pub` with them. `found`:
`Setup.expand` gives the `2^23` elements for the seed. `registered`, `size`, `canonical`: the
setup rows of `pub` are the canonical words of the Lean commitment of the setup prefix of the
seed (the premise of Akita Lemma 9.1). -/
theorem verifyProof_seed30 {L B C S D : ℕ} (member : r ∈ Key30.rows) (pub : Public)
    {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice) {wide : Array Fq}
    (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r pub.sealed) (size : pub.setupRows.size = 32)
    (canonical : ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus)
    (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (proof : ByteArray) :
    verifyOpen ((pub.withSetup r (seedFlat30 pub.seed)).withOracles fs hash) proof =
      verifyProof (pub.withOracles fs hash) proof := by
  rw [withSetup_seed30 member pub found registered size canonical]
  exact (verifyProof_oracles30 member pub layout found fs hash proof).symm

end Link

section Event

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The event `Lost30` of `verifyOpen_paged30` at the streams of the seed is an event of the byte
verifier `verifyProof`: `verifyProof` accepts the bytes of the adversary for the public input
`pub`, with the table `seen` of the sponge of the recording prover and the digest function
`hash`, and the extractor of `Key30.Tower.body` returns no first certificate. The recording
prover and the extractor are those of the public input `pub.withArray wide`, with the expansion
`wide` of the seed as its setup array. The hypotheses are those of `verifyProof_seed30`. -/
theorem lost30_seed {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
    {wide : Array Fq} (found : Setup.expand pub.seed (2 ^ Key30.setupVars) = some wide)
    (registered : Registered30 r pub.sealed) (size : pub.setupRows.size = 32)
    (canonical : ∀ a ∈ pub.setupRows, a.word.toNat < fieldModulus) (budget : ℕ)
    (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) :
    Lost30 (E := E) member blocks (fun _ => pub) (fun _ => adversary) budget
        (seedFlat30 pub.seed) table aux hash tape ↔
      verifyProof
          (pub.withOracles ((model30 (E := E) member).seen blocks (pub.withArray wide) adversary
            table aux hash) hash)
          (adversary.eval ((model30 (E := E) member).seen blocks (pub.withArray wide) adversary
            table aux hash) hash) = .verdict .accept ∧
        ¬ ∃ certificate,
          Checkpoint.extract (blocks.body (E := E) member (pub.withArray wide) total)
            ((model30 (E := E) member).closedProver blocks
              ((pub.withArray wide).withSponge Duplex.empty) aux hash
              (openGame (pub.withArray wide) adversary))
            budget table tape = some (Sum.inl certificate) := by
  unfold Lost30
  dsimp only
  rw [withSetup_seed30 member pub found registered size canonical,
    verifyProof_oracles30 member pub layout found]
  exact Iff.rfl

end Event

end NightstreamFPrime.Spec.Compression.Akita.Replay
