import ProtogaLattice.Proofs.Compression.Game.BitCode
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# Canonical codes of a game's views and moves, from a code at each node

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

`Restorer.Codes` is a parameter of the class `Restorer.Prints` and nothing is asked of it. This
file builds one value of it from a `BitCode` at each node of the game, by recursion on the
game, and proves what makes that value a code and not a device.

* `BitCodes g`: a `BitCode` of the coins of each draw and of the message of each receive.
* `BitCodes.pos`, `BitCodes.readPos`, `BitCodes.SizedPos`, `BitCodes.readPos_pos`: a position
  is written node by node and read back when every message on it is sized.
* `BitCodes.event`, `BitCodes.readEvent`, `BitCodes.SizedEvent`, `BitCodes.view`,
  `BitCodes.view_injective`: the view is the events' codes one after another, and two lists
  of sized events with one view are equal.
* `BitCodes.moveBits`, `BitCodes.readMove`, `BitCodes.SizedMove`,
  `BitCodes.readMove_moveBits`: a sized move is read back from its code.
* `BitCodes.codes`: **the canonical codes.**
* `BitCodes.Within`, `BitCodes.pos_length_le`, `BitCodes.event_length_le`,
  `BitCodes.moveBits_length_le`, `BitCodes.view_length_le`: the codes' lengths, from a bound
  `w` on the nodes' widths and a bound `d` on the game's depth.
* `BitCodes.codes_reads`, `BitCodes.exists_prints_of_sized`, `BitCodes.view_nil`,
  `BitCodes.view_append`: **the codes are not the two devices.** Every sized move is read, so
  no sized prover is left out by an unread move, and every family of sized provers is printed
  within some profile. The view of no event is the empty string and the view of a list is its
  events' codes in order, each a function of that event alone, so the view holds the events
  and no move.
* `BitCodes.bind`, `BitCodes.Within.bind`, `BitCodes.Within.mono`, `BitCodes.ite`,
  `BitCodes.Within.ite`: the codes of a game followed by another, and of a game chosen by a
  condition.
-/

namespace ProtogaLattice.Compression.Game

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame

variable {T F α β γ : Type}

/-- **A code at each node of a game**: of the coins of each draw and of the message of each
receive. -/
def BitCodes : Game β → Type
  | pure _ => Unit
  | draw C _ next => BitCode C × ∀ c, BitCodes (next c)
  | recv M next => BitCode M × ∀ m, BitCodes (next m)

namespace BitCodes

/-- **A position's bits**: at each node a bit that says whether the path goes on, and then the
coins or the message taken there. -/
def pos : (g : Game β) → BitCodes g → Pos g → List Bool
  | pure _, _, _ => []
  | draw _ _ _, _, none => [false]
  | draw _ _ next, K, some ⟨c, p⟩ => true :: (K.1.encode c ++ pos (next c) (K.2 c) p)
  | recv _ _, _, none => [false]
  | recv _ next, K, some ⟨m, p⟩ => true :: (K.1.encode m ++ pos (next m) (K.2 m) p)

/-- The position at the front of a string, with the rest of the string. -/
def readPos : (g : Game β) → BitCodes g → List Bool → Option (Pos g × List Bool)
  | pure _, _, bits => some ((), bits)
  | draw _ _ next, K, bits =>
    match bits with
    | [] => none
    | false :: rest => some (none, rest)
    | true :: rest => (K.1.read rest).bind fun x =>
        (readPos (next x.1) (K.2 x.1) x.2).map fun y => (some ⟨x.1, y.1⟩, y.2)
  | recv _ next, K, bits =>
    match bits with
    | [] => none
    | false :: rest => some (none, rest)
    | true :: rest => (K.1.read rest).bind fun x =>
        (readPos (next x.1) (K.2 x.1) x.2).map fun y => (some ⟨x.1, y.1⟩, y.2)

/-- **A position of the declared sizes**: every coin and message on its path is sized. -/
def SizedPos : (g : Game β) → BitCodes g → Pos g → Prop
  | pure _, _, _ => True
  | draw _ _ _, _, none => True
  | draw _ _ next, K, some ⟨c, p⟩ => K.1.Sized c ∧ SizedPos (next c) (K.2 c) p
  | recv _ _, _, none => True
  | recv _ next, K, some ⟨m, p⟩ => K.1.Sized m ∧ SizedPos (next m) (K.2 m) p

/-- **A sized position is read back** from the front of a string. -/
theorem readPos_pos : ∀ (g : Game β) (K : BitCodes g) (p : Pos g), SizedPos g K p →
    ∀ rest, readPos g K (pos g K p ++ rest) = some (p, rest)
  | pure _, _, _, _, _ => rfl
  | draw _ _ _, _, none, _, _ => rfl
  | draw _ _ next, K, some ⟨c, p⟩, sized, rest => by
    show (K.1.read ((K.1.encode c ++ pos (next c) (K.2 c) p) ++ rest)).bind _ = _
    rw [List.append_assoc, K.1.read_encode_append sized.1, Option.bind_some,
      readPos_pos (next c) (K.2 c) p sized.2 rest]
    rfl
  | recv _ _, _, none, _, _ => rfl
  | recv _ next, K, some ⟨m, p⟩, sized, rest => by
    show (K.1.read ((K.1.encode m ++ pos (next m) (K.2 m) p) ++ rest)).bind _ = _
    rw [List.append_assoc, K.1.read_encode_append sized.1, Option.bind_some,
      readPos_pos (next m) (K.2 m) p sized.2 rest]
    rfl

/-- The codes of the game from a position's node. -/
def node : (g : Game β) → BitCodes g → (p : Pos g) → BitCodes (Pos.node g p)
  | pure _, K, _ => K
  | draw _ _ _, K, none => K
  | draw _ _ next, K, some ⟨c, p⟩ => node (next c) (K.2 c) p
  | recv _ _, K, none => K
  | recv _ next, K, some ⟨m, p⟩ => node (next m) (K.2 m) p

/-- The code of the coins of one restoration at a node. -/
def drawn : (n : Game β) → BitCodes n → BitCode n.Drawn
  | pure _, _ => BitCode.unit
  | draw _ _ _, K => K.1
  | recv _ _, _ => BitCode.unit

variable {g : Game β}

/-- **An event's bits**: a bit for its kind, then the answer, or the named position and the
coins drawn there. -/
def event (K : BitCodes g) (cF : BitCode F) : Restorer.Event F g → List Bool
  | .answer u => false :: cF.encode u
  | .coins p c => true :: (pos g K p ++ (drawn _ (node g K p)).encode c)

/-- The event at the front of a string, with the rest of the string. -/
def readEvent (K : BitCodes g) (cF : BitCode F) :
    List Bool → Option (Restorer.Event F g × List Bool)
  | [] => none
  | false :: rest => (cF.read rest).map fun x => (.answer x.1, x.2)
  | true :: rest => (readPos g K rest).bind fun x =>
      ((drawn _ (node g K x.1)).read x.2).map fun y => (.coins x.1 y.1, y.2)

/-- **An event of the declared sizes.** -/
def SizedEvent (K : BitCodes g) (cF : BitCode F) : Restorer.Event F g → Prop
  | .answer u => cF.Sized u
  | .coins p c => SizedPos g K p ∧ (drawn _ (node g K p)).Sized c

theorem readEvent_event (K : BitCodes g) (cF : BitCode F) {e : Restorer.Event F g}
    (sized : SizedEvent K cF e) (rest : List Bool) :
    readEvent K cF (event K cF e ++ rest) = some (e, rest) := by
  cases e with
  | answer u =>
    show (cF.read (cF.encode u ++ rest)).map _ = _
    rw [cF.read_encode_append sized]
    rfl
  | coins p c =>
    show (readPos g K ((pos g K p ++ (drawn _ (node g K p)).encode c) ++ rest)).bind _ = _
    rw [List.append_assoc, readPos_pos g K p sized.1, Option.bind_some,
      BitCode.read_encode_append _ sized.2]
    rfl

/-- **A view's bits**: its events' codes, oldest first. -/
def view (K : BitCodes g) (cF : BitCode F) (es : List (Restorer.Event F g)) : List Bool :=
  es.flatMap (event K cF)

/-- **The view of no event is the empty string.** -/
theorem view_nil (K : BitCodes g) (cF : BitCode F) : view K cF [] = [] := rfl

/-- **The view of a list is its events' codes in order**: a later event changes no earlier
bit, and each event's bits are a function of that event alone. -/
theorem view_append (K : BitCodes g) (cF : BitCode F) (es es' : List (Restorer.Event F g)) :
    view K cF (es ++ es') = view K cF es ++ view K cF es' :=
  List.flatMap_append

theorem event_ne_nil (K : BitCodes g) (cF : BitCode F) (e : Restorer.Event F g) :
    event K cF e ≠ [] := by
  cases e <;> exact List.cons_ne_nil _ _

/-- **Two lists of sized events with one view are equal.** -/
theorem view_injective (K : BitCodes g) (cF : BitCode F) :
    ∀ es es' : List (Restorer.Event F g), (∀ e ∈ es, SizedEvent K cF e) →
      (∀ e ∈ es', SizedEvent K cF e) → view K cF es = view K cF es' → es = es'
  | [], [], _, _, _ => rfl
  | [], e :: es', _, _, same => by
    have empty := List.append_eq_nil_iff.mp same.symm
    exact absurd empty.1 (event_ne_nil K cF e)
  | e :: es, [], _, _, same => by
    have empty := List.append_eq_nil_iff.mp same
    exact absurd empty.1 (event_ne_nil K cF e)
  | e :: es, e' :: es', sized, sized', same => by
    have read := readEvent_event K cF (sized e List.mem_cons_self) (view K cF es)
    have read' := readEvent_event K cF (sized' e' List.mem_cons_self) (view K cF es')
    have both : event K cF e ++ view K cF es = event K cF e' ++ view K cF es' := same
    rw [both, read'] at read
    obtain ⟨head, tail⟩ := Prod.mk.inj (Option.some.inj read)
    rw [head, view_injective K cF es es' (fun x mem => sized x (List.mem_cons_of_mem _ mem))
      (fun x mem => sized' x (List.mem_cons_of_mem _ mem)) tail.symm]

/-- **A move's bits**: its kind, then the query, the position, or the position and the
output. -/
def moveBits (K : BitCodes g) (cT : BitCode T) (cA : BitCode α) :
    Restorer.Move T g α → List Bool
  | .query t => false :: false :: cT.encode t
  | .restore p => false :: true :: pos g K p
  | .name p a => true :: (pos g K p ++ cA.encode a)

/-- **The move that a string writes.** A string with bits left over is no move's. -/
def readMove (K : BitCodes g) (cT : BitCode T) (cA : BitCode α) :
    List Bool → Option (Restorer.Move T g α)
  | false :: false :: rest =>
    if rest.length = cT.width then (cT.decode rest).map .query else none
  | false :: true :: rest =>
    (readPos g K rest).bind fun x => if x.2 = [] then some (.restore x.1) else none
  | true :: rest =>
    (readPos g K rest).bind fun x =>
      if x.2.length = cA.width then (cA.decode x.2).map (.name x.1) else none
  | _ => none

/-- **A move of the declared sizes.** -/
def SizedMove (K : BitCodes g) (cT : BitCode T) (cA : BitCode α) : Restorer.Move T g α → Prop
  | .query t => cT.Sized t
  | .restore p => SizedPos g K p
  | .name p a => SizedPos g K p ∧ cA.Sized a

/-- **A sized move is read back from its code.** -/
theorem readMove_moveBits (K : BitCodes g) (cT : BitCode T) (cA : BitCode α)
    {m : Restorer.Move T g α} (sized : SizedMove K cT cA m) :
    readMove K cT cA (moveBits K cT cA m) = some m := by
  cases m with
  | query t =>
    show (if (cT.encode t).length = cT.width then
      (cT.decode (cT.encode t)).map Restorer.Move.query else none) = _
    rw [ite_eq_left_of_eq_true (h := eq_true (cT.length_encode t)), cT.decode_encode t sized]
    rfl
  | restore p =>
    show (readPos g K (pos g K p)).bind _ = _
    have read := readPos_pos g K p sized []
    rw [List.append_nil] at read
    rw [read]
    rfl
  | name p a =>
    show (readPos g K (pos g K p ++ cA.encode a)).bind _ = _
    rw [readPos_pos g K p sized.1, Option.bind_some]
    show (if (cA.encode a).length = cA.width then
      (cA.decode (cA.encode a)).map (Restorer.Move.name p) else none) = _
    rw [ite_eq_left_of_eq_true (h := eq_true (cA.length_encode a)), cA.decode_encode a sized.2]
    rfl

/-- **The canonical codes of a game** from the codes `K` of its nodes and the codes of the
queries, the answers and the outputs. The view is the events' codes in order, and a string is
read as the move that it writes. -/
def codes (K : BitCodes g) (cT : BitCode T) (cF : BitCode F) (cA : BitCode α) :
    Restorer.Codes T F g α :=
  ⟨view K cF, readMove K cT cA⟩

/-- **Every sized move is read**: the decoder leaves no sized move unread, so
`Restorer.not_prints_of_unread` applies to no prover of sized moves. -/
theorem codes_reads (K : BitCodes g) (cT : BitCode T) (cF : BitCode F) (cA : BitCode α)
    {m : Restorer.Move T g α} (sized : SizedMove K cT cA m) :
    ∃ bits, (codes K cT cF cA).move bits = some m :=
  ⟨moveBits K cT cA m, readMove_moveBits K cT cA sized⟩

/-! ## The lengths -/

/-- **The nodes' codes are at most `w` bits wide and the game is at most `d` nodes deep.** -/
def Within : (g : Game β) → BitCodes g → ℕ → ℕ → Prop
  | pure _, _, _, _ => True
  | draw _ _ next, K, w, d => K.1.width ≤ w ∧ 0 < d ∧ ∀ c, Within (next c) (K.2 c) w (d - 1)
  | recv _ next, K, w, d => K.1.width ≤ w ∧ 0 < d ∧ ∀ m, Within (next m) (K.2 m) w (d - 1)

theorem Within.mono : ∀ (g : Game β) (K : BitCodes g) {w w' d d' : ℕ}, Within g K w d →
    w ≤ w' → d ≤ d' → Within g K w' d'
  | pure _, _, _, _, _, _, _, _, _ => trivial
  | draw _ _ next, K, _, _, _, _, within, hw, hd =>
    ⟨within.1.trans hw, within.2.1.trans_le hd, fun c =>
      Within.mono (next c) (K.2 c) (within.2.2 c) hw (Nat.sub_le_sub_right hd 1)⟩
  | recv _ next, K, _, _, _, _, within, hw, hd =>
    ⟨within.1.trans hw, within.2.1.trans_le hd, fun m =>
      Within.mono (next m) (K.2 m) (within.2.2 m) hw (Nat.sub_le_sub_right hd 1)⟩

private theorem step_le {w d a b : ℕ} (ha : a ≤ w) (hd : 0 < d) (hb : b ≤ (d - 1) * (w + 1) + 1) :
    (a + b) + 1 ≤ d * (w + 1) + 1 := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hd.ne'
  rw [Nat.succ_sub_one] at hb
  rw [Nat.succ_mul]
  omega

/-- **A position's code has at most `d (w + 1) + 1` bits.** -/
theorem pos_length_le : ∀ (g : Game β) (K : BitCodes g) {w d : ℕ}, Within g K w d →
    ∀ p : Pos g, (pos g K p).length ≤ d * (w + 1) + 1
  | pure _, _, _, _, _, _ => Nat.zero_le _
  | draw _ _ _, _, _, _, _, none => Nat.le_add_left _ _
  | draw _ _ next, K, w, d, within, some ⟨c, p⟩ => by
    show (K.1.encode c ++ pos (next c) (K.2 c) p).length + 1 ≤ _
    rw [List.length_append, K.1.length_encode]
    exact step_le within.1 within.2.1 (pos_length_le (next c) (K.2 c) (within.2.2 c) p)
  | recv _ _, _, _, _, _, none => Nat.le_add_left _ _
  | recv _ next, K, w, d, within, some ⟨m, p⟩ => by
    show (K.1.encode m ++ pos (next m) (K.2 m) p).length + 1 ≤ _
    rw [List.length_append, K.1.length_encode]
    exact step_le within.1 within.2.1 (pos_length_le (next m) (K.2 m) (within.2.2 m) p)

theorem drawn_width_le : ∀ (g : Game β) (K : BitCodes g) {w d : ℕ}, Within g K w d →
    ∀ p : Pos g, (drawn _ (node g K p)).width ≤ w
  | pure _, _, _, _, _, _ => Nat.zero_le _
  | draw _ _ _, _, _, _, within, none => within.1
  | draw _ _ next, K, _, _, within, some ⟨c, p⟩ =>
    drawn_width_le (next c) (K.2 c) (within.2.2 c) p
  | recv _ _, _, _, _, _, none => Nat.zero_le _
  | recv _ next, K, _, _, within, some ⟨m, p⟩ =>
    drawn_width_le (next m) (K.2 m) (within.2.2 m) p

/-- The bound on the bits of one event: its kind, an answer or a position, and the coins. -/
def eventBound (cF : BitCode F) (w d : ℕ) : ℕ :=
  1 + cF.width + (d * (w + 1) + 1) + w

/-- **An event's code has at most `eventBound` bits.** -/
theorem event_length_le (K : BitCodes g) (cF : BitCode F) {w d : ℕ} (within : Within g K w d)
    (e : Restorer.Event F g) : (event K cF e).length ≤ eventBound cF w d := by
  unfold eventBound
  cases e with
  | answer u =>
    show (cF.encode u).length + 1 ≤ _
    rw [cF.length_encode]
    omega
  | coins p c =>
    show (pos g K p ++ (drawn _ (node g K p)).encode c).length + 1 ≤ _
    rw [List.length_append, BitCode.length_encode]
    have position := pos_length_le g K within p
    have coins := drawn_width_le g K within p
    omega

/-- **A view of `n` events has at most `n · eventBound` bits.** -/
theorem view_length_le (K : BitCodes g) (cF : BitCode F) {w d : ℕ} (within : Within g K w d)
    (es : List (Restorer.Event F g)) :
    (view K cF es).length ≤ es.length * eventBound cF w d := by
  induction es with
  | nil => exact Nat.zero_le _
  | cons e es ih =>
    show (event K cF e ++ view K cF es).length ≤ _
    rw [List.length_append, List.length_cons, Nat.succ_mul]
    have head := event_length_le K cF within e
    omega

/-- **A move's code has at most `2 + |T| + (d (w + 1) + 1) + |α|` bits.** -/
theorem moveBits_length_le (K : BitCodes g) (cT : BitCode T) (cA : BitCode α) {w d : ℕ}
    (within : Within g K w d) (m : Restorer.Move T g α) :
    (moveBits K cT cA m).length ≤ 2 + cT.width + (d * (w + 1) + 1) + cA.width := by
  cases m with
  | query t =>
    show (cT.encode t).length + 1 + 1 ≤ _
    rw [cT.length_encode]
    omega
  | restore p =>
    show (pos g K p).length + 1 + 1 ≤ _
    have position := pos_length_le g K within p
    omega
  | name p a =>
    show (pos g K p ++ cA.encode a).length + 1 ≤ _
    rw [List.length_append, cA.length_encode]
    have position := pos_length_le g K within p
    omega

/-! ## The class at the canonical codes -/

/-- **Every family of sized provers is printed within some profile at the canonical codes.**
The family's views and moves are sized at every node (`sized`). So the class at these codes
leaves no sized family out: a bound over it has the same reach as a bound over the sized
provers of size up to the profile. -/
theorem exists_prints_of_sized [Fintype F] {β : List UInt8 → Type} {g : ∀ seed, Game (β seed)}
    (K : ∀ seed, BitCodes (g seed)) (cT : BitCode T) (cF : BitCode F) (cA : BitCode α) (tape : ℕ)
    (prover : ∀ seed, (Fin tape → Bool) → Restorer T F (g seed) α)
    (sized : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool)
      (es : List (Restorer.Event F (g (List.ofFn z)))) (m : Restorer.Move T (g (List.ofFn z)) α),
      Restorer.Plays (prover (List.ofFn z) r) es m →
        (∀ e ∈ es, SizedEvent (K (List.ofFn z)) cF e) ∧ SizedMove (K (List.ofFn z)) cT cA m) :
    ∃ profile : MachineProfile,
      Restorer.Prints profile tape (fun seed => codes (K seed) cT cF cA) prover :=
  Restorer.exists_prints tape _ prover
    (fun z r es es' m m' plays plays' same => by
      have equal := view_injective (K (List.ofFn z)) cF es es' (sized z r es m plays).1
        (sized z r es' m' plays').1 same
      subst equal
      exact plays.unique plays')
    fun z r es m plays => codes_reads (K (List.ofFn z)) cT cF cA (sized z r es m plays).2

/-! ## A game followed by another -/

/-- The codes of `g.bind f` from those of `g` and of each `f b`. -/
def bind : (g : Game β) → BitCodes g → (f : β → Game γ) → (∀ b, BitCodes (f b)) →
    BitCodes (g.bind f)
  | pure b, _, _, L => L b
  | draw _ _ next, K, f, L => ⟨K.1, fun c => bind (next c) (K.2 c) f L⟩
  | recv _ next, K, f, L => ⟨K.1, fun m => bind (next m) (K.2 m) f L⟩

theorem Within.bind : ∀ (g : Game β) (K : BitCodes g) (f : β → Game γ)
    (L : ∀ b, BitCodes (f b)) {w d e : ℕ}, Within g K w d → (∀ b, Within (f b) (L b) w e) →
    Within (g.bind f) (BitCodes.bind g K f L) w (d + e)
  | pure b, _, f, L, _, _, _, _, after =>
    Within.mono (f b) (L b) (after b) le_rfl (Nat.le_add_left _ _)
  | draw _ _ next, K, f, L, w, d, e, within, after =>
    ⟨within.1, Nat.add_pos_left within.2.1 e, fun c => by
      have rest := Within.bind (next c) (K.2 c) f L (within.2.2 c) after
      rwa [show d + e - 1 = d - 1 + e from by have := within.2.1; omega]⟩
  | recv _ next, K, f, L, w, d, e, within, after =>
    ⟨within.1, Nat.add_pos_left within.2.1 e, fun m => by
      have rest := Within.bind (next m) (K.2 m) f L (within.2.2 m) after
      rwa [show d + e - 1 = d - 1 + e from by have := within.2.1; omega]⟩

/-- The codes of a draw from the coins' code and the codes after each coin. -/
def ofDraw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game β}
    (c : BitCode C) (K : ∀ x, BitCodes (next x)) : BitCodes (Game.draw C bad next) :=
  ⟨c, K⟩

/-- The codes of a receive from the message's code and the codes after each message. -/
def ofRecv {M : Type} [Nonempty M] {next : M → Game β} (c : BitCode M)
    (K : ∀ m, BitCodes (next m)) : BitCodes (Game.recv M next) :=
  ⟨c, K⟩

theorem Within.ofDraw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game β}
    {c : BitCode C} {K : ∀ x, BitCodes (next x)} {w d : ℕ} (narrow : c.width ≤ w)
    (after : ∀ x, Within (next x) (K x) w d) :
    Within (Game.draw C bad next) (BitCodes.ofDraw c K) w (d + 1) :=
  ⟨narrow, Nat.succ_pos d, after⟩

theorem Within.ofRecv {M : Type} [Nonempty M] {next : M → Game β} {c : BitCode M}
    {K : ∀ m, BitCodes (next m)} {w d : ℕ} (narrow : c.width ≤ w)
    (after : ∀ m, Within (next m) (K m) w d) :
    Within (Game.recv M next) (BitCodes.ofRecv c K) w (d + 1) :=
  ⟨narrow, Nat.succ_pos d, after⟩

/-- The codes of a game chosen by a decided condition. -/
def ite (c : Prop) [inst : Decidable c] {g h : Game β} (K : BitCodes g) (L : BitCodes h) :
    BitCodes (if c then g else h) :=
  match inst with
  | isTrue _ => K
  | isFalse _ => L

theorem Within.ite (c : Prop) [inst : Decidable c] {g h : Game β} {K : BitCodes g}
    {L : BitCodes h} {w d : ℕ} (left : Within g K w d) (right : Within h L w d) :
    Within _ (BitCodes.ite c K L) w d := by
  cases inst with
  | isTrue _ => exact left
  | isFalse _ => exact right

end BitCodes

end ProtogaLattice.Compression.Game
