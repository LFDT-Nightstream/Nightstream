import W24LinkHonest

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section

open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Compression.Game

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {read : Reader Wire} {d : Wire → Data E}
  {payload : Wire → (g : Fin 1) → (root.shape g).Payload}
  {x : Wire} {w : Table} {r : Reply (Replay.CodeSlot E)}

section
variable {Block Stmt Brk Wit Wk X H : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord (Replay.CodeSlot E) (Option X) Table)
  (d : Wire → Data E) (handle : Data E → H) (answer : Data E → X)

def Handoff (p : Path E Wire) :=
  verifyFold T p T.start T.finish (answer (d (p.wire T.finish))) ∧
  handle (d (p.wire T.finish)) = handle (d (p.wire (T.start + 1)))

omit [DecidableEq E] [Degree2 E] [Algebra Zq E] [Field E] in
theorem handoff {source : Table} {goal : Option X → Prop}
    (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) source) T.costs.length 0
      fun o _ _ => goal o)
    (initial : Data E) (good : Data E → Prop)
    (encode : ∀ out, goal out → ∃ data, some (answer data) = out ∧
      handle data = handle initial ∧ good data) :
    ∃ y, T.read.nonce y < responseTries ∧ good (d y) ∧ Pass T.start T.finish x y
      (Handoff T d handle answer) := by
  have win : WinsAt (Send E) 4 (T.check x (draw T r) source) T.costs.length 0
      fun o _ _ => ∃ out, o = some out ∧ goal (some out) := by
    refine wins.mono fun o _ _ eq => ?_
    obtain ⟨data, rfl, _⟩ := encode o eq
    exact ⟨_, rfl, eq⟩
  obtain ⟨y, nonce, ⟨held, next⟩, pass⟩ :=
    deliver T play carries low ready (goal := fun u => goal (some u)) win initial answer
      (fun z => handle z = handle initial ∧ good z) fun out h => by
        obtain ⟨data, eq, ok⟩ := encode _ h
        exact ⟨data, Option.some.inj eq, ok⟩
  refine ⟨y, nonce, next, pass.map fun p _ last got => ⟨got.1, ?_⟩⟩
  rw [last, got.2, held]
end

def Live (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (S : Shape) (m : ℕ) (w : Table) : Prop :=
  ∀ cell, S.blocks * (S.blockLength * (2 * m)) ≤ cell → packed w cell = (0 : E)

def Received₂ (s : Supply) (w : Table) (z : Data E) : Prop :=
  claim₂ id z = sourceClaim (Replay.basis20 E) (Key.ofSetup s packing.shape)
    (OpeningKey.ofSetup s packing.opening)
    (fun i => packing.shape.embed (packing.shape.pack w i)) (z.row₂.segment packing.opening)

def Received₃ (s : Supply) (w : Table) (z : Data E) : Prop :=
  claim₃ id z = honestTraceClaim (by decide : 4 * 32 = trace₃.shape.innerDegree)
    (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening)
    (packed w) (List.ofFn z.row₃.block) (List.ofFn z.row₃.position) (List.ofFn z.row₃.pack)
    z.scale₃

def Received₄ (s : Supply) (w : Table) (z : Data E) : Prop :=
  claim₄ id z = honestTraceClaim (by decide : 4 * 32 = trace₄.shape.innerDegree)
    (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening)
    (packed w) (List.ofFn z.row₄.block) (List.ofFn z.row₄.position) (List.ofFn z.row₄.pack)
    z.scale₄

def Received₅ (s : Supply) (w : Table) (z : Data E) : Prop :=
  claim₅ id z = honestTraceClaim (by decide : 4 * 16 = trace₅.shape.innerDegree)
    (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening)
    (packed w) (List.ofFn z.row₅.block) (List.ofFn z.row₅.position) (List.ofFn z.row₅.pack)
    z.scale₅

def finalSource (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (w : Table) :=
  traceSource (S := terminal) (by decide : 4 * 16 = terminal.innerDegree) (packed w : ℕ → E)

def ReceivedL (s : Supply) (w : Table) (z : Data E) : Prop :=
  z.state = (fun i => (Key.ofSetup s terminal).inner.mulVec (finalSource E w i)) ∧
  z.partials = (fun i => traceContract (subfield (E := E)
    (by decide : 4 * 16 = terminal.innerDegree)).toRingHom
    (fun j : Fin terminal.blockLength => eqAt (List.ofFn z.rowL.position) j)
    (gadget terminal.sourceBase (finalSource E w i))) ∧
  z.rowL.value = z.scaleL * mle z.rowL.short (packed w)

section
omit [DecidableEq E]

theorem sendLast (carries : CanSend read d) (usable : Usable r)
    (nonce : read.nonce x < responseTries) (fits : FitsL E w)
    (live : Live E terminal 16 w) (ready : ReceivedL s w (d x)) :
    ∃ y, Pass 567 568 x y (terminalChecks s read d) := by
  let c := fun i => (Replay.CodeSlot.kept64 (r (some (indexL i)))).getD 0
  have good : ∀ i, Replay.CodeSlot.kept64 (r (some (indexL i))) = some (c i) :=
    fun i => decoded (usable.narrow _)
  let z := traceResponse c (finalSource E w)
  obtain ⟨y, held, _⟩ := carries.one {d x with response := z}
  have sent : (d y).response = z := congrArg Data.response held
  let a := (d x).rowL
  let st := finalStatement s d x
  have clear : (d x).partials = (fun i => traceContract st.subfield st.position
      (gadget terminal.sourceBase (finalSource E w i))) := ready.2.1
  have correct : st.Accepts (d x).partials c z := by
    rw [clear]
    refine terminal_accepts (finalSource E w) c (fun i => congrFun ready.1 i) ?_
    exact (congrArg ((d x).scaleL * ·) (traceScalar_source (S := terminal)
      (by decide : 4 * 16 = terminal.innerDegree) sourceL.shape sourceL.unit
      (List.ofFn a.block) (List.ofFn a.position) (List.ofFn a.pack)
      (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
      (by rw [List.length_ofFn]; decide) live)).trans ready.2.2.symm
  refine ⟨y, (Pass.single 567 x y r).map ?_⟩
  intro p first last answered
  unfold terminalChecks
  change p.wire 568 = y at last
  rw [first, last, sent]
  exact ⟨nonce, fits c (fun i => ⟨_, good i⟩), r, answered,
    workZeros_anti _ (foldWorkBits_le _ _) usable.work, c, good,
    correct.inner, correct.evaluation, correct.value⟩
end

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.handoff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.sendLast
end
end ProtogaLattice.Akita.Fresh24.W24Link
