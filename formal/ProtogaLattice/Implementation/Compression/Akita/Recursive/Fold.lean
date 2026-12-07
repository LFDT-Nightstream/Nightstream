import ProtogaLattice.Implementation.Compression.Akita.Recursive.Groups
import ProtogaLattice.Implementation.Compression.Akita.Ordinary.Child

/-!
# Fold response and sparse draws at the registered recursive levels

Akita d50f700 `fold/{mod,terminal,challenges}.rs`. After the response nonce and the
scheduled work nonce, ordinary and terminal folds share the same group squeeze. The
initial word cursor comes from the preceding transcript. The terminal fold absorbs its
e-fields and last-block digest before entering this reader.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveFold

open CompressedArgument AkitaRecursiveGroups

structure Level where
  workBits : Nat
  groups : List Group
  deriving DecidableEq, Repr

def single (bits : Nat) (shell : Shell) (count ambient : Nat) : Level :=
  ⟨bits,[⟨shell,count,ambient⟩]⟩

def pair (bits : Nat) (shell : Shell) (setup witness ambient : Nat) : Level :=
  ⟨bits,[⟨shell,setup,ambient⟩,⟨shell,witness,ambient⟩]⟩

/-- Entries correspond to levels 1 through 7 of the key30 `.aks` schedules.
The last entry is the terminal direct opening. -/
def schedule (row : Nat × Nat) : Option (List Level) := do
  let tail := [single 3 .selective64 7 64,single 3 .selective64 7 64,single 3 .selective64 5 64]
  let entries ← match row with
    | (26,27) => some [pair 8 .plain128 128 292 256,single 6 .packing64 43 128,
        single 5 .packing64 23 128,single 2 .plain128 8 128]
    | (27,28) => some [pair 8 .plain128 128 167 512,single 6 .packing64 44 128,
        single 5 .packing64 23 128,single 2 .plain128 8 128]
    | (28,29) => some [pair 5 .plain256 64 113 1024,single 7 .packing64 74 128,
        single 5 .selective128 20 128,single 4 .selective64 14 64]
    | (29,29) => some [pair 5 .plain256 64 122 1024,single 7 .packing64 75 128,
        single 5 .selective128 20 128,single 4 .selective64 14 64]
    | (29,30) => some [pair 8 .plain128 128 237 512,single 6 .packing64 58 128,
        single 5 .selective128 26 128,single 3 .plain128 15 128]
    | (30,30) => some [pair 8 .plain128 128 273 512,single 5 .plain128 61 128,
        single 4 .plain128 24 128,single 2 .plain128 8 128]
    | _ => none
  return entries ++ tail

structure Drawn where
  group : Group
  supports : Vector Support group.count

def drawGroups : List Group → AkitaFoldResponse.Stream → Option (List Drawn × AkitaFoldResponse.Stream)
  | [], start => some ([],start)
  | g :: gs, start => do
    let (supports,next) ← g.draw start
    let (others,last) ← drawGroups gs next
    return (⟨g,supports⟩::others,last)

theorem drawGroups_shape (gs : List Group) (start last : AkitaFoldResponse.Stream) (out : List Drawn)
    (h : drawGroups gs start = some (out,last)) : out.map Drawn.group = gs := by
  induction gs generalizing start out with
  | nil => cases h; rfl
  | cons g gs ih =>
    obtain ⟨⟨s,next⟩,_,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨others,finish⟩,rest,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    exact congrArg (g :: ·) (ih next others rest)

structure Checkpoint where
  responseNonce : Fin 4096
  workNonce : Nat
  draws : List Drawn
  continuation : AkitaFoldResponse.Stream
  remaining : Bytes

def afterWork (start : AkitaOrdinaryChild.Cursor) (r w : Nat) : Array UInt64 :=
  Keccak.keccakF (((start.word r.toUInt64).word w.toUInt64).state)

def read (level : Level) (start : AkitaOrdinaryChild.Cursor) (raw : Bytes) : Option Checkpoint := do
  guard (start.state.size = 25 ∧ start.lane ≤ 17)
  let (r,mid) ← AkitaFoldResponseNonce.read 4096 raw
  let (w,tail) ← AkitaFoldResponseNonce.read (2^(level.workBits+7)) mid
  let state := afterWork start r w
  guard (AkitaRingSwitch.workPasses level.workBits state)
  let (draws,stream) ← drawGroups level.groups ⟨state,8⟩
  return ⟨r,w,draws,stream,tail⟩

def readAt (row : Nat × Nat) (level : Nat) (start : AkitaOrdinaryChild.Cursor) (raw : Bytes) :
    Option Checkpoint := do
  let levels ← schedule row
  let i+1 := level | none
  read (← levels[i]?) start raw

def child (row : Nat × Nat) (c : AkitaOrdinaryChild.Checkpoint) :=
  readAt row 1 ⟨c.state,0⟩ c.remaining

attribute [local irreducible] afterWork drawGroups AkitaRingSwitch.workPasses AkitaFoldResponseNonce.read

theorem read_iff (l : Level) (s : AkitaOrdinaryChild.Cursor) (raw : Bytes) (c : Checkpoint)
    (width : 2^(l.workBits+7) ≤ 128^3) :
    read l s raw = some c ↔ s.state.size = 25 ∧ s.lane ≤ 17 ∧ c.workNonce < 2^(l.workBits+7) ∧
      raw = AkitaFoldResponseNonce.leb 3 c.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 c.workNonce ++ c.remaining) ∧
      AkitaRingSwitch.workPasses l.workBits (afterWork s c.responseNonce c.workNonce) = true ∧
      drawGroups l.groups ⟨afterWork s c.responseNonce c.workNonce,8⟩ = some (c.draws,c.continuation) := by
  cases c with | mk r w ds stream tail =>
    dsimp only
    constructor
    · intro ok
      obtain ⟨_,ready,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,mid⟩,first,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨nonce,_⟩,second,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,passed,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨⟨_,_⟩,drawn,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      have h : s.state.size = 25 ∧ s.lane ≤ 17 := by by_contra h; simp [guard,h] at ready
      refine ⟨h.1,h.2,nonce.isLt,?_,?_,drawn⟩
      · exact ((AkitaFoldResponseNonce.read_iff 4096 (by decide) ..).mp first).trans
          (congrArg (_ ++ ·) ((AkitaFoldResponseNonce.read_iff _ width ..).mp second))
      · by_contra h
        simp_all [guard]
    · rintro ⟨size,lane,bound,bytes,work,groups⟩
      let nonce : Fin (2^(l.workBits+7)) := ⟨w,bound⟩
      have second := (AkitaFoldResponseNonce.read_iff _ width (AkitaFoldResponseNonce.leb 3 w ++ tail)
        tail nonce).mpr rfl
      have first := (AkitaFoldResponseNonce.read_iff 4096 (by decide) ..).mpr bytes
      simp only [read,guard,ite_eq_left (And.intro size lane),pure,Option.bind_eq_bind,Option.bind_some,
        first,second,nonce,work,ite_true,groups]

theorem schedule_bounds (row : Nat × Nat) (levels : List Level) (selected : schedule row = some levels) :
    levels.length = 7 ∧ ∀ l ∈ levels, l.workBits ≤ 8 := by
  have h : levels.length = 7 ∧ levels.all (fun l => decide (l.workBits ≤ 8)) = true := by
    unfold schedule at selected
    split at selected <;> first | (cases selected; decide) | contradiction
  exact ⟨h.1,fun l mem => of_decide_eq_true (List.all_eq_true.mp h.2 l mem)⟩

theorem readAt_iff (row : Nat × Nat) (i : Nat) (start : AkitaOrdinaryChild.Cursor)
    (raw : Bytes) (out : Checkpoint) :
    readAt row (i+1) start raw = some out ↔ ∃ levels l,
      schedule row = some levels ∧ levels[i]? = some l ∧ read l start raw = some out := by
  simp [readAt,Option.bind_eq_some_iff]

theorem selected_response (row : Nat × Nat) (i : Nat) (start : AkitaOrdinaryChild.Cursor)
    (raw : Bytes) (out : Checkpoint) (ok : readAt row (i+1) start raw = some out) :
    ∃ levels l, schedule row = some levels ∧ levels[i]? = some l ∧ out.draws.map Drawn.group = l.groups ∧
      raw = AkitaFoldResponseNonce.leb 3 out.responseNonce.val ++
        (AkitaFoldResponseNonce.leb 3 out.workNonce ++ out.remaining) ∧
      AkitaRingSwitch.workPasses l.workBits (afterWork start out.responseNonce out.workNonce) = true := by
  obtain ⟨levels,l,selected,atLevel,replay⟩ := (readAt_iff ..).mp ok
  have budget := (schedule_bounds row levels selected).2 l (List.mem_of_getElem? atLevel)
  have width : 2^(l.workBits+7) ≤ 128^3 :=
    (Nat.pow_le_pow_right (by decide) (show l.workBits+7 ≤ 15 by omega)).trans (by decide)
  obtain ⟨_,_,_,canonical,pass,draws⟩ := (read_iff _ _ _ _ width).mp replay
  exact ⟨levels,l,selected,atLevel,drawGroups_shape _ _ _ _ draws,canonical,pass⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveFold
