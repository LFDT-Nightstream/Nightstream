import W24AuxiliaryFresh

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Digest.ByteOracle (Encoding reachable combined frozen)
attribute [local instance low] Classical.propDecidable

variable {K O U T Z : Type} {V : K → Type} {allow : K → Prop}

theorem Supported.bind {p : Run K V O} (h : Supported allow p)
    {next : O → Run K V U} (g : ∀ o, Supported allow (next o)) :
    Supported allow (p.bind next) := by
  induction p with
  | done o => exact g o
  | query k next ih => exact ⟨h.1, fun x => ih x (h.2 x)⟩

theorem Supported.execute {call : T → Run K V U} (h : ∀ t, Supported allow (call t))
    (driver : OracleComp T U Z) : Supported allow (Auxiliary.execute call driver) := by
  induction driver with
  | done => trivial
  | query t next ih => exact (h t).bind ih

variable {Point Addr D Y M R : Type} {Cell : Addr → Type}

theorem Supported.report {a : Slot Point Addr → Prop} {p : Program Point D Y Cell O}
    (h : Supported a p) (f : O → U) : Supported a (Auxiliary.report f p) := by
  induction p with
  | done => trivial
  | query k next ih => exact ⟨h.1, fun x => (ih x (h.2 x)).bind (fun _ => trivial)⟩

variable (e : Encoding M) (xs : Finset ByteArray)

def available : Slot Point Addr → Prop
  | .digest x => e.read x = none → x ∈ xs
  | _ => True

theorem replay_supported [Fintype D] [Fintype Y] [DecidableEq Point]
    (resolve : List (M × D) → Point → Option Addr) (emit : (a : Addr) → R → Cell a → Y)
    (table : Addr → R) (p : Digest.Run Point Y ByteArray D O)
    (cache : Replay.Simulate.Cache Point Addr) (log : List (M × D))
    (h : reachable e p ⊆ xs) : Supported (available e xs) (replay e resolve emit table p cache log) := by
  induction p generalizing cache log with
  | done => trivial
  | digest x next ih =>
    rw [reachable] at h
    refine ⟨fun miss => h (by simp [miss]), fun d => ih d _ _ ?_⟩
    intro j hj
    have mem : j ∈ Finset.univ.biUnion (fun v : D => reachable e (next v)) :=
      Finset.mem_biUnion.mpr ⟨d, Finset.mem_univ _, hj⟩
    apply h
    split
    · exact Finset.mem_insert_of_mem mem
    · exact mem
  | challenge p next ih =>
    rw [reachable] at h
    have each : ∀ y, reachable e (next y) ⊆ xs :=
      fun y _ hy => h (Finset.mem_biUnion.mpr ⟨y, Finset.mem_univ _, hy⟩)
    rw [replay]
    split <;> exact ⟨trivial, fun _ => ih _ _ _ (each _)⟩

abbrev Bundle (M D Point Y : Type) (Cell : Addr → Type) :=
  ((↥xs → D) × (M → D) × (Point → Y)) × Table Cell

instance [Fintype D] [Fintype Y] [∀ a, Fintype (Cell a)] (k : Slot Point Addr) :
    Fintype (Value D Y Cell k) := by
  cases k <;> simp only [Value] <;> infer_instance

instance [Nonempty D] [Nonempty Y] [∀ a, Nonempty (Cell a)] (k : Slot Point Addr) :
    Nonempty (Value D Y Cell k) := by
  cases k <;> simp only [Value] <;> infer_instance

variable [Nonempty D]

noncomputable def source (z : Bundle xs M D Point Y Cell) :=
  tape (combined e (frozen z.1.1) z.1.2.1) z.1.2.2 z.2

theorem source_refresh (k : Slot Point Addr) (h : available e xs k) :
    Refreshable (source (D := D) (Y := Y) (Cell := Cell) e xs) k := by
  cases k with
  | fallback p =>
    refine ⟨fun z => (((z.1.1.1, z.1.1.2.1, Function.update z.1.1.2.2 p z.2), z.1.2), z.1.1.2.2 p),
      fun z => ?_, fun z => ?_⟩
    · dsimp [Value] at z; simp [Function.update_idem]; rfl
    · dsimp [Value] at z
      funext j
      cases j with
      | fallback q =>
        by_cases eq : q = p
        · subst q
          simp [source, tape]; rfl
        · simp [source, tape, eq]; rfl
      | _ => simp [source, tape]; rfl
  | resolved a =>
    refine ⟨fun z => ((z.1.1, Function.update z.1.2 a z.2), z.1.2 a), fun z => ?_, fun z => ?_⟩
    · dsimp [Value] at z; simp [Function.update_idem]; rfl
    · dsimp [Value] at z
      funext j
      cases j with
      | resolved b =>
        by_cases eq : b = a
        · subst b
          simp [source, tape]; rfl
        · simp [source, tape, eq]; rfl
      | _ => simp [source, tape]; rfl
  | digest x =>
    cases hx : e.read x with
    | some m =>
      refine ⟨fun z => (((z.1.1.1, Function.update z.1.1.2.1 m z.2, z.1.1.2.2), z.1.2), z.1.1.2.1 m),
        fun z => ?_, fun z => ?_⟩
      · dsimp [Value] at z; simp [Function.update_idem]; rfl
      · dsimp [Value] at z
        funext j
        cases j with
        | digest y =>
          by_cases eq : y = x
          · subst y
            simp [source, tape, combined, hx]; rfl
          cases hy : e.read y with
          | none => simp [source, tape, combined, eq, hy]; rfl
          | some n =>
            have ne : n ≠ m := fun en => eq ((e.sound y n hy).symm.trans
              ((congrArg e.pack en).trans (e.sound x m hx)))
            simp [source, tape, combined, eq, hy, ne]; rfl
        | _ => simp [source, tape]; rfl
    | none =>
      let i : ↥xs := ⟨x, h hx⟩
      refine ⟨fun z => (((Function.update z.1.1.1 i z.2, z.1.1.2), z.1.2), z.1.1.1 i),
        fun z => ?_, fun z => ?_⟩
      · dsimp [Value] at z; simp [Function.update_idem]; rfl
      · dsimp [Value] at z
        funext j
        cases j with
        | digest y =>
          by_cases eq : y = x
          · subst y
            simp [source, tape, combined, hx, frozen, h hx, i]; rfl
          simp only [source, tape, Function.update_of_ne (show
            (Slot.digest y : Slot Point Addr) ≠ .digest x by simp [eq]), combined, frozen]
          split
          · rfl
          split
          · exact Function.update_of_ne (fun he => eq (congrArg Subtype.val he)) _ _
          · rfl
        | _ => simp [source, tape]; rfl

end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.source_refresh
