import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.ChallengeLaw
import ProtogaLattice.Proofs.Transcript.Duplex.PermutationWalkCapacity

/-!
# Ideal permutation completions for the 38 terminal squeeze blocks

Akita §10.3 conditions on fresh capacities. The eight bytes checked for work and the
48 unread rate bytes of the final state are held fixed with the earlier query history.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOrbit

open AkitaTerminalPool RoK RoK.PermutationWalk Finset

abbrev Rate := Fin 136 → UInt8
abbrev Capacity := Fin 64 → UInt8
abbrev State := Rate × Capacity
abbrev History := List (State × State)

def packed (w : Vector UInt8 8) (m : Raw) (tail : Vector UInt8 48) : Vector UInt8 (38*136) :=
  (w ++ m ++ tail).cast (by rw [dimensions.2.2])

def rates (w : Vector UInt8 8) (m : Raw) (tail : Vector UInt8 48) (i : Fin 38) : Rate :=
  fun j => (packed w m tail)[i.val*136+j.val]'(by have := i.isLt; have := j.isLt; omega)

theorem cast_list {n k : ℕ} (v : Vector UInt8 n) (h : n=k) : (v.cast h).toList = v.toList := by
  subst k; rfl

theorem erase_work_tail (w : Vector UInt8 8) (m : Raw) (tail : Vector UInt8 48) :
    (((packed w m tail).toList.drop 8).take 5112) = m.toList := by
  rw [packed,cast_list,Vector.toList_append,Vector.toList_append]
  have drop : (w.toList ++ (m.toList ++ tail.toList)).drop 8 = m.toList ++ tail.toList := by
    simpa only [Vector.length_toList] using List.drop_left (l₁ := w.toList) (l₂ := m.toList ++ tail.toList)
  rw [List.append_assoc,drop]
  simpa only [Vector.length_toList,dimensions.2.2] using List.take_left (l₁ := m.toList) (l₂ := tail.toList)

theorem read_pool (w : Vector UInt8 8) (a b : Raw) (tail : Vector UInt8 48)
    (same : rates w a tail = rates w b tail) : a = b := by
  have eqn : packed w a tail = packed w b tail := by
    apply Vector.ext
    intro i hi
    let block : Fin 38 := ⟨i/136,by omega⟩
    let pos : Fin 136 := ⟨i%136,Nat.mod_lt _ (by decide)⟩
    have atByte := congrFun (congrFun same block) pos
    have index : i / 136 * 136 + i % 136 = i := by omega
    simpa only [rates,block,pos,index] using atByte
  apply Vector.toList_inj.mp
  rw [← erase_work_tail w a tail,← erase_work_tail w b tail,eqn]

def trace (cs : Fin 38 → Capacity) (w : Vector UInt8 8) (tail : Vector UInt8 48) (m : Raw) : List State :=
  List.ofFn fun i => (rates w m tail i,cs i)

theorem trace_injective (cs : Fin 38 → Capacity) (w : Vector UInt8 8) (tail : Vector UInt8 48) :
    Function.Injective (trace cs w tail) := by
  intro a b eqn
  apply read_pool w a b tail
  funext i
  exact congrArg Prod.fst (congrFun (List.ofFn_injective eqn) i)

structure Clean (h : History) (x : State) (cs : Fin 38 → Capacity) : Prop where
  start : x ∉ h.map Prod.fst
  distinct : Function.Injective cs
  initial : ∀ i, cs i ≠ x.2
  previous : ∀ i e, e ∈ h → cs i ≠ e.1.2 ∧ cs i ≠ e.2.2

theorem fresh (h : History) (x : State) (cs : Fin 38 → Capacity) (clean : Clean h x cs)
    (w : Vector UInt8 8) (tail : Vector UInt8 48) (m : Raw) : Fresh h x (trace cs w tail m) := by
  apply fresh_of_distinct _ _ _ clean.start
  · exact List.nodup_ofFn_ofInjective (fun i j eq => clean.distinct (congrArg Prod.snd eq))
  · intro mem
    obtain ⟨i,eqn⟩ := List.mem_ofFn.mp mem
    exact clean.initial i (congrArg Prod.snd eqn)
  · intro y mem
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
    constructor <;> intro occurs <;> obtain ⟨e,he,eqn⟩ := List.mem_map.mp occurs
    · exact (clean.previous i e he).1 (congrArg Prod.snd eqn.symm)
    · exact (clean.previous i e he).2 (congrArg Prod.snd eqn.symm)

abbrev Realizes (h : History) (x : State) (cs : Fin 38 → Capacity) (w : Vector UInt8 8)
    (tail : Vector UInt8 48) (m : Raw) (q : Equiv.Perm State) :=
  Agrees q h ∧ walk q x 38 = trace cs w tail m

noncomputable def multiplicity (h : History) := (Fintype.card State - ((dom h).card+38)).factorial

theorem count (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (cs : Fin 38 → Capacity) (clean : Clean h x cs) (w : Vector UInt8 8) (tail : Vector UInt8 48) (m : Raw) :
    Nat.card {q : Equiv.Perm State // Realizes h x cs w tail m q} = multiplicity h := by
  simpa only [Realizes,trace,List.length_ofFn,multiplicity] using
    history_count p h old x (trace cs w tail m) (fresh h x cs clean w tail m)

def Permits (h : History) (x : State) (cs : Fin 38 → Capacity) (w : Vector UInt8 8)
    (tail : Vector UInt8 48) (event : Raw → Prop) (q : Equiv.Perm State) :=
  ∃ m, event m ∧ Realizes h x cs w tail m q

theorem event_count (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (cs : Fin 38 → Capacity) (clean : Clean h x cs) (w : Vector UInt8 8) (tail : Vector UInt8 48)
    (event : Raw → Prop) :
    Nat.card {q // Permits h x cs w tail event q} = Nat.card {m // event m} * multiplicity h := by
  classical
  let Out := {m // event m}
  let World := fun m : Out => {q // Realizes h x cs w tail m.val q}
  let forget (a : Σ m : Out, World m) : {q // Permits h x cs w tail event q} :=
    ⟨a.2.val,a.1.val,a.1.property,a.2.property⟩
  have inj : Function.Injective forget := by
    rintro ⟨a,q⟩ ⟨b,r⟩ eqn
    have eqr : q.val = r.val := congrArg Subtype.val eqn
    have eqm : a = b := Subtype.ext ((trace_injective cs w tail) (q.property.2.symm.trans (eqr ▸ r.property.2)))
    subst b
    exact congrArg (Sigma.mk a) (Subtype.ext eqr)
  have onto : Function.Surjective forget := by
    rintro ⟨q,m,ok,world⟩
    exact ⟨⟨⟨m,ok⟩,⟨q,world⟩⟩,rfl⟩
  let _ : Finite Raw := Finite.of_injective _ (AkitaPooledBytes.wordEquiv _).injective
  let _ : Fintype Out := Fintype.ofFinite _
  rw [← Nat.card_congr (Equiv.ofBijective forget ⟨inj,onto⟩),Nat.card_sigma]
  simp only [World,count p h old x cs clean w tail,Finset.sum_const,Finset.card_univ,smul_eq_mul,
    ← Nat.card_eq_fintype_card,Out]

theorem pool_fibers (p : Equiv.Perm State) (h : History) (old : Agrees p h) (x : State)
    (cs : Fin 38 → Capacity) (clean : Clean h x cs) (w : Vector UInt8 8) (tail : Vector UInt8 48)
    (t : Vector Choice 5) :
    let accepts := fun (m : Raw) => (group.decodePool AkitaTerminalPool.count m.toList).isSome = true
    let target := fun (m : Raw) => decodeRing m = some (t.map ring)
    0 < Nat.card {q // Permits h x cs w tail target q} ∧
      Nat.card {q // Permits h x cs w tail accepts q} = alphabet.card^5 * Nat.card {q // Permits h x cs w tail target q} := by
  dsimp only
  rw [event_count p h old x cs clean w tail,event_count p h old x cs clean w tail]
  obtain ⟨pos,shape,_⟩ := ring_law t (fun _ => True)
  exact ⟨Nat.mul_pos pos (Nat.factorial_pos _),by rw [← Nat.mul_assoc,← shape]⟩

theorem window (w : Vector UInt8 8) (m : Raw) (tail : Vector UInt8 48) :
    ((List.ofFn fun i : Fin 38 => List.ofFn (rates w m tail i)).flatten.drop 8).take 5112 = m.toList := by
  have blocks := List.ofFn_mul (m := 38) (n := 136) (packed w m tail).get
  rw [show (List.ofFn fun i : Fin 38 => List.ofFn (rates w m tail i)).flatten = (packed w m tail).toList by
    exact blocks.symm.trans (AkitaSharedPoolCost.words_of_get _)]
  exact erase_work_tail w m tail

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolOrbit
