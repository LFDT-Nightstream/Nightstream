import ProtogaLattice.Proofs.History.Extraction.Chain.Time
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak

/-! # Packing the flat experiment tape for a recursive history machine -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryPacking

open Protocols.IVC HistoryChainExperiment CompactRecursiveChain PhysicalBitProgram
open FoldProjectionMachine (frame)
open PhysicalOpeningParts (take drop append append_eval)
open InitialHistoryRecord (Input)

noncomputable def window (offset width : ℕ) : Expr :=
  take width (append (drop offset .input) (.const (List.replicate width false)))

theorem window_eval (offset width : ℕ) (bs : List Bool) :
    (window offset width).eval bs = (bs.drop offset ++ List.replicate width false).take width := by
  simp only [window, take, drop, Expr.eval.eq_12, append_eval, Expr.eval.eq_1, Expr.eval.eq_5]

theorem window_size (offset width : ℕ) (bs : List Bool) : ((window offset width).eval bs).length = width := by
  rw [window_eval]
  simp

theorem window_slice (pre chunk post : List Bool) :
    (window pre.length chunk.length).eval (pre ++ chunk ++ post) = chunk := by
  rw [window_eval, List.append_assoc, List.drop_left, List.append_assoc, List.take_left]

noncomputable def stages {s : TapeState} {n : ℕ} (ch : Chain s n) (parent coins : Expr) : Expr :=
  match ch with
  | .nil _ => parent
  | .cons k _ _ _ _ _ rest => stages rest ((take k coins).frame parent) (drop k coins)

theorem stages_eval {s : TapeState} {n : ℕ} (ch : Chain s n) (parent coins : Expr)
    (bs : List Bool) (t : s.Tape) (v : Coins (privateWidth ch))
    (hp : parent.eval bs = s.enc.encode t) (hc : coins.eval bs = List.ofFn v) :
    (stages ch parent coins).eval bs = ch.finalState.enc.encode ((flatten ch).symm (t,v)) := by
  induction ch generalizing parent coins with
  | nil => exact hp
  | @cons s n k ext run answer adm correct rest ih =>
    let pair := splitCoins k (privateWidth rest) v
    have hv : coins.eval bs = List.ofFn pair.1 ++ List.ofFn pair.2 :=
      hc.trans (CompactReporter.Repack.split_list v)
    apply ih (Expr.frame (take k coins) parent) (drop k coins) (t,pair.1) pair.2
    · change frame ((coins.eval bs).take k) (parent.eval bs) = frame (List.ofFn pair.1) (s.enc.encode t)
      rw [hv,hp]
      exact congrArg (frame · (s.enc.encode t)) (by simpa only [List.length_ofFn] using
        (List.take_left (l₁ := List.ofFn pair.1) (l₂ := List.ofFn pair.2)))
    · change (coins.eval bs).drop k = List.ofFn pair.2
      rw [hv]
      simpa only [List.length_ofFn] using (List.drop_left (l₁ := List.ofFn pair.1) (l₂ := List.ofFn pair.2))

noncomputable def reverse (e : Expr) : Expr :=
  let cost := FreshCounter.reverseCost FreshCounter.keep
  .charged cost.control cost.slope cost.fixed List.reverse
    (by simpa only [FreshCounter.keep_all] using FreshCounter.reverse_run FreshCounter.keep) e

noncomputable def lastCoins (k : ℕ) : Expr :=
  reverse (.seq (reverse .input) (window 0 k))

theorem lastCoins_eval (k : ℕ) (bs : List Bool) :
    (lastCoins k).eval bs = ((bs.reverse ++ List.replicate k false).take k).reverse := by
  simp only [lastCoins, reverse, Expr.eval, window_eval, List.drop_zero]

theorem lastCoins_append {k : ℕ} (bs : List Bool) (v : Coins k) :
    (lastCoins k).eval (bs ++ List.ofFn v) = List.ofFn v := by
  rw [lastCoins_eval, List.reverse_append, List.append_assoc]
  have size : (List.ofFn v).reverse.length = k := by simp
  have h := List.take_left (l₁ := (List.ofFn v).reverse) (l₂ := bs.reverse ++ List.replicate k false)
  rw [size] at h
  rw [h,List.reverse_reverse]

def rootPrefix := List.replicate 256 true ++ [false]

theorem prefix_size : rootPrefix.length = 257 := by
  simp only [rootPrefix,List.length_append,List.length_replicate,List.length_singleton]

noncomputable def root (a : ℕ → ℕ) : Expr :=
  append (append (.const rootPrefix) (window 257 256)) (window 513 (a 256))

noncomputable def pack {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n) : Expr :=
  stages ch (root a) (lastCoins (privateWidth ch))

theorem root_layout {a : ℕ → ℕ} (u : Root a) :
    rootFrame u = rootPrefix ++ seedBits (List.ofFn u.1) ++ List.ofFn u.2 := by
  simp only [rootFrame, extractorInput, seedBits_length, List.length_ofFn, rootPrefix]

theorem root_exact {a : ℕ → ℕ} (u : Root a) (bs : List Bool)
    (hz : (window 257 256).eval bs = seedBits (List.ofFn u.1))
    (hr : (window 513 (a 256)).eval bs = List.ofFn u.2) :
    (root a).eval bs = rootFrame u := by
  rw [root,append_eval,append_eval,hz,hr,root_layout]
  rfl

theorem pack_valid {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    (u : Root a) (v : Coins (privateWidth ch)) :
    (pack ch).eval (rootFrame u ++ List.ofFn v) = ch.finalState.enc.encode ((flatten ch).symm (u,v)) := by
  apply stages_eval
  · apply root_exact
    · rw [root_layout, List.append_assoc (rootPrefix ++ _)]
      simpa only [prefix_size,seedBits_length,List.length_ofFn] using
        window_slice rootPrefix (seedBits (List.ofFn u.1)) (List.ofFn u.2 ++ List.ofFn v)
    · rw [root_layout]
      simpa only [List.length_append,prefix_size,seedBits_length,List.length_ofFn]
        using window_slice (rootPrefix ++ seedBits (List.ofFn u.1)) (List.ofFn u.2) (List.ofFn v)
  · exact lastCoins_append ..

theorem coins_of_size {k : ℕ} (xs : List Bool) (h : xs.length = k) : ∃ v : Coins k, xs = List.ofFn v := by
  subst k
  exact ⟨fun i => xs[i.val],List.ext_getElem (by simp) (by simp)⟩

theorem root_exists (a : ℕ → ℕ) (bs : List Bool) : ∃ u : Root a, (root a).eval bs = rootFrame u := by
  obtain ⟨r,hr⟩ := coins_of_size _ (window_size 513 (a 256) bs)
  let z := KeyedAccumulatorBreak.seedOfBits (bs.drop 257)
  refine ⟨(z,r),root_exact _ bs ?_ hr⟩
  change _ = SeededRecursiveUpdate.seedWire.encode (KeyedAccumulatorBreak.seedOfBits (bs.drop 257))
  rw [KeyedAccumulatorBreak.seedWire_encode_seedOfBits]
  simp only [window_eval,KeyedAccumulatorBreak.pad256Expr,take,Expr.eval.eq_12,append_eval,Expr.eval.eq_1,Expr.eval.eq_5]

theorem pack_total {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    (bs : List Bool) : ∃ t, (pack ch).eval bs = ch.finalState.enc.encode t := by
  obtain ⟨u,hu⟩ := root_exists a bs
  have size : ((lastCoins (privateWidth ch)).eval bs).length = privateWidth ch := by rw [lastCoins_eval]; simp
  obtain ⟨v,hv⟩ := coins_of_size _ size
  exact ⟨_,stages_eval ch _ _ bs u v hu hv⟩

theorem pack_injective {a : ℕ → ℕ} {claim : Root a → Input} {n : ℕ} (ch : ExperimentChain claim n)
    (bs : List Bool) : Function.Injective (fun v : Coins (privateWidth ch) => (pack ch).eval (bs ++ List.ofFn v)) := by
  intro v w same
  obtain ⟨u,h⟩ := root_exists a (bs ++ List.ofFn v)
  obtain ⟨u',h'⟩ := root_exists a (bs ++ List.ofFn w)
  have left := stages_eval ch _ _ _ u v h (lastCoins_append bs v)
  have right := stages_eval ch _ _ _ u' w h' (lastCoins_append bs w)
  have eqn := StageTapeExtent.encode_injective ch.finalState.enc (left.symm.trans (same.trans right))
  exact congrArg Prod.snd ((flatten ch).symm.injective eqn)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalHistoryPacking
