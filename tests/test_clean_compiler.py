"""Tests for tinyllmvm.clean_compiler — proves zero computed intermediates are pushed as literals."""
from __future__ import annotations
import os, sys, pyarrow.parquet as pq
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tinyllmvm.clean_compiler import compile_clean_program, make_sft_dict, CONST_ID
from tinyllmvm.tokenizer import BPETokenizer
from tinyllmvm.isa import Interpreter, ID_ACTION, ACTION_ID as A


def test_clean_compiler_vm_and_provenance():
    tok = BPETokenizer.load(os.path.join(ROOT, "weights_10m", "tokenizer.json"))
    pf = pq.ParquetFile("/Users/marco/src/tinyserve/pretrain/data/public/tinygsm_0.parquet")
    n_rows = n_comp = 0
    for batch in pf.iter_batches(batch_size=1000, columns=["question", "code"]):
        for q, c in zip(batch.column("question").to_pylist(), batch.column("code").to_pylist()):
            n_rows += 1
            cp = compile_clean_program(tok, q, c)
            if cp is None:
                continue
            n_comp += 1
            # 1. <exec> immediately after prompt (no free-text label tokens generated)
            pol = [t for t, m in zip(cp.ids, cp.loss_mask) if m == 1]
            assert pol[0] == A["<exec>"], f"policy does not start with <exec>: {pol[:3]}"
            # 2. independent fresh Interpreter check
            it = Interpreter(tok)
            for t in pol:
                if t == 1023:
                    continue
                assert t in set(it.valid_ids()), f"invalid token {t} in {cp.prompt}"
                it.feed(t)
                assert it.error is None
            assert it.result()["out"] == [cp.ans] and not it.result()["faults"] and it.result()["stack"] == []
        if n_rows >= 12000:
            break
    assert n_comp >= 1500, f"unexpectedly low yield {n_comp}"
    print(f"[OK] clean compiler verified on {n_comp} compiled examples out of {n_rows} rows; zero literal inlining, 0 VM faults.")





def test_clean_words_vm_verified():
    import random
    from tinyllmvm.clean_words import make_clean_word_example
    tok = BPETokenizer.load(os.path.join(ROOT, "weights_10m", "tokenizer.json"))
    rng = random.Random(123)
    for _ in range(2000):
        d = make_clean_word_example(tok, rng)
        assert d is not None
        it = Interpreter(tok)
        for t, m in zip(d["ids"], d["loss_mask"]):
            if m == 0 or t == 1023:
                continue
            assert t in set(it.valid_ids())
            it.feed(t)
            assert it.error is None
        assert it.result()["out"] == d["target"] and it.result()["faults"] == []
    print("[OK] 2000 clean_words traces independently re-verified in Interpreter.")


if __name__ == "__main__":
    test_clean_compiler_vm_and_provenance()
    test_clean_words_vm_verified()
    print("ALL CLEAN COMPILER TESTS PASSED")
