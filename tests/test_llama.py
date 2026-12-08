"""LLaMA templates generated from the model shape: counts, the learned scaling
law, the query/key split for decode, and the engine on top.
"""

import pytest

from dynshape import ShapeRewriter
from dynshape.engine import EngineConfig, run_engine
from dynshape.entities import Piece, reset_ids
from dynshape.extras import llama_hf_eager
from dynshape.llama import (ANCHORS, LLAMA_2_13B, LlamaShape, llama_template,
                            llama_template_labeled, n_template_entries,
                            write_llama_templates)
from dynshape.mixed import (_lm_head_indices, build_iteration_kernels_tagged,
                            extra_slots, fusible_mask, mixed_report)
from dynshape.scheduler import SchedulerConfig
from dynshape.traffic import TrafficConfig, generate_traffic

TINY = LlamaShape(name="tiny-llama", hidden=256, heads=4, kv_heads=4,
                  intermediate=688, layers=2, vocab=32000, max_position=2048)
GQA = LlamaShape(name="tiny-gqa", hidden=512, heads=8, kv_heads=2,
                 intermediate=1376, layers=2, vocab=32000, max_position=2048)
TINY_OLMO = LlamaShape(name="tiny-olmo2", hidden=256, heads=4, kv_heads=4, intermediate=688,
                       layers=2, vocab=32000, max_position=2048, qk_norm=True, family="olmo2")
TINY_PHI = LlamaShape(name="tiny-phi3", hidden=256, heads=4, kv_heads=2, intermediate=688,
                      layers=2, vocab=32000, max_position=2048, family="phi3")


def rewriter_for(shape, tmp_path):
    d = str(tmp_path / shape.name)
    write_llama_templates(shape, d)
    return ShapeRewriter.from_dir(d, model=shape.name, b0=ANCHORS[0][0], s0=ANCHORS[0][1])


@pytest.fixture(scope="module")
def rw13(tmp_path_factory):
    return rewriter_for(LLAMA_2_13B, tmp_path_factory.mktemp("llama13"))


def pre(tokens, context=0, rid=0):
    return Piece(kind="prefill", request_id=rid, tokens=tokens, context=context)


def dec(context, rid=0):
    return Piece(kind="decode", request_id=rid, tokens=1, context=context)


# -- the template itself --------------------------------------------------------

def test_the_13b_template_has_the_predicted_length():
    assert n_template_entries(LLAMA_2_13B) == 1778
    assert len(llama_template(LLAMA_2_13B, 1, 128)) == 1778
    labels = [lab for _e, lab in llama_template_labeled(LLAMA_2_13B, 1, 128)]
    assert labels.count("aten::mm") == 7 * 40 + 1           # 7 linears per layer + LM head
    assert labels.count("aten::_softmax") == 40


def test_the_learned_law_reproduces_the_generator_anywhere(tmp_path):
    for shape in (TINY, GQA, TINY_OLMO, TINY_PHI):
        rw = rewriter_for(shape, tmp_path)
        for b, s in ((1, 1000), (3, 77), (1, 1), (5, 2048)):
            assert rw.expand(b, s, "prefill") == llama_template(shape, b, s), (shape.name, b, s)


def test_the_classifiers_agree_and_find_one_attention_run_per_layer(rw13):
    rep = mixed_report(rw13)
    assert rep.classes_agree, rep.disagreements
    assert rep.n_runs == 40
    assert fusible_mask(rw13).count(False) == 7 * 40
    assert len(extra_slots(rw13).at["before_attn"]) == 40


def test_the_lm_head_is_found_and_is_last(rw13):
    assert _lm_head_indices(rw13) == [len(rw13.base) - 1]


def test_decode_shapes_come_out_of_the_query_key_split(rw13):
    """No decode law is learned: the split must send the linear layers to the
    query axis (one token) and attention to the key axis (context + 1)."""
    kernels = rw13.expand(1, 512, "decode")
    gemms = [q for q, op in kernels if op[0] == "gemm" and q["batch"] == 1 and q["dimK"] > 1]
    assert {q["dimM"] for q in gemms} == {1}
    qk = [q for q, op in kernels if op[0] == "gemm" and q["batch"] == 40 and q["dimN"] != 128]
    assert {(q["dimM"], q["dimN"], q["dimK"]) for q in qk} == {(1, 513, 128)}
    av = [q for q, op in kernels if op[0] == "gemm" and q["batch"] == 40 and q["dimN"] == 128]
    assert {(q["dimM"], q["dimN"], q["dimK"]) for q in av} == {(1, 128, 513)}
    soft = [q for q, op in kernels if op[0] == "softmax"]
    assert {(q["batch"], q["dim"]) for q in soft} == {(40, 513)}


def test_a_prefill_chunk_attends_over_its_context(rw13):
    tagged = build_iteration_kernels_tagged(rw13, [pre(200, context=300)], fuse_linear=False)
    soft = [q for (q, op), _t in tagged if op[0] == "softmax"]
    assert {(q["batch"], q["dim"]) for q in soft} == {(40 * 200, 500)}
    lm = tagged[-1][0][0]
    assert (lm["dimM"], lm["dimN"]) == (200, 32000)


# -- with the extras -----------------------------------------------------------

def test_a_pass_launches_the_predicted_kernels(rw13):
    x = llama_hf_eager(LLAMA_2_13B.hidden, LLAMA_2_13B.kv_hidden)
    assert x.launches(1000, 40) == 130 and x.launches(1, 40) == 90
    for piece, want in ((pre(1000), 1908), (dec(512), 1868)):
        tagged = build_iteration_kernels_tagged(rw13, [piece], fuse_linear=False, extras=x)
        assert len(tagged) == want
    by = {}
    for (q, _op), tag in build_iteration_kernels_tagged(rw13, [dec(512)], fuse_linear=False,
                                                        extras=x):
        by.setdefault(tag.partition("+")[2], []).append(q)
    assert {q["dim"] for q in by["kv_cache_cat"]} == {5120 * 513}
    assert "merge_heads_copy" not in by


def test_every_entry_can_be_priced(rw13, predictor):
    x = llama_hf_eager(LLAMA_2_13B.hidden, LLAMA_2_13B.kv_hidden)
    for piece in (pre(1000), dec(512), pre(1)):
        seen = set()
        for (q, op), _tag in build_iteration_kernels_tagged(rw13, [piece], fuse_linear=False,
                                                            extras=x):
            key = (tuple(sorted(q.items())), op)
            if key in seen:
                continue
            seen.add(key)
            t_ms, _p, e_j = predictor.predict(q, op)
            assert t_ms > 0 and e_j > 0


def test_the_engine_runs_a_llama(tmp_path, predictor):
    rw = rewriter_for(TINY, tmp_path)
    x = llama_hf_eager(TINY.hidden, TINY.kv_hidden)
    reset_ids()
    reqs = generate_traffic(TrafficConfig(num_requests=3, interval="poisson", qps=4.0,
                                          length="fixed", prefill_tokens=64,
                                          decode_tokens=4, seed=0))
    cfg = EngineConfig(scheduler=SchedulerConfig(chunk_size=256, max_num_seqs=8,
                                                 max_tokens=2048, num_blocks=512),
                       model=TINY.model_config(), fuse_linear=False,
                       record_kernels_until_ms=0.0, extras=x)
    trace = run_engine(reqs, rw, predictor, cfg)
    assert len(trace.completed_requests) == 3
    per_prefill = n_template_entries(TINY) + x.launches(64, TINY.layers)
    per_decode = n_template_entries(TINY) + x.launches(1, TINY.layers)
    for it in trace.iterations:
        assert it.n_kernels + it.n_skipped == (it.prefill_chunks * per_prefill
                                               + it.decode_batch * per_decode)


def test_the_shape_reads_a_hf_config():
    class Cfg:
        _name_or_path = "meta-llama/Llama-2-13b-hf"
        hidden_size, num_attention_heads, num_key_value_heads = 5120, 40, 40
        intermediate_size, num_hidden_layers = 13824, 40
        vocab_size, max_position_embeddings = 32000, 4096
    s = LlamaShape.from_hf_config(Cfg())
    assert s == LlamaShape(name="llama-2-13b-hf")
    assert abs(s.parameters() / 1e9 - 13.0) < 0.1
    assert s.kv_bytes_per_token() == 2 * 2 * 5120 * 40


# -- Qwen3: QK-norm and grouped-query attention ----------------------------------

from dynshape.llama import QWEN3_14B, llama_extras

TINY_QWEN = LlamaShape(name="tiny-qwen3", hidden=256, heads=4, kv_heads=2, intermediate=688,
                       layers=2, vocab=32000, max_position=2048, head_size=64, qk_norm=True)


def test_the_qwen3_14b_template_and_extras_have_the_predicted_counts(tmp_path):
    assert n_template_entries(QWEN3_14B) == 2418
    assert len(llama_template(QWEN3_14B, 1, 128)) == 2418
    x = llama_extras(QWEN3_14B)
    assert x.launches(1000, 40) == 210 and x.launches(1, 40) == 170
    rw = rewriter_for(QWEN3_14B, tmp_path)
    assert mixed_report(rw).classes_agree and mixed_report(rw).n_runs == 40
    for piece, want in ((pre(1000), 2628), (dec(512), 2588)):
        assert len(build_iteration_kernels_tagged(rw, [piece], fuse_linear=False, extras=x)) == want


def test_qwen3_shapes_use_the_kv_and_head_widths(tmp_path):
    rw = rewriter_for(TINY_QWEN, tmp_path)
    for b, s in ((1, 1000), (3, 77)):
        assert rw.expand(b, s, "prefill") == llama_template(TINY_QWEN, b, s)
    x = llama_extras(TINY_QWEN)
    by = {}
    for (q, _op), tag in build_iteration_kernels_tagged(rw, [dec(100)], fuse_linear=False,
                                                        extras=x):
        by.setdefault(tag.partition("+")[2], []).append(q)
    assert {q["dim"] for q in by["kv_cache_cat"]} == {2 * 64 * 101}     # kv_heads x head_dim x k
    assert {q["dim"] for q in by["repeat_kv"]} == {4 * 64 * 101}        # every query head
    gemms = [q for q in by[""] if "dimN" in q and q["batch"] == 1 and q["dimK"] == 256]
    assert sorted({q["dimN"] for q in gemms}) == [128, 256, 688, 32000]  # k/v, q, gate/up, head


def test_a_qwen3_config_reads_its_head_dim_and_qk_norm():
    class Cfg:
        _name_or_path, model_type = "Qwen/Qwen3-14B", "qwen3"
        hidden_size, num_attention_heads, num_key_value_heads, head_dim = 5120, 40, 8, 128
        intermediate_size, num_hidden_layers = 17408, 40
        vocab_size, max_position_embeddings, tie_word_embeddings = 151936, 40960, False
    s = LlamaShape.from_hf_config(Cfg())
    assert s == QWEN3_14B
    assert abs(s.parameters() / 1e9 - 14.8) < 0.1
    assert s.kv_bytes_per_token() == 2 * 2 * 1024 * 40


# -- Qwen3-32B, OLMo-2 (post-norm, fp32 RoPE), Phi-4 (fused projections) ------------

from dynshape.llama import OLMO2_7B, OLMO2_13B, PHI_4, QWEN3_32B


@pytest.mark.parametrize("shape,entries,prefill_extras,decode_extras", [
    (QWEN3_32B, 3858, 330, 266),
    (OLMO2_7B, 2000, 106, 74),
    (OLMO2_13B, 2496, 130, 90),
    (PHI_4, 1738, 210, 170),
])
def test_the_new_models_have_the_predicted_counts(shape, entries, prefill_extras,
                                                  decode_extras, tmp_path):
    assert n_template_entries(shape) == entries
    assert len(llama_template(shape, 1, 128)) == entries
    x = llama_extras(shape)
    assert x.launches(1000, shape.layers) == prefill_extras
    assert x.launches(1, shape.layers) == decode_extras
    rw = rewriter_for(shape, tmp_path)
    rep = mixed_report(rw)
    assert rep.classes_agree and rep.n_runs == shape.layers
    assert _lm_head_indices(rw) == [len(rw.base) - 1]
    for piece, want in ((pre(1000), entries + prefill_extras),
                        (dec(512), entries + decode_extras)):
        assert len(build_iteration_kernels_tagged(rw, [piece], fuse_linear=False,
                                                  extras=x)) == want


def test_olmo2_normalises_after_each_sublayer_and_keeps_rope_in_fp32():
    tagged = llama_template_labeled(TINY_OLMO, 1, 16)
    labels = [lab for _e, lab in tagged]
    q = [e[0] for e, _lab in tagged]
    # the rotary block ends in fp32: no casts to bf16
    assert labels[:7] == ["aten::copy_", "aten::bmm", "aten::cat", "aten::cos", "aten::mul",
                          "aten::sin", "aten::mul"]
    # the layer opens with q_proj, not a norm; q_norm multiplies by its weight in fp32
    assert labels[7] == "aten::mm" and q[7]["dimN"] == 256
    assert [(q[i]["op"], q[i]["prec"]) for i in (14, 15)] == [
        ("pointwise_mul", "fp32"), ("typecast_to_bf16", "fp32")]
    # RoPE writes fp32, then q and k are cast back to bf16 before attention
    assert labels[25] == "aten::mm" and q[26]["prec"] == "fp32" and q[30]["prec"] == "fp32"
    assert labels[36:39] == ["aten::copy_", "aten::copy_", "aten::bmm"]
    # o_proj, its norm, then the residual add; the MLP, its norm, the add
    assert labels[45] == "aten::mm" and labels[46] == "aten::copy_" and labels[54] == "aten::add"
    assert labels[59] == "aten::mm" and labels[68] == "aten::add" and labels[69] == "aten::mm"


def test_phi3_fuses_its_projections_and_copies_after_rope():
    tagged = llama_template_labeled(TINY_PHI, 1, 16)
    labels = [lab for _e, lab in tagged]
    s = TINY_PHI
    gemm_n = [e[0]["dimN"] for e, lab in tagged if lab == "aten::mm"]
    assert gemm_n == [s.q_hidden + 2 * s.kv_hidden, s.hidden, 2 * s.intermediate,
                      s.hidden] * s.layers + [s.vocab]
    assert labels.count("aten::cat") == 1 + 4 * s.layers     # rotary; rotate_half + pass, q and k
    assert labels.count("aten::silu") == s.layers


def test_olmo2_and_phi4_configs_read_their_family():
    class Olmo:
        _name_or_path, model_type = "allenai/OLMo-2-1124-13B", "olmo2"
        hidden_size, num_attention_heads, num_key_value_heads = 5120, 40, 40
        intermediate_size, num_hidden_layers = 13824, 40
        vocab_size, max_position_embeddings, tie_word_embeddings = 100352, 4096, False
        attention_bias, rope_scaling = False, None

    class Phi:
        _name_or_path, model_type = "microsoft/phi-4", "phi3"
        hidden_size, num_attention_heads, num_key_value_heads = 5120, 40, 10
        intermediate_size, num_hidden_layers = 17920, 40
        vocab_size, max_position_embeddings, tie_word_embeddings = 100352, 16384, False
        attention_bias, rope_scaling, sliding_window, partial_rotary_factor = False, None, None, 1.0

    assert LlamaShape.from_hf_config(Olmo()) == OLMO2_13B
    assert LlamaShape.from_hf_config(Phi()) == PHI_4
    for shape, billions in ((QWEN3_32B, 32.8), (OLMO2_7B, 7.3), (OLMO2_13B, 13.7),
                            (PHI_4, 14.7)):
        assert abs(shape.parameters() / 1e9 - billions) < 0.1, shape.name


def test_configs_the_template_would_get_wrong_are_refused():
    class Base:
        _name_or_path = "x/y"
        hidden_size, num_attention_heads, num_key_value_heads = 256, 4, 4
        intermediate_size, num_hidden_layers = 688, 2
        vocab_size, max_position_embeddings = 32000, 2048

    class Qwen2(Base):
        model_type = "qwen2"

    class Biased(Base):
        model_type, attention_bias = "llama", True

    class PhiMini(Base):
        model_type, partial_rotary_factor = "phi3", 0.75

    class PhiWindow(Base):
        model_type, sliding_window = "phi3", 2047

    class DynamicRope(Base):
        model_type, rope_scaling = "llama", {"rope_type": "dynamic", "factor": 2.0}

    for cfg in (Qwen2, Biased, PhiMini, PhiWindow, DynamicRope):
        with pytest.raises(ValueError):
            LlamaShape.from_hf_config(cfg())
