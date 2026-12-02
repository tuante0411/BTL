import pytest
import torch

from src.inference.beam_search import beam_search_batch
from src.inference.greedy import greedy_decode_batch
from src.models.base_model import build_model
from src.training.loss import LabelSmoothingCrossEntropy
from src.utils.config import load_config


class DummyTokenizer:
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    vocab_size = 256

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


@pytest.mark.parametrize(
    "model_yaml,exp_yaml,expect_attn",
    [
        ("configs/models/vanilla_seq2seq.yaml", None, False),
        ("configs/models/seq2seq_attn.yaml", None, True),
        ("configs/models/seq2seq_attn.yaml", "configs/experiments/ablation/attn_bahdanau.yaml", True),
        ("configs/models/seq2seq_attn.yaml", "configs/experiments/ablation/enc_unidirectional.yaml", True),
        ("configs/models/transformer.yaml", None, True),
        ("configs/models/transformer.yaml", "configs/experiments/ablation/tf_no_pe.yaml", True),
        ("configs/models/transformer.yaml", "configs/experiments/ablation/tf_single_head.yaml", True),
    ],
)
def test_forward_loss_and_decoding_all_models(model_yaml, exp_yaml, expect_attn):
    torch.manual_seed(0)
    cfg = load_config(model_yaml, exp_yaml)
    tok = DummyTokenizer()
    model = build_model(cfg, vocab_size=tok.vocab_size, pad_id=tok.PAD_ID)
    model.eval()

    B, S, T = 3, 12, 9
    src = torch.randint(4, tok.vocab_size, (B, S))
    src[1, 8:] = tok.PAD_ID
    src[2, 10:] = tok.PAD_ID
    src_lens = torch.tensor([12, 8, 10], dtype=torch.long)

    tgt = torch.randint(4, tok.vocab_size, (B, T + 1))
    tgt[:, 0] = tok.BOS_ID
    tgt[:, -1] = tok.EOS_ID

    logits, attn = model(src, src_lens, tgt[:, :-1])
    assert logits.shape == (B, T, tok.vocab_size)
    assert torch.isfinite(logits).all()

    if expect_attn:
        assert attn is not None
        assert attn.shape == (B, T, S)
        # Trọng số attention phải cộng lại xấp xỉ 1 trên chiều nguồn
        assert torch.allclose(attn.sum(dim=-1), torch.ones(B, T), atol=1e-4)
        # Vị trí PAD của câu nguồn không được nhận trọng số attention
        assert attn[1, :, 8:].abs().max().item() < 1e-5
    else:
        assert attn is None

    loss_fn = LabelSmoothingCrossEntropy(pad_id=tok.PAD_ID, smoothing=0.1)
    loss = loss_fn(logits, tgt[:, 1:])
    assert torch.isfinite(loss) and loss.item() > 0

    # Kiểm tra Greedy & Beam Search
    g_ids, g_txt, g_attn = greedy_decode_batch(model, src, src_lens, tok, max_len=6, return_attention=expect_attn)
    assert len(g_ids) == B and len(g_txt) == B
    if expect_attn:
        assert g_attn is not None and len(g_attn) == B

    b_ids, b_txt, b_attn = beam_search_batch(
        model, src[:2], src_lens[:2], tok, beam_size=3, max_len=6, return_attention=expect_attn
    )
    assert len(b_ids) == 2 and len(b_txt) == 2
    if expect_attn:
        assert b_attn is not None and len(b_attn) == 2


def test_transformer_causal_mask_no_future_leakage():
    """Đảm bảo Transformer Decoder KHÔNG rò rỉ token tương lai ở vị trí t+1 về vị trí <= t."""
    torch.manual_seed(0)
    cfg = load_config("configs/models/transformer.yaml")
    model = build_model(cfg, vocab_size=256, pad_id=0)
    model.eval()

    src = torch.randint(4, 256, (2, 10))
    src_lens = torch.tensor([10, 10])
    tgt1 = torch.randint(4, 256, (2, 8))
    tgt2 = tgt1.clone()
    tgt2[:, 5:] = torch.randint(4, 256, (2, 3))  # Đổi hoàn toàn các token từ vị trí 5 trở đi

    with torch.no_grad():
        logits1, _ = model(src, src_lens, tgt1)
        logits2, _ = model(src, src_lens, tgt2)

    # Các vị trí 0..4 phải giống hệt nhau tuyệt đối
    assert torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-5)


def test_parameter_budgets_are_comparable():
    vocab_size = 8000
    counts = {}
    for name in ("vanilla_seq2seq", "seq2seq_attn", "transformer"):
        cfg = load_config(f"configs/models/{name}.yaml")
        m = build_model(cfg, vocab_size=vocab_size, pad_id=0)
        counts[name] = m.count_parameters()
    print("\nParameter counts (vocab=8,000):", counts)
    assert max(counts.values()) / min(counts.values()) < 1.3
