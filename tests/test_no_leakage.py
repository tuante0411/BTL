from pathlib import Path
import pytest
from src.data.tokenizer import FromScratchBPETokenizer
from src.utils.config import load_yaml


def test_subsets_are_nested_and_sizes_monotonic():
    cfg = load_yaml("configs/base.yaml")
    dcfg = cfg["data"]
    pair = f"{dcfg['src_lang']}-{dcfg['tgt_lang']}"
    proc_dir = Path(dcfg["processed_dir"]) / pair

    if not (proc_dir / f"train_100pct.{dcfg['src_lang']}").exists():
        pytest.skip("Chưa chạy scripts/prepare_data.py")

    def read_lines(name: str):
        return (proc_dir / f"{name}.{dcfg['src_lang']}").read_text(encoding="utf-8").splitlines()

    t10 = read_lines("train_10pct")
    t25 = read_lines("train_25pct")
    t50 = read_lines("train_50pct")
    t100 = read_lines("train_100pct")

    assert t100[: len(t10)] == t10
    assert t100[: len(t25)] == t25
    assert t100[: len(t50)] == t50
    assert len(t10) < len(t25) < len(t50) < len(t100)


def test_tokenizer_roundtrip_and_special_ids():
    cfg = load_yaml("configs/base.yaml")
    dcfg = cfg["data"]
    pair = f"{dcfg['src_lang']}-{dcfg['tgt_lang']}"
    tok_path = Path(dcfg["tokenizer_dir"]) / pair / "bpe_100pct.model"

    if not tok_path.exists():
        pytest.skip("Chưa huấn luyện tokenizer")

    tok = FromScratchBPETokenizer(tok_path)
    assert tok.PAD_ID == 0 and tok.UNK_ID == 1 and tok.BOS_ID == 2 and tok.EOS_ID == 3

    sample = "Attention mechanisms help neural machine translation handle long sentences."
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.BOS_ID and ids[-1] == tok.EOS_ID
    assert tok.decode(ids) == sample
