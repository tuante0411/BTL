from typing import Dict, List
import sacrebleu


def compute_corpus_metrics(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    """Tính sacreBLEU và chrF++ (word_order=2) trên chuỗi văn bản đã detokenize."""
    if not hyps or not refs:
        return {"bleu": 0.0, "chrf": 0.0}
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
    return {
        "bleu": round(float(bleu.score), 2),
        "chrf": round(float(chrf.score), 2),
    }


def compute_sentence_bleu(hyp: str, ref: str) -> float:
    return round(float(sacrebleu.sentence_bleu(hyp, [ref]).score), 2)
