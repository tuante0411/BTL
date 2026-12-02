import time
from pathlib import Path
from typing import Any, Dict, Tuple
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.tokenizer import FromScratchBPETokenizer
from src.evaluation.metrics import compute_corpus_metrics
from src.inference.greedy import greedy_decode_batch
from src.models.base_model import BaseNMTModel
from src.training.checkpoint import save_checkpoint
from src.training.loss import LabelSmoothingCrossEntropy
from src.training.scheduler import build_optimizer_and_scheduler
from src.utils.logger import MetricsLogger


class Trainer:
    """Vòng lặp huấn luyện chung cho cả 3 mô hình (AMP, Grad Clipping, Early Stopping, CSV Log)."""

    def __init__(
        self,
        model: BaseNMTModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer: FromScratchBPETokenizer,
        cfg: Dict[str, Any],
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = device

        tcfg = cfg["training"]
        self.epochs = int(tcfg["epochs"])
        self.patience = int(tcfg["patience"])
        self.grad_clip = float(tcfg["grad_clip"])
        self.use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"
        self.val_decode_max = int(tcfg.get("val_decode_max_samples", 500))

        self.criterion = LabelSmoothingCrossEntropy(
            pad_id=tokenizer.PAD_ID,
            smoothing=float(tcfg.get("label_smoothing", 0.1)),
        )
        self.eval_criterion = LabelSmoothingCrossEntropy(
            pad_id=tokenizer.PAD_ID,
            smoothing=0.0,  # Val Loss chuẩn NLL để so sánh công bằng giữa các Ablation
        )
        self.optimizer, self.scheduler, self.sched_mode = build_optimizer_and_scheduler(self.model, tcfg)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        run_id = cfg["run_id"]
        self.ckpt_path = Path(cfg["outputs"]["checkpoint_dir"]) / f"{run_id}_best.pt"
        self.logger = MetricsLogger(Path(cfg["outputs"]["log_dir"]) / f"{run_id}.csv")

    def _train_epoch(self, epoch: int) -> Tuple[float, float, float]:
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch)

        total_loss = 0.0
        total_tokens = 0
        t0 = time.perf_counter()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:02d}/{self.epochs} [Train]", leave=False)
        for batch in pbar:
            src = batch["src"].to(self.device)
            src_lens = batch["src_lens"].to(self.device)
            tgt = batch["tgt"].to(self.device)

            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]
            n_tokens = int((tgt_out != self.tokenizer.PAD_ID).sum().item())

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits, _ = self.model(src, src_lens, tgt_in)
                loss = self.criterion(logits, tgt_out)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.sched_mode == "step" and self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{self.optimizer.param_groups[0]['lr']:.2e}")

        elapsed = time.perf_counter() - t0
        avg_loss = total_loss / max(1, total_tokens)
        tok_per_sec = total_tokens / max(1e-6, elapsed)
        return avg_loss, elapsed, tok_per_sec

    @torch.no_grad()
    def _validate(self) -> Tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        hyps, refs = [], []
        max_len = int(self.cfg["decoding"]["max_decode_len"])

        for batch in self.val_loader:
            src = batch["src"].to(self.device)
            src_lens = batch["src_lens"].to(self.device)
            tgt = batch["tgt"].to(self.device)

            tgt_in = tgt[:, :-1]
            tgt_out = tgt[:, 1:]
            n_tokens = int((tgt_out != self.tokenizer.PAD_ID).sum().item())

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits, _ = self.model(src, src_lens, tgt_in)
                loss = self.eval_criterion(logits, tgt_out)

            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

            if self.val_decode_max <= 0 or len(hyps) < self.val_decode_max:
                _, pred_texts, _ = greedy_decode_batch(
                    self.model, src, src_lens, self.tokenizer, max_len=max_len
                )
                hyps.extend(pred_texts)
                refs.extend(batch["tgt_raw"])

        if self.val_decode_max > 0:
            hyps = hyps[: self.val_decode_max]
            refs = refs[: self.val_decode_max]

        val_loss = total_loss / max(1, total_tokens)
        scores = compute_corpus_metrics(hyps, refs)
        return val_loss, scores["bleu"], scores["chrf"]

    def fit(self) -> Path:
        best_bleu = -1.0
        no_improve = 0
        print(
            f"[Trainer] Bắt đầu huấn luyện run_id={self.cfg['run_id']} | "
            f"Params={self.model.count_parameters():,} | Device={self.device}"
        )

        for epoch in range(1, self.epochs + 1):
            train_loss, elapsed, tok_s = self._train_epoch(epoch)
            val_loss, val_bleu, val_chrf = self._validate()
            cur_lr = self.optimizer.param_groups[0]["lr"]

            if self.sched_mode == "epoch" and self.scheduler is not None:
                self.scheduler.step(val_loss)

            self.logger.log({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_bleu": val_bleu,
                "val_chrf": val_chrf,
                "lr": f"{cur_lr:.6e}",
                "epoch_time_sec": round(elapsed, 2),
                "tokens_per_sec": round(tok_s, 1),
            })

            print(
                f"Epoch {epoch:02d}/{self.epochs} | "
                f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
                f"ValBLEU={val_bleu:.2f} | ValChrF++={val_chrf:.2f} | "
                f"LR={cur_lr:.2e} | {elapsed:.1f}s ({tok_s:.0f} tok/s)"
            )

            if val_bleu > best_bleu:
                best_bleu = val_bleu
                no_improve = 0
                save_checkpoint(
                    path=self.ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    best_bleu=best_bleu,
                    cfg=self.cfg,
                    tokenizer_path=str(self.tokenizer.model_path),
                )
                print(f"  -> Lưu checkpoint tốt nhất mới (ValBLEU={best_bleu:.2f}): {self.ckpt_path}")
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"[EarlyStopping] Dừng sớm tại epoch {epoch} sau {self.patience} epoch không cải thiện.")
                    break

        print(f"[Done] Kết thúc huấn luyện. Best Val BLEU = {best_bleu:.2f} | Checkpoint: {self.ckpt_path}")
        return self.ckpt_path
