"""Fine-tune CLIP for text-to-person retrieval on RSTPReid -> models/finetuned/text2person/clip_t2p.pt."""
from src.person import t2p
from training.clip_finetune import args, finetune

if __name__ == "__main__":
    finetune(t2p.rstp(), args(), "models/finetuned/text2person", "clip_t2p.pt", "outputs/reports/finetune_t2p.json",
             zero_shot_key="zero_shot_fullimage_test", workers=6)
