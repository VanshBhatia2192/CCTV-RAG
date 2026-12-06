"""Fine-tune CLIP for text-to-vehicle retrieval on our own captioned vehicle tracks
-> models/finetuned/text2vehicle/clip_t2v.pt."""
from src.vehicle import t2v
from training.clip_finetune import args, finetune

if __name__ == "__main__":
    finetune(t2v.load_vehicles(), args(), "models/finetuned/text2vehicle", "clip_t2v.pt",
             "outputs/reports/finetune_t2v.json")
