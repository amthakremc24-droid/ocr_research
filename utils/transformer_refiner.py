
from transformers import T5Tokenizer
from transformers import T5ForConditionalGeneration

import torch


class TransformerRefiner:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        # LOAD YOUR FINETUNED MODEL
        self.tokenizer = T5Tokenizer.from_pretrained(
            "./t5_ocr_refiner"
        )

        self.model = T5ForConditionalGeneration.from_pretrained(
            "./t5_ocr_refiner"
        ).to(self.device)

        self.model.eval()

    def refine(self, text):

        prompt = f"fix OCR: {text}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=32,
            num_beams=5,
            early_stopping=True
        )

        refined_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return refined_text.strip()

