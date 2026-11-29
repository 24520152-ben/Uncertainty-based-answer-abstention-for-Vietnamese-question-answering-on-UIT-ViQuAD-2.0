"""Qwen generation adapted from the ViHSD attack generator."""

from src.llm.config import MODEL, MODEL_REVISION, SamplingConfig
from src.llm.constants import (
    PASSAGE_TEMPLATE,
    QUESTION_TEMPLATE,
    WITH_PASSAGE,
    WITHOUT_PASSAGE,
)


class QwenGenerator:
    def __init__(self, config: SamplingConfig, device: str = "cuda:0"):
        """Load Qwen3-14B with NF4 weights and FP16 compute on one GPU.

        Args:
            config: Generation settings for every model call.
            device: CUDA device holding the entire model.

        Raises:
            ValueError: No CUDA GPU is available or device is not CUDA.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Qwen NF4 generation requires an available CUDA GPU")
        self.config = config
        options = {"revision": MODEL_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": str(device)},
            dtype=torch.float16,
            attn_implementation="sdpa",
            **options,
        ).eval()

    def generate(self, question: str, passage: str | None, *, seed: int) -> str:
        """Generate one raw answer without exposing gold answers or labels.

        Args:
            question: Question text.
            passage: Supplied passage; None selects the closed-book prompt.
            seed: A distinct seed for this individual draw.

        Returns:
            Decoded answer before normalization or voting.

        Raises:
            ValueError: The prompt exceeds the model context window.
            RuntimeError: Generation is empty or reaches its output token limit.
        """
        import torch
        from transformers import set_seed

        config = self.config
        prompt = QUESTION_TEMPLATE.format(question=question)
        if passage is not None:
            prompt = PASSAGE_TEMPLATE.format(passage=passage, question=prompt)
        inputs = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": WITHOUT_PASSAGE if passage is None else WITH_PASSAGE,
                },
                {"role": "user", "content": prompt},
            ],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(self.model.device)
        length = inputs.input_ids.shape[1]
        if length + config.max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Prompt and output budget exceed the model context window")
        set_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                max_new_tokens=config.max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        tokens = output[0, length:]
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        if len(tokens) >= config.max_new_tokens and tokens[-1].item() not in eos:
            raise RuntimeError(
                "Answer reached max_new_tokens; increase the output budget"
            )
        answer = self.tokenizer.decode(tokens, skip_special_tokens=True)
        if not answer.strip():
            raise RuntimeError("Model produced an empty answer")
        return answer
