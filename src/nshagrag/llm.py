import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"

GEN_DEFAULTS = dict(max_new_tokens=512, temperature=0.1, do_sample=True, top_p=0.95,
                    repetition_penalty=1.2, return_full_text=False)


def load_generator(quant: str = "fp16", model_id: str = MODEL_ID):
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if quant == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
    elif quant == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q,
                                                     low_cpu_mem_usage=True)
    else:
        raise ValueError(quant)
    return pipeline("text-generation", model=model, tokenizer=tok, **GEN_DEFAULTS)


class LCStyleLLM:

    def __init__(self, hf_pipeline):
        self.pipe = hf_pipeline

    @staticmethod
    def chat_prompt(system: str, human: str) -> str:
        return f"System: {system}\nHuman: {human}"

    def _call(self, prompt: str) -> str:
        out = self.pipe([prompt])
        out = out[0]
        if isinstance(out, list):
            out = out[0]
        return out["generated_text"]

    def chat(self, system: str, human: str) -> str:
        return self._call(self.chat_prompt(system, human))

    def text(self, prompt: str) -> str:
        return self._call(prompt)
