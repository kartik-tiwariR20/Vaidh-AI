"""One-time conversion from the three Molab checkpoints. Requires torch, transformers, onnx."""

import shutil
import sys
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from engine import AS, infer


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.model = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits


if __name__ == "__main__":
    torch.set_num_threads(2)
    for name, src in [
        ("ranker_A", "ranker_A"),
        ("ranker_B", "ranker_B"),
        ("meeting", "meeting_model"),
    ]:
        path = Path(sys.argv[1]) / src
        out = AS / name
        out.mkdir(exist_ok=True)
        shutil.copyfile(path / "tokenizer.json", out / "tokenizer.json")
        model = Wrapper(
            AutoModelForSequenceClassification.from_pretrained(
                path, attn_implementation="eager", local_files_only=True
            )
        ).eval()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        inputs = tok("Who paid?", "The contractor paid.", return_tensors="pt")
        names = ["input_ids", "attention_mask", "token_type_ids"]
        args = tuple(inputs[n] for n in names)
        temp = out / "fp.onnx"
        torch.onnx.export(
            model,
            args,
            str(temp),
            input_names=names,
            output_names=["scores"],
            dynamic_axes={
                **{n: {0: "batch", 1: "length"} for n in names},
                "scores": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(
            str(temp),
            str(out / "model.onnx"),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        print(
            name,
            model(*args).detach().numpy(),
            infer(name, [("Who paid?", "The contractor paid.")]),
            flush=True,
        )
        temp.unlink()

