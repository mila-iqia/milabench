#!/usr/bin/env python

from dataclasses import dataclass
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoProcessor, LlavaForConditionalGeneration

import argklass
from benchmate.dataset import RepeatDataset
from benchmate.observer import BenchObserver
from benchmate.toggles import get_observation_count
import torchcompat.core as compat


def apply_chat_template(texts):
    """Format one sample's conversation list into a LLaVA prompt."""
    formatted_conversation = "<image>\n"
    for conversation in texts:
        formatted_conversation += f"Human: {conversation['user'][0]}\n"
        formatted_conversation += f"Assistant: {conversation['assistant'][0]}\n"
    return formatted_conversation.strip()


def llava_collate(batch):
    """Flatten cauldron samples into lists the processor can batch."""
    images = []
    texts = []
    for item in batch:
        sample_images = item["images"]
        if isinstance(sample_images, (list, tuple)):
            images.append(sample_images[0] if len(sample_images) == 1 else sample_images)
        else:
            images.append(sample_images)
        texts.append(item["texts"])
    return {"images": images, "texts": texts}


class LlavaProcessCollate:
    """llava_collate + the processor (image resize/normalize, tokenization), run in the workers
    instead of on the training loop's critical path"""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        batch = llava_collate(batch)
        prompts = [apply_chat_template(texts) for texts in batch["texts"]]
        inputs = self.processor(
            text=prompts, images=batch["images"], return_tensors="pt", padding=True
        )
        labels = inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        inputs["n_images"] = len(batch["images"])
        return dict(inputs)


@dataclass
class Arguments:
    batch_size: int = 10
    epochs: int = 10
    seed: int = 42
    num_workers: int = 5
    gradient_accumulation_steps: int = 1


def main():
    parser = argklass.ArgumentParser(description="llava")
    parser.add_arguments(Arguments)
    args = parser.parse_args()

    accelerator = Accelerator(
        mixed_precision="no",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="all",
        project_dir="logs",
    )

    set_seed(args.seed)

    # Load LLaVA model and processor with device_map="auto"
    model = LlavaForConditionalGeneration.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        torch_dtype=torch.bfloat16,
        device_map=compat.device_type,
        revision="e2214c2851fadaf9241c9f9ac91dcdee51981021"
    )
    processor = AutoProcessor.from_pretrained(
        "llava-hf/llava-1.5-7b-hf",
        revision="e2214c2851fadaf9241c9f9ac91dcdee51981021"
    )

    # Load dataset and create DataLoader
    dataset = RepeatDataset(load_dataset("HuggingFaceM4/the_cauldron", "aokvqa")["train"])
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=LlavaProcessCollate(processor),
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )

    def batch_size_fn(batch):
        return batch["n_images"]

    observer = BenchObserver(
        batch_size_fn=batch_size_fn,
        earlystop=get_observation_count(70),
        raise_stop_program=True,
        stdout=True,
    )
    # fused: one kernel for the whole update of the 7B parameters (foreach: a chain per group)
    optimizer = observer.optimizer(torch.optim.AdamW(model.parameters(), lr=5e-5, fused=compat.device_type == "cuda"))
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    # model = torch.compile(model,backend="hpu_backend")

    for epoch in range(args.epochs):
        for i, batch in enumerate(observer.iterate(dataloader)):
            batch.pop("n_images")
            inputs = {
                k: v.to(
                    accelerator.device,
                    dtype=torch.float32 if v.dtype == torch.float16 else v.dtype,
                    non_blocking=True,
                )
                for k, v in batch.items()
            }

            outputs = model(**inputs)
  
            loss = outputs.loss
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)

            compat.mark_step()
            optimizer.step()
            compat.mark_step()
            optimizer.zero_grad()
            observer.record_loss(loss)

    assert epoch < 2, "milabench stopped the train script before the end of training"
    assert (
        observer.step < 70
    ), "milabench stopped the train script before the end of training"


if __name__ == "__main__":
    from voir.phase import StopProgram
    from benchmate.monitor import bench_monitor

    try:
        with bench_monitor():
            main()
    except StopProgram:
        pass