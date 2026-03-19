"""
Hugging Face Fine-tuning Trainer

Handles fine-tuning open-source models using Hugging Face Transformers.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from huggingface_hub import HfApi, login
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)

from src.config import settings
from src.database.models import Dataset, Experiment, ExperimentStatus


class TrainingProgressCallback(TrainerCallback):
    """Callback to track training progress."""

    def __init__(
        self,
        experiment_id: str,
        on_progress: Optional[Callable[[int, int, float], None]] = None,
    ):
        self.experiment_id = experiment_id
        self.on_progress = on_progress
        self.loss_history = []
        self.current_step = 0
        self.total_steps = 0

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self.total_steps = state.max_steps

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs:
            self.current_step = state.global_step
            if "loss" in logs:
                self.loss_history.append(logs["loss"])

            if self.on_progress:
                progress = (state.global_step / state.max_steps) * 100 if state.max_steps else 0
                self.on_progress(
                    state.global_step,
                    state.max_steps,
                    logs.get("loss", 0),
                )


class HuggingFaceTrainer:
    """
    Manages Hugging Face fine-tuning jobs.

    Supports:
    - LoRA/QLoRA fine-tuning
    - Full fine-tuning
    - 4-bit/8-bit quantization
    - Model upload to Hugging Face Hub
    """

    # Popular models for fine-tuning
    POPULAR_MODELS = [
        "meta-llama/Llama-2-7b-hf",
        "meta-llama/Llama-2-13b-hf",
        "meta-llama/Meta-Llama-3-8B",
        "mistralai/Mistral-7B-v0.1",
        "mistralai/Mixtral-8x7B-v0.1",
        "google/gemma-7b",
        "google/gemma-2b",
        "tiiuae/falcon-7b",
        "bigscience/bloom-7b1",
    ]

    def __init__(self, hf_token: Optional[str] = None):
        """
        Initialize trainer.

        Args:
            hf_token: Hugging Face token. Uses settings if not provided.
        """
        self.hf_token = hf_token or settings.huggingface_token
        if self.hf_token:
            login(token=self.hf_token)

        self.api = HfApi(token=self.hf_token)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.storage_path = Path(settings.storage_path) / "models" / "huggingface"
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def prepare_dataset(
        self,
        dataset: Dataset,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
    ) -> HFDataset:
        """
        Prepare a dataset for fine-tuning.

        Converts Nexus dataset format to Hugging Face Dataset format.

        Args:
            dataset: Nexus Dataset model
            tokenizer: Tokenizer to use
            max_length: Maximum sequence length

        Returns:
            Hugging Face Dataset
        """
        file_path = Path(dataset.file_path)

        # Load data
        if dataset.format == "csv":
            hf_dataset = load_dataset("csv", data_files=str(file_path), split="train")
        elif dataset.format in ["jsonl", "json"]:
            hf_dataset = load_dataset("json", data_files=str(file_path), split="train")
        else:
            raise ValueError(f"Unsupported format: {dataset.format}")

        # Format for training
        def format_example(example):
            if "messages" in example:
                # Chat format
                messages = example["messages"]
                if isinstance(messages, str):
                    messages = json.loads(messages)

                text = ""
                for msg in messages:
                    role = msg["role"]
                    content = msg["content"]
                    if role == "system":
                        text += f"<|system|>\n{content}</s>\n"
                    elif role == "user":
                        text += f"<|user|>\n{content}</s>\n"
                    elif role == "assistant":
                        text += f"<|assistant|>\n{content}</s>\n"
                return {"text": text}
            else:
                # Prompt/completion format
                prompt = example.get("prompt", "")
                completion = example.get("completion", "")
                return {"text": f"<|user|>\n{prompt}</s>\n<|assistant|>\n{completion}</s>"}

        hf_dataset = hf_dataset.map(format_example, remove_columns=hf_dataset.column_names)

        # Tokenize
        def tokenize(example):
            return tokenizer(
                example["text"],
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )

        hf_dataset = hf_dataset.map(tokenize, batched=True, remove_columns=["text"])
        return hf_dataset

    def load_model(
        self,
        model_name: str,
        use_4bit: bool = True,
        use_8bit: bool = False,
    ) -> tuple:
        """
        Load a model and tokenizer.

        Args:
            model_name: Hugging Face model name
            use_4bit: Use 4-bit quantization
            use_8bit: Use 8-bit quantization

        Returns:
            Tuple of (model, tokenizer)
        """
        # Quantization config
        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif use_8bit:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=self.hf_token,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            token=self.hf_token,
        )

        if bnb_config:
            model = prepare_model_for_kbit_training(model)

        return model, tokenizer

    def create_lora_config(
        self,
        r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        target_modules: Optional[List[str]] = None,
    ) -> LoraConfig:
        """
        Create LoRA configuration.

        Args:
            r: LoRA attention dimension
            lora_alpha: LoRA alpha parameter
            lora_dropout: Dropout probability
            target_modules: Modules to apply LoRA to

        Returns:
            LoRA configuration
        """
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

    def train(
        self,
        experiment: Experiment,
        dataset: Dataset,
        hyperparameters: Optional[Dict[str, Any]] = None,
        on_progress: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run fine-tuning job.

        Args:
            experiment: Experiment model
            dataset: Dataset model
            hyperparameters: Training hyperparameters
            on_progress: Callback for progress updates

        Returns:
            Training results
        """
        hp = hyperparameters or {}

        # Default hyperparameters
        epochs = hp.get("epochs", settings.default_epochs)
        batch_size = hp.get("batch_size", settings.default_batch_size)
        learning_rate = hp.get("learning_rate", settings.default_learning_rate)
        max_length = hp.get("max_length", 512)
        use_lora = hp.get("use_lora", True)
        use_4bit = hp.get("use_4bit", True)

        # LoRA params
        lora_r = hp.get("lora_r", 16)
        lora_alpha = hp.get("lora_alpha", 32)
        lora_dropout = hp.get("lora_dropout", 0.05)

        # Output directory
        output_dir = self.storage_path / str(experiment.id)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load model and tokenizer
        model, tokenizer = self.load_model(
            experiment.base_model,
            use_4bit=use_4bit,
        )

        # Apply LoRA if enabled
        if use_lora:
            lora_config = self.create_lora_config(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            model = get_peft_model(model, lora_config)

        # Prepare dataset
        train_dataset = self.prepare_dataset(dataset, tokenizer, max_length)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=hp.get("gradient_accumulation_steps", 4),
            learning_rate=learning_rate,
            weight_decay=hp.get("weight_decay", 0.01),
            warmup_ratio=hp.get("warmup_ratio", 0.03),
            logging_steps=hp.get("logging_steps", 10),
            save_steps=hp.get("save_steps", 100),
            save_total_limit=2,
            fp16=torch.cuda.is_available(),
            push_to_hub=False,
            report_to="none",
        )

        # Progress callback
        progress_callback = TrainingProgressCallback(
            experiment_id=str(experiment.id),
            on_progress=on_progress,
        )

        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            callbacks=[progress_callback],
            data_collator=lambda data: {
                "input_ids": torch.stack([torch.tensor(d["input_ids"]) for d in data]),
                "attention_mask": torch.stack([torch.tensor(d["attention_mask"]) for d in data]),
                "labels": torch.stack([torch.tensor(d["input_ids"]) for d in data]),
            },
        )

        # Train
        train_result = trainer.train()

        # Save model
        trainer.save_model(str(output_dir / "final"))
        tokenizer.save_pretrained(str(output_dir / "final"))

        # Save LoRA adapters separately if using LoRA
        if use_lora:
            model.save_pretrained(str(output_dir / "lora_adapters"))

        return {
            "status": "completed",
            "output_dir": str(output_dir),
            "loss_history": progress_callback.loss_history,
            "final_loss": progress_callback.loss_history[-1] if progress_callback.loss_history else None,
            "total_steps": progress_callback.total_steps,
            "train_runtime": train_result.metrics.get("train_runtime"),
            "train_samples_per_second": train_result.metrics.get("train_samples_per_second"),
        }

    def push_to_hub(
        self,
        model_path: str,
        repo_name: str,
        private: bool = True,
    ) -> str:
        """
        Push a trained model to Hugging Face Hub.

        Args:
            model_path: Local path to the model
            repo_name: Repository name on the Hub
            private: Whether to make the repo private

        Returns:
            Hub model URL
        """
        # Create repo
        repo_url = self.api.create_repo(
            repo_name,
            private=private,
            exist_ok=True,
        )

        # Upload model
        self.api.upload_folder(
            folder_path=model_path,
            repo_id=repo_name,
        )

        return repo_url

    def generate(
        self,
        model_path: str,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate text using a fine-tuned model.

        Args:
            model_path: Path to the model
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Returns:
            Generated text
        """
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        return tokenizer.decode(outputs[0], skip_special_tokens=True)


# Global trainer instance
huggingface_trainer = HuggingFaceTrainer() if settings.huggingface_token else None
