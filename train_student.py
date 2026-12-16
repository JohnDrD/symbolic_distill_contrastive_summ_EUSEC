import argparse
import gc
import hashlib
import json
import time

from pathlib import Path

import pandas as pd
import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed
)

from transformers.trainer_utils import get_last_checkpoint

from pair_contrast.pair_contrast_data import (
    ContrastiveDataset,
    DataCollatorForContrastive as PairCollator
)


from pair_contrast.pair_contrast_trainer import ContrastiveTrainer

from margin_contrast.margin_contrast_data import (
    ContrastiveMultiDataset,
    DataCollatorForContrastive as MarginCollator
)

from margin_contrast.margin_contrast_trainer import SeqUnlikelihoodTrainer
from config import *

def load_student(student, method):

    model_id = STUDENTS[student]
    architecture = "t5" if "t5" in student else "bart"
    model_class = MODELS[method][architecture]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = model_class.from_pretrained(model_id)
    prefix = "summarize: " if architecture == "t5" else ""

    return model, tokenizer, prefix

def load_training_data(method, teacher, tokenizer, model, prefix):

    params = {
        "filename": str(TRAIN_FILES[teacher]),
        "tokenizer": tokenizer,
        "max_src_len": MAX_INPUT_LENGTH,
        "max_tgt_len": MAX_TARGET_LENGTH,
        "source_prefix": prefix
    }

    if method == "pair":

        dataset = ContrastiveDataset(
            **params,
            use_original_ref=USE_ORIGINAL_REF,
            n_contrast_pair=K
        )

        collator = PairCollator(
            tokenizer=tokenizer,
            model=model
        )

    else:
        dataset = ContrastiveMultiDataset(**params,  policy=CONTRAST_POLICY)
        collator = MarginCollator(tokenizer=tokenizer,model=model)

    return dataset, collator
def load_validation_data(tokenizer, prefix):

    dataset = load_dataset("json",data_files=str(VALIDATION_FILE),split="train")

    def preprocess(batch):
        
        dialogues = [prefix + text for text in batch["dialogue"]]

        inputs = tokenizer(dialogues, truncation=True, max_length=MAX_INPUT_LENGTH)
        targets = tokenizer(text_target=batch["summary"], truncation=True, max_length=MAX_TARGET_LENGTH)
        inputs["labels"] = targets["input_ids"]

        return inputs

    return dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset.column_names
    )
    
class StudentCollator:

    def __init__(self, train_collator, tokenizer, model):

        self.train_collator = train_collator
        self.validation_collator = DataCollatorForSeq2Seq( tokenizer=tokenizer, model=model)

    def __call__(self, features):
        
        if "source" in features[0]:
            return self.train_collator(features)

        return self.validation_collator(features)

class StudentTrainer(Seq2SeqTrainer):

    def __init__(self, method, **kwargs):

        super().__init__(**kwargs)

        self.method = method
        self.theta = PAIR_THETA

        self.args.alpha = MARGIN_ALPHA
        self.args.theta = MARGIN_THETA

        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):

        if "src_select_indices" not in inputs:

            base_model = self.accelerator.unwrap_model(model)

            outputs = super(type(base_model), base_model
            ).forward( **inputs, use_cache=False)

            loss = outputs.loss

        elif self.method == "pair":

            loss, logits = ContrastiveTrainer._compute_loss(self, model, inputs)
            outputs = {"logits": logits}

        else:
            loss, _, _, outputs = SeqUnlikelihoodTrainer._compute_loss(self,model,inputs )

        if return_outputs:
            return loss, outputs

        return loss
    
class StudentTrainer(Seq2SeqTrainer):

    def __init__(self, method, **kwargs):

        super().__init__(**kwargs)

        self.method = method
        self.theta = PAIR_THETA

        self.args.alpha = MARGIN_ALPHA
        self.args.theta = MARGIN_THETA

        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):

        if "src_select_indices" not in inputs:

            base_model = self.accelerator.unwrap_model(model)

            outputs = super( type(base_model), base_model
            ).forward(**inputs,use_cache=False)
            loss = outputs.loss

        elif self.method == "pair":

            loss, logits = ContrastiveTrainer._compute_loss(self, model, inputs )
            outputs = {"logits": logits}

        else:
            loss, _, _, outputs = SeqUnlikelihoodTrainer._compute_loss(self, model, inputs)

        if return_outputs:
            return loss, outputs
        return loss
    
class BestModelCallback(TrainerCallback):

    def __init__(self, output_dir, tokenizer):

        self.output_dir = output_dir
        self.tokenizer = tokenizer

        self.best_file = output_dir / "best.json"

        self.best_loss = float("inf")

        if self.best_file.exists():

            with open(self.best_file, encoding="utf-8") as f:

                self.best_loss = json.load(f)["eval_loss"]

    def on_evaluate(
        self,
        args,
        state,
        control,
        metrics,
        model,
        **kwargs
    ):

        loss = metrics["eval_loss"]

        if loss < self.best_loss:

            self.best_loss = loss
            model_path = self.output_dir / "best_model"
            model.save_pretrained(model_path)
            self.tokenizer.save_pretrained(model_path)
            
            result = {
                "step": state.global_step,
                "epoch": state.epoch,
                "eval_loss": loss
            }

            with open(self.best_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=4)

    def on_epoch_end(self, args, state, control, **kwargs):
        control.should_save = True
        return control
    
def get_training_args(output_dir, benchmark):
    
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,

        learning_rate=LEARNING_RATE,
        lr_scheduler_type="linear",
        optim="adamw_torch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=False,

        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        eval_strategy="no" if benchmark else "steps",
        eval_steps=EVAL_STEPS,

        save_steps=SAVE_STEPS,
        save_total_limit=2,
        save_only_model=False,

        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,

        prediction_loss_only=True,
        predict_with_generate=PREDICT_WITH_GENERATE,

        remove_unused_columns=False,
        max_steps=4 if benchmark else MAX_STEPS,

        report_to="none",
        seed=SEED,
        data_seed=SEED
    )
    
def train_student(student, teacher, method, benchmark=False):

    set_seed(SEED)

    experiment = {
        "student": STUDENTS[student],
        "teacher": TEACHERS[teacher],
        "method": method,
        "train_hash": hashlib.sha256( TRAIN_FILES[teacher].read_bytes() ).hexdigest(),
        "validation_hash": hashlib.sha256(VALIDATION_FILE.read_bytes()).hexdigest(),
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "learning_rate": LEARNING_RATE,
        "pair_theta": PAIR_THETA,
        "margin_alpha": MARGIN_ALPHA,
        "margin_theta": MARGIN_THETA,
        "max_input_length": MAX_INPUT_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "k": K,
        "max_steps": MAX_STEPS,
        "eval_steps": EVAL_STEPS,
        "save_steps": SAVE_STEPS,
        "num_beams": NUM_BEAMS,
        "seed": SEED
    }

    experiment_id = hashlib.sha256(json.dumps(experiment, sort_keys=True).encode()).hexdigest()[:10]

    output_dir = (RESULTS_DIR/ teacher/ student/ method/ experiment_id)

    if benchmark:
        output_dir = output_dir / "benchmark"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Student:", student)
    print("Teacher:", teacher)
    print("Method:", method)
    print("Output:", output_dir)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(experiment, f, indent=4)

    model, tokenizer, prefix = load_student(student,method)
    train_dataset, train_collator = load_training_data( method, teacher, tokenizer, model,prefix)
    validation_dataset = load_validation_data(tokenizer, prefix)

    collator = StudentCollator(train_collator, tokenizer,model)
    training_args = get_training_args(output_dir, benchmark)
    callbacks = []

    if not benchmark:

        callbacks.append(BestModelCallback(output_dir, tokenizer))

    trainer = StudentTrainer(method=method,model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=callbacks
    )

    checkpoint = None
    if not benchmark:
        checkpoint = get_last_checkpoint(str(output_dir))

    print("Training dataset:", TRAIN_FILES[teacher])
    print("Training examples:", len(train_dataset))
    print("Checkpoint:", checkpoint)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train(resume_from_checkpoint=checkpoint)

    torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    peak_memory = (torch.cuda.max_memory_allocated() / 1024**3)

    results = {
        "student": student,
        "teacher": teacher,
        "method": method,
        "training_examples": len(train_dataset),
        "global_steps": trainer.state.global_step,
        "epochs": trainer.state.epoch,
        "session_seconds": elapsed,
        "session_hours": elapsed / 3600,
        "peak_vram_gb": peak_memory
    }

    if benchmark:

        microbatches = (trainer.state.global_step * GRADIENT_ACCUMULATION)

        results["microbatches"] = microbatches
        results["estimated_hours"] = ( elapsed / trainer.state.global_step * MAX_STEPS / 3600)

        filename = "benchmark.json"
    else:
        filename = "training_results.json"

    with open(output_dir / filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    history = pd.DataFrame(trainer.state.log_history)
    history.to_csv(output_dir / "training_history.csv",index=False)

    history.to_json(output_dir / "training_history.json",orient="records",indent=4)

    print(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", default=STUDENT)
    parser.add_argument("--teacher",default=TEACHER)
    
    parser.add_argument("--method",default=METHOD)
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--all",action="store_true")

    args = parser.parse_args()

    if args.all:
        for student in STUDENTS:
            for method in ["pair", "margin"]:
                train_student(
                    student,
                    args.teacher,
                    method,
                    args.benchmark
                )
                gc.collect()
                torch.cuda.empty_cache()
    else:
        train_student(
            args.student,
            args.teacher,
            args.method,
            args.benchmark
        )

if __name__ == "__main__":

    main()