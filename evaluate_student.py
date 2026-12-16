import argparse
import json
import sys

from pathlib import Path

import pandas as pd
import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from rouge_score import rouge_scorer
from tqdm import tqdm

# from utils import convert_to_json
# from metric.evaluator import get_evaluator

# from alignscore import AlignScore


ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / "data" / "samsum" / "test.jsonl"
ALIGNSCORE_PATH = ROOT / "weights" / "AlignScore-base.ckpt"
UNIEVAL_PATH = ROOT / "UniEval"

NUM_BEAMS = 5
DEVICE = "cuda"

@torch.inference_mode()
def generate_predictions(output_dir):

    model_path = output_dir / "best_model"
    with open( output_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
        
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(DEVICE)

    model.eval()
    prefix = ("summarize: " if model.config.model_type == "t5" else "")

    dataset = load_dataset( "json", data_files=str(TEST_FILE), split="train")
    results = []

    for sample in tqdm(dataset):

        inputs = tokenizer( prefix + sample["dialogue"],return_tensors="pt",max_length=config["max_input_length"],truncation=True).to(DEVICE)
        output = model.generate(
            **inputs,
            max_length=config["max_target_length"],
            min_length=0,
            num_beams=config["num_beams"],
            length_penalty=1.0,
            no_repeat_ngram_size=0,
            early_stopping=True,
            do_sample=False
        )

        prediction = tokenizer.decode(output[0], skip_special_tokens=True)

        results.append({
            "dialogue": sample["dialogue"],
            "reference": sample["summary"],
            "prediction": prediction
        })

    df = pd.DataFrame(results)
    df.to_csv(output_dir / "predictions.csv",index=False)

    df.to_json(
        output_dir / "predictions.json",
        orient="records",
        force_ascii=False,
        indent=4
    )

    with open( output_dir / "summaries.json", "w", encoding="utf-8" ) as f:
        json.dump(
            df["prediction"].tolist(),
            f,
            ensure_ascii=False,
            indent=4
        )
        
        
def evaluate_rouge(df):
    
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = []

    for row in df.itertuples():
        
        result = scorer.score(row.reference, row.prediction)

        scores.append({
            "rouge1": result["rouge1"].fmeasure,
            "rouge2": result["rouge2"].fmeasure,
            "rougeL": result["rougeL"].fmeasure
        })

    return pd.DataFrame(scores)

def evaluate_alignscore(df):
    from alignscore import AlignScore
    scorer = AlignScore(
        model="roberta-base",
        batch_size=1,
        device="cpu",
        ckpt_path=str(ALIGNSCORE_PATH),
        evaluation_mode="nli_sp"
    )

    scores = scorer.score(
        contexts=df["dialogue"].tolist(),
        claims=df["prediction"].tolist()
    )

    return pd.DataFrame({ "alignscore": [ float(score) for score in scores ]})

def evaluate_unieval(df):

    sys.path.insert(0, str(UNIEVAL_PATH))

    from utils import convert_to_json
    from metric.evaluator import get_evaluator

    data = convert_to_json(
        output_list=df["prediction"].tolist(),
        src_list=df["dialogue"].tolist(),
        ref_list=df["reference"].tolist()
    )

    evaluator = get_evaluator("summarization")

    scores = evaluator.evaluate(
        data,
        print_result=True
    )

    return pd.DataFrame(scores).add_prefix("unieval_")
def save_metrics(output_dir, name, scores):

    scores.to_csv(output_dir / f"{name}.csv",index=False)
    scores.to_json(output_dir / f"{name}.json",orient="records",indent=4)

    print(scores.mean(numeric_only=True))
    
def consolidate_results(output_dir):

    with open(output_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    results = {
        "student": config["student"],
        "teacher": config["teacher"],
        "method": config["method"]
    }

    for metric in ["rouge", "alignscore", "unieval"]:

        path = output_dir / f"{metric}.csv"
        if path.exists():
            df = pd.read_csv(path)
            results.update(df.mean(numeric_only=True).to_dict())

    pd.DataFrame([results]).to_csv( output_dir / "metrics.csv",index=False)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(results)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",type=Path,required=True)

    parser.add_argument("--metric", default="rouge",
        choices=[
            "rouge",
            "alignscore",
            "unieval"
        ]
        )

    args = parser.parse_args()
    output_dir = args.folder
    predictions_file = output_dir / "predictions.json"
    
    if not predictions_file.exists():
        generate_predictions(output_dir)
        torch.cuda.empty_cache()

    with open(predictions_file,encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))

    if args.metric == "rouge":
        scores = evaluate_rouge(df)
        
    elif args.metric == "alignscore":
        scores = evaluate_alignscore(df)
        
    else:
        scores = evaluate_unieval(df)

    save_metrics( output_dir,args.metric,scores)

    consolidate_results(output_dir)

if __name__ == "__main__":

    main()
    