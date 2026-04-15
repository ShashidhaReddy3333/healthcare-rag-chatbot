"""
evaluation.py — RAGAS Evaluation of the RAG System
====================================================
Evaluates the RAG pipeline using four key RAGAS metrics:

    • Faithfulness       — Does the answer stay true to the retrieved context?
                           (Detects hallucinations)
    • Answer Relevancy   — Is the answer relevant to the question asked?
    • Context Precision  — Are the retrieved chunks actually relevant?
    • Context Recall     — Did we retrieve all necessary information?

Usage:
    # Run evaluation with built-in test set
    python -m src.evaluation

    # Run with a custom JSON test set
    python -m src.evaluation --test-file path/to/test_set.json

Test set JSON format:
    [
      {
        "question": "What are the symptoms of Type 2 diabetes?",
        "ground_truth": "Common symptoms include increased thirst, frequent urination..."
      },
      ...
    ]
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Built-in Medical Q&A Test Set ─────────────────────────────────────────────
# 25 question-answer pairs covering common healthcare topics
BUILTIN_TEST_SET: List[Dict[str, str]] = [
    {
        "question": "What are the diagnostic criteria for Type 2 diabetes?",
        "ground_truth": (
            "Type 2 diabetes is diagnosed when fasting plasma glucose is ≥126 mg/dL (7.0 mmol/L), "
            "or 2-hour plasma glucose ≥200 mg/dL (11.1 mmol/L) during an oral glucose tolerance test, "
            "or HbA1c ≥6.5%, or random plasma glucose ≥200 mg/dL with symptoms of hyperglycemia."
        ),
    },
    {
        "question": "What is the first-line treatment for hypertension?",
        "ground_truth": (
            "First-line treatment for hypertension includes lifestyle modifications such as "
            "dietary changes (DASH diet), reduced sodium intake, regular physical activity, "
            "weight loss, and limiting alcohol. Pharmacological first-line agents include "
            "thiazide diuretics, ACE inhibitors, ARBs, and calcium channel blockers."
        ),
    },
    {
        "question": "What are common drug interactions with warfarin?",
        "ground_truth": (
            "Warfarin interacts with many drugs. NSAIDs increase bleeding risk. "
            "Antibiotics like metronidazole, fluconazole, and ciprofloxacin increase INR. "
            "Rifampicin decreases warfarin effect. Amiodarone, statins, and SSRIs also "
            "interact with warfarin. Regular INR monitoring is essential."
        ),
    },
    {
        "question": "What are the WHO criteria for obesity classification?",
        "ground_truth": (
            "WHO classifies obesity using BMI: Underweight is <18.5, Normal is 18.5-24.9, "
            "Overweight is 25.0-29.9, Obesity Class I is 30.0-34.9, Class II is 35.0-39.9, "
            "and Class III (severe obesity) is ≥40.0 kg/m²."
        ),
    },
    {
        "question": "What are the standard symptoms of a myocardial infarction?",
        "ground_truth": (
            "Classic symptoms include chest pain or pressure radiating to the arm, jaw, or back, "
            "shortness of breath, sweating, nausea, vomiting, and lightheadedness. Women may "
            "present atypically with fatigue, jaw pain, or nausea without chest pain."
        ),
    },
    {
        "question": "What are the contraindications for aspirin use?",
        "ground_truth": (
            "Aspirin is contraindicated in active peptic ulcer disease, known hypersensitivity, "
            "children under 16 with viral illness (risk of Reye's syndrome), third trimester of "
            "pregnancy, bleeding disorders, and severe hepatic or renal impairment."
        ),
    },
    {
        "question": "How is penicillin allergy typically managed?",
        "ground_truth": (
            "Management includes documenting the allergy, avoiding penicillins and related "
            "beta-lactams. In mild allergy, cephalosporins may be used with caution. "
            "In severe allergy (anaphylaxis), alternative antibiotics such as macrolides, "
            "clindamycin, or fluoroquinolones are used. Allergy testing can confirm true allergy."
        ),
    },
    {
        "question": "What is the normal range for adult blood pressure?",
        "ground_truth": (
            "Normal blood pressure for adults is less than 120/80 mmHg. Elevated is 120-129/<80. "
            "Stage 1 hypertension is 130-139/80-89. Stage 2 hypertension is ≥140/90. "
            "Hypertensive crisis is >180/120 mmHg requiring immediate attention."
        ),
    },
    {
        "question": "What are the signs of anaphylaxis?",
        "ground_truth": (
            "Anaphylaxis signs include skin reactions (hives, flushing), respiratory difficulty "
            "(wheezing, stridor), rapid/weak pulse, drop in blood pressure, nausea, vomiting, "
            "dizziness, and loss of consciousness. Treatment is epinephrine (adrenaline) 0.3-0.5 mg IM."
        ),
    },
    {
        "question": "What is the recommended daily intake of sodium for adults?",
        "ground_truth": (
            "WHO recommends less than 2000 mg (2g) of sodium per day for adults, equivalent to "
            "5g of salt. This reduces the risk of cardiovascular disease and hypertension."
        ),
    },
    {
        "question": "What are the stages of chronic kidney disease?",
        "ground_truth": (
            "CKD is staged by GFR: Stage 1 (≥90 mL/min, kidney damage markers), "
            "Stage 2 (60-89), Stage 3a (45-59), Stage 3b (30-44), Stage 4 (15-29), "
            "Stage 5 (<15 or dialysis). Albuminuria categories further stratify risk."
        ),
    },
    {
        "question": "What vaccines are recommended for adults over 65?",
        "ground_truth": (
            "Recommended vaccines for adults ≥65 include annual influenza vaccine, "
            "Pneumococcal vaccines (PCV15/PCV20 and PPSV23), COVID-19 boosters, "
            "Tdap/Td booster every 10 years, Shingles vaccine (Shingrix, 2 doses), "
            "and RSV vaccine."
        ),
    },
    {
        "question": "What is the mechanism of action of metformin?",
        "ground_truth": (
            "Metformin primarily works by inhibiting hepatic gluconeogenesis (glucose production "
            "by the liver). It also improves insulin sensitivity in peripheral tissues, "
            "decreases intestinal glucose absorption, and activates AMPK. It does not cause hypoglycemia."
        ),
    },
    {
        "question": "What are the symptoms of hypothyroidism?",
        "ground_truth": (
            "Symptoms include fatigue, weight gain, cold intolerance, constipation, dry skin, "
            "hair loss, bradycardia, depression, cognitive impairment, myalgia, and in severe "
            "cases myxedema. Diagnosis is confirmed by elevated TSH and low T4."
        ),
    },
    {
        "question": "What is the treatment protocol for community-acquired pneumonia in adults?",
        "ground_truth": (
            "For outpatient non-severe CAP: amoxicillin or doxycycline. For those with comorbidities: "
            "combination therapy with amoxicillin/clavulanate plus a macrolide, or a respiratory "
            "fluoroquinolone. Inpatient CAP: beta-lactam plus macrolide or fluoroquinolone alone. "
            "ICU CAP: beta-lactam plus azithromycin or fluoroquinolone."
        ),
    },
    {
        "question": "How is atrial fibrillation managed?",
        "ground_truth": (
            "AF management includes rate control (beta-blockers, calcium channel blockers, digoxin), "
            "rhythm control (cardioversion, antiarrhythmics like flecainide or amiodarone), "
            "anticoagulation to prevent stroke (DOACs preferred over warfarin), "
            "and treating underlying causes."
        ),
    },
    {
        "question": "What are the indications for appendectomy?",
        "ground_truth": (
            "Appendectomy is indicated for acute appendicitis, perforated appendix, "
            "appendiceal abscess not responding to antibiotics, and appendiceal neoplasms. "
            "Uncomplicated appendicitis may be treated with antibiotics in selected patients."
        ),
    },
    {
        "question": "What is the APGAR score and what does it measure?",
        "ground_truth": (
            "The APGAR score evaluates newborn health at 1 and 5 minutes after birth. "
            "It measures: Appearance (skin color), Pulse (heart rate), Grimace (reflex response), "
            "Activity (muscle tone), and Respiration. Scored 0-2 each, total 0-10. "
            "7-10 is normal, 4-6 needs monitoring, 0-3 needs resuscitation."
        ),
    },
    {
        "question": "What are the risk factors for deep vein thrombosis?",
        "ground_truth": (
            "Risk factors include prolonged immobility, surgery, trauma, malignancy, "
            "oral contraceptives, pregnancy, obesity, previous DVT, thrombophilia (Factor V Leiden, "
            "antiphospholipid syndrome), heart failure, and dehydration. Virchow's triad describes "
            "stasis, hypercoagulability, and endothelial injury."
        ),
    },
    {
        "question": "What are the WHO pain ladder steps for cancer pain management?",
        "ground_truth": (
            "Step 1: Non-opioids (aspirin, paracetamol, NSAIDs) for mild pain. "
            "Step 2: Mild opioids (codeine, tramadol) ± non-opioids for moderate pain. "
            "Step 3: Strong opioids (morphine, oxycodone, fentanyl) ± non-opioids for severe pain. "
            "Adjuvants (antidepressants, anticonvulsants, steroids) at any step."
        ),
    },
    {
        "question": "What is the difference between Type 1 and Type 2 diabetes?",
        "ground_truth": (
            "Type 1 is an autoimmune condition causing absolute insulin deficiency, typically in "
            "younger patients, requiring lifelong insulin. Type 2 is characterized by insulin resistance "
            "and relative insulin deficiency, associated with obesity and lifestyle factors, "
            "managed with lifestyle changes, oral medications, and insulin if needed."
        ),
    },
    {
        "question": "What are the side effects of statins?",
        "ground_truth": (
            "Common side effects include myalgia (muscle pain), which can progress to myopathy or "
            "rarely rhabdomyolysis. Other effects include elevated liver enzymes, headache, GI upset, "
            "and increased risk of type 2 diabetes. Statins are generally well tolerated."
        ),
    },
    {
        "question": "What is the appropriate management for anemia of chronic disease?",
        "ground_truth": (
            "Management focuses on treating the underlying condition. Erythropoiesis-stimulating agents "
            "(EPO) may be used in CKD or chemotherapy-related anemia. Iron supplementation is given only "
            "if iron deficiency coexists. Blood transfusion for severe symptomatic anemia."
        ),
    },
    {
        "question": "What is the recommended colorectal cancer screening age?",
        "ground_truth": (
            "Average-risk adults should begin colorectal cancer screening at age 45. "
            "Options include annual high-sensitivity fecal immunochemical test (FIT), "
            "stool DNA test every 1-3 years, colonoscopy every 10 years, CT colonography every 5 years. "
            "Higher-risk individuals start screening earlier."
        ),
    },
    {
        "question": "What are the clinical features of meningitis?",
        "ground_truth": (
            "Classic triad: fever, neck stiffness (nuchal rigidity), and altered consciousness. "
            "Other features include severe headache, photophobia, phonophobia, nausea, vomiting, "
            "seizures, Kernig's and Brudzinski's signs. Bacterial meningitis is a medical emergency "
            "requiring immediate antibiotics."
        ),
    },
]


# ── Evaluation Runner ──────────────────────────────────────────────────────────

def run_evaluation(
    chain,
    test_set: Optional[List[Dict[str, str]]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate the RAG chain using RAGAS metrics.

    Args:
        chain: Compiled RAG chain from build_rag_chain().
        test_set: List of {"question": ..., "ground_truth": ...} dicts.
                  Defaults to BUILTIN_TEST_SET.
        verbose: Print progress to console.
    Returns:
        Dict with metric scores and per-question results.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset
    except ImportError as e:
        raise ImportError(
            "RAGAS is not installed. Run: pip install ragas datasets"
        ) from e

    from src.chain import ask

    test_set = test_set or BUILTIN_TEST_SET
    logger.info(f"Running RAGAS evaluation on {len(test_set)} questions…")

    questions, ground_truths, answers, contexts = [], [], [], []

    for i, item in enumerate(test_set):
        q = item["question"]
        gt = item["ground_truth"]
        if verbose:
            print(f"  [{i+1}/{len(test_set)}] {q[:70]}…")

        result = ask(chain, q)
        answers.append(result["answer"])
        contexts.append([doc.page_content for doc in result["context"]])
        questions.append(q)
        ground_truths.append(gt)

    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    result = evaluate(eval_dataset, metrics=metrics)

    scores = {
        "faithfulness": round(float(result["faithfulness"]), 4),
        "answer_relevancy": round(float(result["answer_relevancy"]), 4),
        "context_precision": round(float(result["context_precision"]), 4),
        "context_recall": round(float(result["context_recall"]), 4),
    }

    if verbose:
        print("\n" + "=" * 50)
        print("RAGAS Evaluation Results")
        print("=" * 50)
        for metric, score in scores.items():
            bar = "█" * int(score * 20)
            print(f"  {metric:<22} {score:.4f}  {bar}")
        print("=" * 50)

    return {"scores": scores, "detailed": result.to_pandas().to_dict(orient="records")}


def save_results(results: Dict[str, Any], output_path: str = "evaluation_results.json") -> None:
    """Save evaluation results to a JSON file."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS metrics")
    parser.add_argument("--test-file", type=str, help="Path to custom JSON test set")
    parser.add_argument("--output", type=str, default="evaluation_results.json")
    args = parser.parse_args()

    from src.vectorstore import load_vectorstore
    from src.chain import build_rag_chain

    test_set = None
    if args.test_file:
        with open(args.test_file) as f:
            test_set = json.load(f)
        logger.info(f"Loaded {len(test_set)} questions from {args.test_file}")

    vs = load_vectorstore()
    chain = build_rag_chain(vs)
    results = run_evaluation(chain, test_set=test_set, verbose=True)
    save_results(results, output_path=args.output)
