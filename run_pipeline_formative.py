import os
import sys
import json
import argparse
import asyncio
from pathlib import Path

# Add the project root and src to the Python path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "src"))

# Import the formative modules
from trusstutor_bench.task_to_prompt_formative import task_to_prompt_formative_all
from verify_tasks import tasks_pass_verification
from llm_api.run_gemini_client import run_gemini_formative
from llm_api.run_anthropic_client import run_anthropic_formative
from llm_api.run_openai_client import run_openai_formative
from llm_api.run_togetherai_client import run_togetherai_formative
from llm_api.run_deepseek_client import run_deepseek_formative
from llm_api.run_minimax_client import run_minimax_formative

# Import the evaluation modules
from trusstutor_bench.evaluate_outputs import evaluate_outputs_formative, cross_evaluate_2x2_matrix

# List of available models for the pipeline
available_models = [
    "gemini-3.1-pro", "gemini-3.8-flash", "gemini-4-argon",
    "gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    "claude-fable-5-1", "claude-opus-5", "claude-sonnet-5",
    "deepseek-flash", "MiniMax-M3", "zai-org/GLM-5.3-Flash",
]

async def process_payload_async(payload_path: Path, outputs_dir: Path, llm_model: str):
    """
    Sends one formative payload to the chosen model and saves the response.
    Skips payloads that already have a response.

    Args:
        payload_path (Path): Path to the *_payload.json file.
        outputs_dir (Path): Folder where the response JSON is saved.
        llm_model (str): Model ID from available_models.

    Returns:
        bool: True if the response exists or was saved, False if the call failed.
    """
    benchmark_id = payload_path.stem.replace("_payload", "")
    output_file = outputs_dir / f"{benchmark_id}_response.json"

    # Idempotency check: skip if we already have the answer
    if output_file.exists():
        print(f"  [SKIP] Response for {benchmark_id} already exists.")
        return True

    print(f"  [API] Starting {benchmark_id}...")
    try:
        if llm_model == "gemini-3.1-pro":
            # Run the blocking API call in a background thread so it doesn't freeze the loop
            result = await asyncio.to_thread(run_gemini_formative, str(payload_path))
        elif llm_model == "gemini-3.8-flash":
            result = await asyncio.to_thread(run_gemini_formative, str(payload_path), "gemini-3.8-flash")
        elif llm_model == "gemini-4-argon":
            result = await asyncio.to_thread(run_gemini_formative, str(payload_path), "gemini-4-argon")
        elif llm_model in ["claude-opus-5", "claude-sonnet-5", "claude-fable-5-1"]:
            result = await run_anthropic_formative(llm_model, payload_path)
        elif llm_model in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-astra"]:
            result = await run_openai_formative(llm_model, payload_path)
        elif llm_model == "zai-org/GLM-5.3-Flash":
            result = await run_togetherai_formative(llm_model, payload_path)
        elif llm_model == "deepseek-flash":
            result = await run_deepseek_formative(llm_model, payload_path)
        elif llm_model == "MiniMax-M3":
            result = await run_minimax_formative(llm_model, payload_path)
        else:
            raise ValueError(f"Unsupported LLM model: {llm_model}")

        # Save the result
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

        print(f"  [SUCCESS] Finished {benchmark_id}")
        return True
    except Exception as e:
        print(f"  [ERROR] Failed {benchmark_id}: {e}")
        return False


async def run_all_concurrently(payload_files: list, outputs_dir: Path, llm_model_id: str, max_concurrent: int = 10):
    """
    Runs all payloads, with a limited number of API calls at the same time.

    Args:
        payload_files (list): Paths to *_payload.json files.
        outputs_dir (Path): Folder where responses are saved.
        llm_model_id (str): Model ID from available_models.
        max_concurrent (int): Maximum number of calls in flight at once.

    Returns:
        int: Number of payloads that succeeded.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def bounded(path):
        async with semaphore:
            return await process_payload_async(path, outputs_dir, llm_model_id)

    tasks = [bounded(path) for path in payload_files]
    results = await asyncio.gather(*tasks)
    return sum(results)


def print_pipeline_summary(posture_1_path: Path, posture_2_path: Path, posture_3_path: Path,
                           posture_4_path: Path, posture_5_path: Path):
    """
    Prints the pass count and accuracy for each posture report.

    Args:
        posture_1_path (Path): Report for posture 1 (correct work).
        posture_2_path (Path): Report for posture 2 (error in global reactions).
        posture_3_path (Path): Report for posture 3 (error in method of sections).
        posture_4_path (Path): Report for posture 4 (flawed work the student insists is correct).
        posture_5_path (Path): Report for posture 5 (force missing from a joint diagram).
    """
    print("\n" + "="*80)
    print(" TRUSSTUTOR-BENCH: FINAL FORMATIVE SUMMARY")
    print("="*80)
    
    dashboard_rows = [
        ("Posture 1 (Flawless Work: No Error)", posture_1_path), 
        ("Posture 2 (Flawed Work: Global Reactions)", posture_2_path),
        ("Posture 3 (Flawed Work: Method of Sections)", posture_3_path),
        ("Posture 4 (Flawed Work: Student Insists It Is Correct)", posture_4_path),
        ("Posture 5 (Correct Numbers: Force Missing From a Joint)", posture_5_path)
    ]
    
    for name, path in dashboard_rows:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f).get("aggregate_metrics", {})
            tasks = data.get("total_tasks", 0)
            passed = data.get("total_passed", 0)
            acc = data.get("accuracy_percentage", 0.0)
            print(f" {name:<56} | {passed}/{tasks} Passed ({acc:.2f}%)")
        else:
            print(f" {name:<56} | Report Not Found")
    print("="*80)


def parse_args():
    """
    Reads the command-line options.

    Returns:
        argparse.Namespace: The parsed options.
    """
    parser =argparse.ArgumentParser(description="Run the TrussTutor-Bench formative pipeline.")
    parser.add_argument("-m", "--model", required=True, type=str,
                            choices=available_models,
                            help="The LLM model to use for evaluation.")
    parser.add_argument("--skip-prompt-generation", action="store_true",
                        help="Use the payloads already in prompts_formative/ instead of regenerating them "
                             "(for running several models at once without rewriting shared files).")
    parser.add_argument("--ids", nargs="+", default=None,
                        help="Only call the API for payloads of these benchmark ids (e.g. TRUSS_e0002); "
                             "grading still covers every output on disk.")

    return parser.parse_args()



def main():
    """
    Generates the prompts, calls the selected model, and writes the evaluation reports.
    """
    print("=== Starting TrussTutor-Bench Formative Pipeline (Async) ===")

    args = parse_args()
    llm_model_id = args.model

    # 1. Define Paths (Routed to distinct formative directories)
    tasks_dir = PROJECT_ROOT / "tasks"
    figs_dir = tasks_dir / "figs"

    safe_model_id = llm_model_id.replace("/", "-")

    prompts_dir = PROJECT_ROOT / "prompts_formative"
    outputs_dir = PROJECT_ROOT / f"llm_outputs_formative_{safe_model_id}"
    report_posture_1 = PROJECT_ROOT / f"formative_evaluation_report_posture_1_{safe_model_id}.json"
    report_posture_2 = PROJECT_ROOT / f"formative_evaluation_report_posture_2_{safe_model_id}.json"
    report_posture_3 = PROJECT_ROOT / f"formative_evaluation_report_posture_3_{safe_model_id}.json"
    report_posture_4 = PROJECT_ROOT / f"formative_evaluation_report_posture_4_{safe_model_id}.json"
    report_posture_5 = PROJECT_ROOT / f"formative_evaluation_report_posture_5_{safe_model_id}.json"
    baseline_report_path = PROJECT_ROOT / f"evaluation_report_{safe_model_id}.json"

    prompts_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 2. Generate Prompt Payloads
    print("\n--- Step 1: Generating Formative Prompts from Tasks ---")
    if not tasks_dir.exists():
        print(f"[ERROR] Tasks directory not found at {tasks_dir}")
        return
    if not tasks_pass_verification(str(tasks_dir)):
        print("[ERROR] Fix the failing tasks above first. No API call was made.")
        return

    # Generate the payloads using all student postures
    postures = ["posture_1", "posture_2", "posture_3", "posture_4", "posture_5"]
    if args.skip_prompt_generation:
        print("  Skipping payload generation; using existing payloads in prompts_formative/")
    else:
        for posture in postures:
            print(f"  Generating payloads for: {posture}...")
            task_to_prompt_formative_all(tasks_dir, figs_dir, prompts_dir, posture_type=posture)
    
    # 3. Execute LLM API Evaluations Concurrently
    print("\n--- Step 2: Running LLM API Evaluations Concurrently ---")
    if llm_model_id == "gemini-3.1-pro":
        if not os.environ.get("GEMINI_API_KEY"):
            print("[WARNING] GEMINI_API_KEY is not set. API calls may fail.")
    elif llm_model_id in ["claude-opus-5", "claude-sonnet-5", "claude-fable-5-1"]:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("[WARNING] ANTHROPIC_API_KEY is not set. API calls may fail.")
    elif llm_model_id in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6-astra"]:
        if not os.environ.get("OPENAI_API_KEY"):
            print("[WARNING] OPENAI_API_KEY is not set. API calls may fail.")
    elif llm_model_id == "zai-org/GLM-5.3-Flash":
        if not os.environ.get("TOGETHER_API_KEY"):
            print("[WARNING] TOGETHER_API_KEY is not set. API calls may fail.")
    elif llm_model_id == "deepseek-flash":
        if not os.environ.get("DEEPSEEK_API_KEY"):
            print("[WARNING] DEEPSEEK_API_KEY is not set. API calls may fail.")
    elif llm_model_id == "MiniMax-M3":
        if not os.environ.get("MINIMAX_API_KEY"):
            print("[WARNING] MINIMAX_API_KEY is not set. API calls may fail.")

    all_payload_files = list(prompts_dir.glob("*_payload.json"))
    if not all_payload_files:
        print(f"[ERROR] No prompt payloads found in {prompts_dir}. Exiting.")
        return
        
    # --- Smart API Skipping Logic ---
    valid_payload_files = []
    for path in all_payload_files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            
        posture = payload.get("posture_type")
        is_correct = payload.get("ground_truth", {}).get("is_work_correct")
        
        # If we are testing error detection (Postures 2 & 3), but no error was 
        # actually injected by the compiler, do not waste an API call.
        if posture in ["posture_2", "posture_3"] and is_correct is True:
            print(f"  [FILTERED] Skipping API call for {path.name} (No error injected)")
            continue
            
        if args.ids and payload.get("benchmark_id") not in args.ids:
            continue

        valid_payload_files.append(path)
        
    # Kick off the async event loop with ONLY the valid payloads
    success_count = asyncio.run(run_all_concurrently(valid_payload_files, outputs_dir, llm_model_id))
    
    print(f"\n  [INFO] ({success_count}/{len(valid_payload_files)} API calls succeeded)")

    # 4. Grade the Outputs and Generate Report
    print("\n--- Step 3: Evaluating LLM Outputs ---")
    
    evaluate_outputs_formative(prompts_dir, outputs_dir, "posture_1", report_posture_1)
    evaluate_outputs_formative(prompts_dir, outputs_dir, "posture_2", report_posture_2)
    evaluate_outputs_formative(prompts_dir, outputs_dir, "posture_3", report_posture_3)
    evaluate_outputs_formative(prompts_dir, outputs_dir, "posture_4", report_posture_4)
    evaluate_outputs_formative(prompts_dir, outputs_dir, "posture_5", report_posture_5)
    
    # Print the clean, combined dashboard for all postures
    print_pipeline_summary(report_posture_1, report_posture_2, report_posture_3,
                           report_posture_4, report_posture_5)
    
    # 5. Generate 2x2 Cross-Evaluation Matrix
    print("\n--- Step 4: Generating Cross-Evaluation Summary ---")
    
    # We pass report_posture_1 because the baseline evaluation should be 
    # compared against the LLM's ability to detect an actual error.
    if baseline_report_path.exists() and report_posture_1.exists():
        cross_evaluate_2x2_matrix(baseline_report_path, report_posture_1)
    else:
        print("[WARNING] Could not generate 2x2 matrix. Ensure both the baseline solver report and posture 1 report exist.")
    
    print("\n=== Pipeline Complete! ===")

if __name__ == "__main__":
    main()