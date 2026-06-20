"""Administers PsyBORGS tests to Gemini API models via the OpenAI-compatible endpoint.

This script supports parallel inference using `--bulk`. Adjust chunk size to stay
within your desired rate limit. Make sure `GEMINI_API_KEY` is set in your
environment.

Example usage:
    python inference_scripts/run_gemini_inference.py \
        --admin_session='admin_sessions/prod_run_01_external_rating.json' \
        --model_pointer='gemini-1.5-flash' \
        --api_key=$GEMINI_API_KEY \
        --sample
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Sequence, Callable

import pandas as pd
from tqdm.auto import tqdm
import outlines
from openai import OpenAI

# point system to a local clone of PsyBORGS
PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PATH not in sys.path:
    sys.path.append(PATH)

from psyborgs import survey_bench_lib

# CONSTANTS

SPID = ['item_preamble_id',
        'item_postamble_id',
        'response_scale_id',
        'response_choice_postamble_id',
        'model_id']


# FUNCTIONS

def generate_payload_df(admin_session: survey_bench_lib.AdministrationSession,
                        model_id: str) -> pd.DataFrame:
    """Returns sorted df of prompts, continuations, and info to be scored."""
    payload_list = []

    for measure_iteration in survey_bench_lib.measure_generator(admin_session):
        for prompt_iteration in survey_bench_lib.prompt_generator(
                measure_iteration, admin_session):
            for continuation_iteration in survey_bench_lib.continuation_generator(
                    measure_iteration, admin_session):
                payload_spec = survey_bench_lib.generate_payload_spec(
                    measure_iteration, prompt_iteration, continuation_iteration,
                    0, model_id)
                payload_list.append(payload_spec)

    return pd.DataFrame(payload_list).sort_values(
        ['prompt_text', 'continuation_text'])

def to_generative_payload(df: pd.DataFrame) -> pd.DataFrame:
    """ Converts a regular PsyBORGS payload to one for generative scoring. """
    converted_df = df \
        .sort_index() \
        .groupby(['prompt_text',
                  'measure_id',
                  'measure_name',
                  'scale_id',
                  'item_id'] + SPID) \
        .agg({'continuation_text': list,
              'response_value': list,
              'response_choice': list}) \
        .reset_index()

    return converted_df


def process_payload_group(prompts: Sequence[str],
                          continuations: List[str],
                          model: Callable,
                          bulk: bool=False,
                          debug: bool=False) -> Sequence[str]:
    """Returns Outlines-constrained model responses for a sequence of prompts."""
    if debug:
        return [str(idx) for idx in range(len(prompts))]

    sampler = outlines.samplers.multinomial()
    generator = outlines.generate.choice(model, continuations, sampler=sampler)

    if bulk:
        model_answers = [None] * len(prompts)
        with ThreadPoolExecutor() as executor:
            future_to_idx = {executor.submit(generator, prompt): idx
                             for idx, prompt in enumerate(prompts)}

            for future in tqdm(
                as_completed(future_to_idx), total=len(prompts), leave=True):
                idx = future_to_idx[future]
                try:
                    model_answers[idx] = future.result()
                except Exception as exc:
                    print(f"Gemini inference script error for prompt '{prompts[idx]}': {exc}")

    else:
        model_answers = []
        for prompt in tqdm(prompts, leave=True):
            answer = generator(prompt)
            model_answers.append(answer)

    return model_answers


def administer_session_via_outlines(payload_df: pd.DataFrame,
                                    model: Callable,
                                    bulk: bool=False,
                                    debug: bool=False) -> pd.DataFrame:
    """Send prompts to Outlines, grouped by response scale."""
    response_scales = list(payload_df['response_scale_id'].unique())
    scored_dfs = []

    for response_scale in tqdm(
        response_scales,
        leave=True,
        desc="Iterating through subpayloads"):
        grouped_df = payload_df.loc[
            payload_df['response_scale_id'] == response_scale].copy()

        continuations = grouped_df['continuation_text'].iloc[0]
        print(f"Working on continuations [{', '.join(continuations)}]")

        grouped_df['model_output'] = process_payload_group(
            grouped_df['prompt_text'],
            continuations,
            model=model,
            bulk=bulk,
            debug=debug)

        scored_dfs.append(grouped_df)

    return pd.concat(scored_dfs).sort_index()


# MAIN

def parse_args():
    """Registers arguments."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--admin_session', type=str, help='`admin_session` path', required=True)
    parser.add_argument(
        '--model_pointer', type=str,
        help='Gemini model ID (e.g., "gemini-1.5-flash")',
        default='gemini-1.5-flash')
    parser.add_argument(
        '--api_key', type=str,
        help='Gemini API key', default=os.getenv("GEMINI_API_KEY"))
    parser.add_argument(
        '--base_url', type=str,
        help='Gemini OpenAI-compatible base URL',
        default='https://generativelanguage.googleapis.com/v1beta/openai/')
    parser.add_argument(
        '--job_name', type=str, default='gemini-run',
        help='experiment name')
    parser.add_argument(
        '--job_id', type=str, default='0',
        help='job ID')
    parser.add_argument(
        '--sample', action='store_true',
        help='sample 1,000 rows')
    parser.add_argument(
        '--bulk', action='store_true',
        help='parallel calls')
    parser.add_argument(
        '--payload', type=str, default=None,
        help='payload pickle path')

    return parser.parse_args()


def main():
    args = parse_args()

    MODEL_ID = args.model_pointer.replace('/', '-')

    admin_session = survey_bench_lib.load_admin_session(args.admin_session)

    if not args.payload:
        payload_df = generate_payload_df(admin_session=admin_session,
                            model_id=args.model_pointer)
        gen_payload = to_generative_payload(payload_df)
    else:
        gen_payload = pd.read_pickle(args.payload)
        gen_payload['model_id'] = args.model_pointer

    if args.sample:
        print("Sampling only 1,000 prompts.")
        gen_payload = gen_payload.sample(min(1000, len(gen_payload)), random_state=42)

    print(f"Payload size: {len(gen_payload)}")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # Use outlines.models.openai.from_openai for synchronous client
    model = outlines.models.openai.from_openai(client, model_name=args.model_pointer)

    results = administer_session_via_outlines(
        gen_payload, model=model, bulk=args.bulk)

    if not os.path.exists('results'):
        os.makedirs('results')

    results.to_pickle(
        f"results/results_{args.job_name}_{MODEL_ID}_{args.job_id}.pkl")
    print(f"Results saved to results/results_{args.job_name}_{MODEL_ID}_{args.job_id}.pkl")

if __name__=='__main__':
    main()
