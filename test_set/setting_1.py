import os
import argparse
from typing import List, Dict, Any

import datasets
from datasets import load_dataset, Dataset

def parse_arguments() -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(description="Filter and configure the RAID test dataset.")

    # Dataset configuration
    parser.add_argument("--human_samples_per_attack", type=int, required=True,
                        help="Number of human samples per domain/attack combination (REQUIRED).")
    parser.add_argument("--model_samples_per_attack", type=int, required=True,
                        help="Number of samples per AI model per domain/attack combination (REQUIRED).")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save the generated dataset (REQUIRED).")

    # Selection configuration
    parser.add_argument("--domains", nargs="+", required=True,
                        help="List of domains to include in the filtered dataset (REQUIRED). Example: --domains wiki reddit abstracts")
    parser.add_argument("--attacks", nargs="+", required=True,
                        help="List of attacks to include in the filtered dataset (REQUIRED). Example: --attacks none paraphrase")

    return parser.parse_args()

def load_and_filter_dataset(
    domains: List[str],
    attacks: List[str],
    human_samples_per_attack: int,
    model_samples_per_attack: int
) -> Dataset:
    """
    Loads the RAID dataset, filters it based on specified domains and attacks,
    and selects a configured number of samples for human and AI models.

    Args:
        domains (List[str]): List of domains to filter by.
        attacks (List[str]): List of attacks to filter by.
        human_samples_per_attack (int): Number of human samples to select for each
                                        domain/attack pair.
        model_samples_per_attack (int): Number of samples per AI model to select
                                        for each domain/attack pair.

    Returns:
        Dataset: The concatenated dataset containing the filtered and selected samples.
                 Returns an empty dataset if no samples are selected.

    Raises:
        FileNotFoundError: If the dataset_path does not exist or is not a valid dataset.
    """
    try:
        raid_test = load_dataset('MarcoMurgia97/raid_training_set')['train']
        print(f"Successfully loaded dataset")
    except FileNotFoundError:
        print(f"Error: Dataset not found")
        raise
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise # Re-raise other potential loading errors

    print(f"Available domains in source: {set(raid_test['domain'])}")
    print(f"Available attacks in source: {set(raid_test['attack'])}")
    print(f"Filtering for domains: {domains}")
    print(f"Filtering for attacks: {attacks}")

    list_of_filtered_ds: List[Dataset] = []

    # Pre-filter by model type for efficiency
    raid_filtered_human_base = raid_test.filter(lambda x: x["model"] == 'human')
    raid_filtered_ai_base = raid_test.filter(lambda x: x["model"] != 'human')

    # Pre-filter base AI models
    model_bases = {
        'mistral-chat': raid_filtered_ai_base.filter(lambda x: x["model"] == 'mistral-chat'),
        'cohere-chat': raid_filtered_ai_base.filter(lambda x: x["model"] == 'cohere-chat'),
        'gpt4': raid_filtered_ai_base.filter(lambda x: x["model"] == 'gpt4'),
        'mistral': raid_filtered_ai_base.filter(lambda x: x["model"] == 'mistral'),
        'gpt3': raid_filtered_ai_base.filter(lambda x: x["model"] == 'gpt3')
    }
    model_order = ['mistral-chat', 'cohere-chat', 'gpt4', 'mistral', 'gpt3'] # Define order for range selection

    for domain in domains:
        for attack in attacks:
            print(f"Processing Domain: {domain}, Attack: {attack}")

            # Filter and select Human samples
            human_filtered = raid_filtered_human_base.filter(
                lambda x: (x['domain'] == domain and x['attack'] == attack)
            )
            if len(human_filtered) > 0:
                # Select up to the requested number, handles cases with fewer available samples
                num_human_to_select = min(len(human_filtered), human_samples_per_attack)
                if num_human_to_select > 0:
                    human_selected = human_filtered.select(range(num_human_to_select))
                    list_of_filtered_ds.append(human_selected)
                    print(f"  Selected {len(human_selected)} human samples.")
                else:
                    print(f"  Skipping human samples for {domain}/{attack} as 0 were requested or available.")
            else:
                print(f"  No human samples found for {domain}/{attack}.")

            # Filter and select AI model samples
            for i, model_name in enumerate(model_order):
                model_base = model_bases[model_name]
                model_filtered = model_base.filter(
                    lambda x: (x['domain'] == domain and x['attack'] == attack)
                )

                if len(model_filtered) > 0:
              
                    num_model_to_select = min(len(model_filtered), model_samples_per_attack)

                    if num_model_to_select > 0:
                        # Select the first 'num_model_to_select' samples for this model/domain/attack
                        model_selected = model_filtered.select(range(num_model_to_select))
                        list_of_filtered_ds.append(model_selected)
                        print(f"  Selected {len(model_selected)} {model_name} samples.")
                    else:
                        print(f"  Skipping {model_name} samples for {domain}/{attack} as 0 were requested or available.")

                else:
                    print(f"  No {model_name} samples found for {domain}/{attack}.")

    if not list_of_filtered_ds:
        print("Warning: No datasets were selected based on the specified filters. Returning empty dataset.")
        if raid_test:
             return Dataset.from_dict(raid_test.features.dummy_schema)
        else:
             return Dataset.from_dict({})

    final_dataset = datasets.concatenate_datasets(list_of_filtered_ds)
    print(f"Finished processing. Total samples in final dataset: {len(final_dataset)}")

   

    return final_dataset

def main():
    
    args = parse_arguments()

    print("--- Dataset Filtering Configuration ---")
    print(f"Domains: {args.domains}")
    print(f"Attacks: {args.attacks}")
    print(f"Human Samples per Domain/Attack: {args.human_samples_per_attack}")
    print(f"Model Samples per Domain/Attack: {args.model_samples_per_attack}")
    print(f"Output Path: {args.output_path}")
    print("-------------------------------------")

    # Load and filter the dataset
    try:
        filtered_dataset = load_and_filter_dataset(
            args.domains,
            args.attacks,
            args.human_samples_per_attack,
            args.model_samples_per_attack
        )
    except Exception as e:
        print(f"Dataset filtering failed: {e}")
        return # Exit if loading/filtering fails

    if len(filtered_dataset) == 0:
        print("No data selected based on filters. Exiting without saving.")
        return

    # Prepare output path
    output_dir = args.output_path

    # Save the dataset
    print(f"Saving filtered dataset to: {output_dir}")
    try:
        os.makedirs(output_dir, exist_ok=True)
        filtered_dataset.save_to_disk(output_dir)
        print("Dataset successfully saved.")
        print(f"Dataset info:\n{filtered_dataset}")
    except Exception as e:
        print(f"Error saving dataset to {output_dir}: {e}")


if __name__ == "__main__":
    main()
