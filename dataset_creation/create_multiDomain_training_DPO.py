#!/usr/bin/env python3
"""
RAID Dataset Processor for AI Detection

This script processes the RAID dataset to create balanced datasets of human and AI-generated text,
applying formatting for DPO (Direct Preference Optimization) training for AI detection models.

The processed dataset can be saved locally or pushed to the Hugging Face Hub.
"""

import os
import re
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Dict
from datasets import load_from_disk, concatenate_datasets, Dataset
from transformers import AutoTokenizer
from huggingface_hub import login


def parse_arguments() -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(description="Process RAID dataset for AI detection training")
    
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the processed dataset")
    parser.add_argument("--human_samples", type=int, default=1520,
                        help="Number of human samples per domain")
    parser.add_argument("--ai_samples_per_model", type=int, default=63,
                        help="Number of samples per AI model per domain")
    parser.add_argument("--domains", nargs="+", 
                        default=["abstracts", "wiki", "reddit", "recipes", "news", "poetry", "books"],
                        help="Domains to include in the dataset")
    parser.add_argument("--push_to_hub", action="store_true",
                        help="Push the dataset to Hugging Face Hub")
    parser.add_argument("--hub_repo_id", type=str, default=None,
                        help="Repository ID for Hugging Face Hub (username/repo_name)")
    parser.add_argument("--private", action="store_true",
                        help="Make the Hugging Face Hub repository private")
    
    return parser.parse_args()


def setup_tokenizer() -> AutoTokenizer:
    """
    Set up and return the tokenizer for text processing based on the specified model format.
    
    Returns:
        AutoTokenizer: Initialized tokenizer for processing text
    """
    return AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')


def login_to_hub() -> None:
    """
    Log in to Hugging Face Hub using the token from environment variables.
    """
    if 'PUSH_HF_TOKEN' in os.environ:
        login(token=os.environ['PUSH_HF_TOKEN'])
    else:
        print("Warning: PUSH_HF_TOKEN environment variable not found. Login might fail.")
        login()


def balance_dataset_human(raid_dataset: Dataset, domains: List[str], samples_per_domain: int) -> Dataset:
    """
    Create a balanced dataset from human-written content across specified domains.
    
    Args:
        raid_dataset: The source RAID dataset
        domains: List of domains to include
        samples_per_domain: Number of samples to include per domain
    
    Returns:
        Dataset: Balanced dataset of human-generated texts
    """
    list_of_datasets = []
    human_dataset = raid_dataset.filter(lambda example: example['model'] == 'human' and example['attack'] == 'none')
    
    print("Balancing human dataset across domains:")
    for domain in domains:
        domain_dataset = human_dataset.filter(lambda example: example['domain'] == domain.lower())
        
        if len(domain_dataset) < samples_per_domain:
            print(f"Warning: Only {len(domain_dataset)} samples available for human domain '{domain}' (requested {samples_per_domain})")
            list_of_datasets.append(domain_dataset)
        else:
            list_of_datasets.append(domain_dataset.select(range(samples_per_domain)))
            
        # Print some example titles to verify content
        print(f"Domain: {domain} - Example titles:")
        for i in range(0, min(5, len(domain_dataset)), max(1, len(domain_dataset)//5)):
            if i < len(domain_dataset):
                print(f"  - {domain_dataset[i]['title']}")
        print("------")
    
    return concatenate_datasets(list_of_datasets)


def balance_dataset_ai(raid_dataset: Dataset, domains: List[str], samples_per_model: int) -> Dataset:
    """
    Create a balanced dataset from AI-generated content across specified domains and models.
    
    Args:
        raid_dataset: The source RAID dataset
        domains: List of domains to include
        samples_per_model: Number of samples to include per AI model per domain
    
    Returns:
        Dataset: Balanced dataset of AI-generated texts
    """
    list_of_datasets = []
    ai_dataset = raid_dataset.filter(lambda example: example["model"] != 'human' and example['attack'] == 'none')
    
    # Define models to extract with their filtering conditions
    model_configs = [
        {
            "name": "mistral-chat",
            "filter": lambda ex, domain: (
                ex['model'] == 'mistral-chat' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling' and ex['repetition_penalty'] == 'yes'
            ),
            "range_start": 0,
            "range_end": samples_per_model
        },
        {
            "name": "cohere-chat",
            "filter": lambda ex, domain: (
                ex['model'] == 'cohere-chat' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling'
            ),
            "range_start": samples_per_model,
            "range_end": samples_per_model * 2
        },
        {
            "name": "gpt4",
            "filter": lambda ex, domain: (
                ex['model'] == 'gpt4' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling'
            ),
            "range_start": samples_per_model * 2,
            "range_end": samples_per_model * 3
        },
        {
            "name": "mistral",
            "filter": lambda ex, domain: (
                ex['model'] == 'mistral' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling' and ex['repetition_penalty'] == 'yes'
            ),
            "range_start": samples_per_model * 3,
            "range_end": samples_per_model * 4
        },
        {
            "name": "cohere",
            "filter": lambda ex, domain: (
                ex['model'] == 'cohere' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling'
            ),
            "range_start": samples_per_model * 4,
            "range_end": samples_per_model * 5
        },
        {
            "name": "gpt3",
            "filter": lambda ex, domain: (
                ex['model'] == 'gpt3' and ex['domain'] == domain.lower() and
                ex['decoding'] == 'sampling'
            ),
            "range_start": samples_per_model * 5,
            "range_end": samples_per_model * 6
        }
    ]
    
    print("Balancing AI dataset across domains and models:")
    for domain in domains:
        print(f"Processing domain: {domain}")
        
        for model_config in model_configs:
            filtered_dataset = ai_dataset.filter(
                lambda example: model_config["filter"](example, domain)
            )
            
            if len(filtered_dataset) < samples_per_model:
                print(f"Warning: Only {len(filtered_dataset)} samples available for model '{model_config['name']}' in domain '{domain}' (requested {samples_per_model})")
                if len(filtered_dataset) > 0:
                    list_of_datasets.append(filtered_dataset)
            else:
                list_of_datasets.append(filtered_dataset.select(range(samples_per_model)))
    
    return concatenate_datasets(list_of_datasets)


def get_balanced_datasets(raid_dataset: Dataset, domains: List[str], human_samples: int, 
                          ai_samples_per_model: int) -> Tuple[Dataset, Dataset]:
    """
    Create balanced datasets for both human and AI-generated content.
    
    Args:
        raid_dataset: The source RAID dataset
        domains: List of domains to include
        human_samples: Number of human samples per domain
        ai_samples_per_model: Number of samples per AI model per domain
    
    Returns:
        Tuple containing (human_dataset, ai_dataset)
    """
    print("Creating balanced human dataset...")
    raid_filtered_human = balance_dataset_human(raid_dataset, domains, human_samples)
    
    print("Creating balanced AI dataset...")
    raid_filtered_ai = balance_dataset_ai(raid_dataset, domains, ai_samples_per_model)
    
    # Calculate statistics
    human_avg_length = sum(len(example['generation'].split()) for example in raid_filtered_human) / len(raid_filtered_human)
    ai_avg_length = sum(len(example['generation'].split()) for example in raid_filtered_ai) / len(raid_filtered_ai)
    
    print(f"Human dataset: {len(raid_filtered_human)} examples, average length: {human_avg_length:.2f} words")
    print(f"AI dataset: {len(raid_filtered_ai)} examples, average length: {ai_avg_length:.2f} words")
    
    return raid_filtered_human, raid_filtered_ai


def apply_dpo_template(example: Dict, tokenizer: AutoTokenizer) -> Dict:
    """
    Apply the DPO (Direct Preference Optimization) template to format examples for training.
    
    Args:
        example: A dataset example
        tokenizer: The tokenizer to use for formatting
    
    Returns:
        Dict: The example with DPO formatting applied
    """
    text_to_detect = example['generation']
    text_to_detect = re.sub(r'\s+', ' ', text_to_detect)
    text_to_detect = text_to_detect.strip()
    
    item = {}
    prompt = f"""Given the following text:

        "{text_to_detect}"

        Analyze the text and determine if it was written by a human or generated by a large language model.
        Answer ONLY with "human" or "machine", without any additional comments."""
    
    item['dpo_prompt'] = tokenizer.apply_chat_template([{'content': prompt, 'role': 'user'}], tokenize=False)
    
    # Remove system message prefix if present
    system_prefix = '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>'
    item['dpo_prompt'] = item['dpo_prompt'].replace(system_prefix, '')
    
    # Create chosen and rejected responses based on the example's model
    h_tokenized = tokenizer.apply_chat_template([{'content': 'human', 'role': 'assistant'}], tokenize=False)
    a_tokenized = tokenizer.apply_chat_template([{'content': 'machine', 'role': 'assistant'}], tokenize=False)
    
    item['chosen'] = h_tokenized if example['model'] == 'human' else a_tokenized
    item['chosen'] = item['chosen'].replace(system_prefix, '')
    
    item['rejected'] = h_tokenized if example['model'] != 'human' else a_tokenized
    item['rejected'] = item['rejected'].replace(system_prefix, '')
    
    return item


def format_for_dpo(dataset: Dataset, tokenizer: AutoTokenizer) -> Dataset:
    """
    Format the dataset for DPO training by applying templates and renaming columns.
    
    Args:
        dataset: The dataset to format
        tokenizer: The tokenizer to use for formatting
    
    Returns:
        Dataset: The formatted dataset ready for DPO training
    """
    print("Applying DPO template to examples...")
    column_names = list(dataset.features)
    
    # Apply DPO template
    formatted_dataset = dataset.map(
        lambda example: apply_dpo_template(example, tokenizer),
        num_proc=1  # Can be increased for faster processing
    )
    
    # Remove original columns and rename dpo_prompt to prompt
    formatted_dataset = formatted_dataset.remove_columns(column_names).rename_columns({"dpo_prompt": "prompt"})
    
    print(f"Formatted dataset: {len(formatted_dataset)} examples")
    return formatted_dataset


def save_dataset(dataset: Dataset, args: argparse.Namespace) -> None:
    """
    Save the processed dataset locally and optionally push it to Hugging Face Hub.
    
    Args:
        dataset: The processed dataset to save
        args: Command line arguments
    """
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the dataset locally
    dataset_path = output_dir / "dpo_dataset"
    print(f"Saving dataset to {dataset_path}")
    dataset.save_to_disk(dataset_path)
    
    # Optionally push to Hugging Face Hub
    if args.push_to_hub:
        if not args.hub_repo_id:
            raise ValueError("hub_repo_id must be specified when push_to_hub is True")
        
        print(f"Pushing dataset to Hugging Face Hub: {args.hub_repo_id}")
        dataset.push_to_hub(args.hub_repo_id, private=args.private)


def main() -> None:
    """
    Main function to process the RAID dataset and save the results.
    """
    args = parse_arguments()
    
    # Setup
    tokenizer = setup_tokenizer()
    if args.push_to_hub:
        login_to_hub()
    
    # Load the dataset
    print(f"Loading RAID dataset")
    raid_train = load_dataset('MarcoMurgia97/raid_training_set')['train']
    
    # Process datasets
    dataset_human, dataset_ai = get_balanced_datasets(
        raid_train, 
        args.domains, 
        args.human_samples, 
        args.ai_samples_per_model
    )
    
    # Combine datasets
    combined_dataset = concatenate_datasets([dataset_human, dataset_ai])
    
    # Format for DPO
    formatted_dataset = format_for_dpo(combined_dataset, tokenizer)
    
    # Save results
    save_dataset(formatted_dataset, args)
    
    print("Processing complete!")
    print(f"Final dataset size: {len(formatted_dataset)} examples")
    print(f"Dataset saved to: {Path(args.output_dir) / 'dpo_dataset'}")
    
    if args.push_to_hub:
        print(f"Dataset pushed to: {args.hub_repo_id}")


if __name__ == '__main__':
    main()