#!/usr/bin/env python3
"""
Dataset Balancer for AI vs Human Text Detection

This script prepares balanced datasets from RAID and M4GT corpora for training text
classification models to distinguish between human and AI-generated content across 
various domains. It allows configuring sample sizes for each source and model via 
command-line arguments.
"""

import json
import argparse
import random
import re
from pathlib import Path
from typing import List, Tuple, Dict, Any
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import AutoTokenizer
from huggingface_hub import login
import os

def parse_arguments() -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(
        description="Balance and prepare datasets from RAID and M4GT for AI detection training"
    )
    
    # Required arguments
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the processed dataset")
    parser.add_argument("--output_format", type=str, choices=["disk", "hf", "json"], default="disk",
                        help="Output format: save to disk, push to HuggingFace, or export as JSON")
    parser.add_argument("--hf_repo_id", type=str, 
                        help="HuggingFace repository ID for uploading (required if output_format is 'hf')")
    parser.add_argument("--dpo_format", action="store_true",
                        help="Format dataset for DPO training")
    
    # Dataset sizes
    parser.add_argument("--human_samples_per_domain", type=int, default=2660,
                        help="Target number of human samples per domain")
    parser.add_argument("--raid_ai_samples_per_model", type=int, default=790,
                        help="Number of AI samples from RAID per model per domain")
    parser.add_argument("--m4gt_ai_samples_per_model", type=int, default=180,
                        help="Number of AI samples from M4GT per model per domain")
    
    # Domain configuration
    parser.add_argument("--raid_domains", nargs="+", 
                        default=["abstracts", "reddit"],
                        help="Domains to include from RAID dataset")
    parser.add_argument("--m4gt_domains", nargs="+", 
                        default=["arxiv", "reddit"],
                        help="Corresponding domains from M4GT dataset")
    
    # Model selection
    parser.add_argument("--raid_models", nargs="+",
                        default=["llama-chat", "mistral"],
                        help="AI models to include from RAID dataset")
    parser.add_argument("--m4gt_models", nargs="+",
                        default=["gpt4", "mixtral-8x7b", "gemma-7b-it", "cohere", "davinci", "llama3-8b"],
                        help="AI models to include from M4GT dataset")
    
    # Token for HuggingFace upload
    parser.add_argument("--hf_token", type=str,
                        help="HuggingFace token for uploading (alternatively set PUSH_HF_TOKEN env var)")
    
    # Model for DPO tokenization
    parser.add_argument("--tokenizer_name", type=str,
                        default="meta-llama/Llama-3.1-8B-Instruct",
                        help="Tokenizer to use for DPO formatting")
    
    return parser.parse_args()

def load_datasets() -> Tuple[Dataset, Dict]:
    """
    Load datasets from specified sources.
    
    Args:
        args: Command line arguments
        
    Returns:
        Tuple containing (raid_dataset, m4gt_dataset)
    """
    print(f"Loading RAID dataset")
    try:
        # Try to load as a local path first
        raid_train = load_dataset('MarcoMurgia97/raid_training_set')['train']
    except Exception as e:
        print(f"Error loading RAID dataset: {e}")
        raise
    
    print(f"Loading M4GT dataset")
    try:
        m4gt = load_dataset("Jinyan1/COLING_2025_MGT_en", trust_remote_code=True)
        # Rename columns in M4GT to match RAID format
        m4gt_dataset['train'] = m4gt_dataset['train'].rename_columns(
            {"text": "generation", "sub_source": "domain"}
        )
    except Exception as e:
        print(f"Error loading M4GT dataset: {e}")
        raise
    
    print(f"Successfully loaded both datasets")
    return raid_dataset, m4gt_dataset

def balance_dataset_human(raid_dataset: Dataset, m4gt_dataset: Dict, 
                         raid_domains: List[str], m4gt_domains: List[str], 
                         samples_per_domain: int) -> Dataset:
    """
    Create a balanced dataset from human-written content across specified domains.
    
    Args:
        raid_dataset: The source RAID dataset
        m4gt_dataset: The source M4GT dataset
        raid_domains: List of domains to include from RAID
        m4gt_domains: List of corresponding domains to include from M4GT
        samples_per_domain: Target number of samples per domain
    
    Returns:
        A balanced dataset with human content
    """
    list_of_datasets = []
    human_ds_raid = raid_dataset.filter(lambda example: example['model'] == 'human' and example['attack'] == 'none')
    
    print("\nBalancing human dataset across domains:")
    for raid_domain, m4gt_domain in zip(raid_domains, m4gt_domains):
        print(f"Processing domain pair: RAID '{raid_domain}' - M4GT '{m4gt_domain}'")
        
        # Get samples from RAID
        ds_raid = human_ds_raid.filter(lambda example: example['domain'] == raid_domain.lower())
        raid_samples_count = len(ds_raid)
        print(f"  - Found {raid_samples_count} human samples from RAID for domain '{raid_domain}'")
        list_of_datasets.append(ds_raid)
        
        # Calculate how many samples we need from M4GT to reach the target
        m4gt_samples_needed = samples_per_domain - raid_samples_count
        
        if m4gt_samples_needed > 0:
            # Get samples from M4GT
            ds_m4gt = m4gt_dataset['train'].filter(
                lambda example: (example["model"] == 'human' and 
                                 example['source'] == 'm4gt' and 
                                 example['lang'] == 'en' and
                                 example['domain'] == m4gt_domain.lower())
            )
            
            m4gt_available = len(ds_m4gt)
            print(f"  - Found {m4gt_available} human samples from M4GT for domain '{m4gt_domain}'")
            
            if m4gt_available < m4gt_samples_needed:
                print(f"  - Warning: Not enough M4GT samples. Using all {m4gt_available} available samples.")
                list_of_datasets.append(ds_m4gt)
            else:
                print(f"  - Using {m4gt_samples_needed} samples from M4GT")
                list_of_datasets.append(ds_m4gt.select(range(m4gt_samples_needed)))
        
        print("------")
    
    result = concatenate_datasets(list_of_datasets)
    print(f"Total human samples: {len(result)}")
    return result

def balance_dataset_ai(raid_dataset: Dataset, m4gt_dataset: Dict, 
                      raid_domains: List[str], m4gt_domains: List[str],
                      raid_models: List[str], m4gt_models: List[str],
                      raid_samples_per_model: int, m4gt_samples_per_model: int) -> Dataset:
    """
    Create a balanced dataset from AI-generated content across specified domains and models.
    
    Args:
        raid_dataset: The source RAID dataset
        m4gt_dataset: The source M4GT dataset
        raid_domains: List of domains to include from RAID
        m4gt_domains: List of corresponding domains to include from M4GT
        raid_models: List of AI models to include from RAID
        m4gt_models: List of AI models to include from M4GT
        raid_samples_per_model: Number of samples per AI model per domain from RAID
        m4gt_samples_per_model: Number of samples per AI model per domain from M4GT
    
    Returns:
        A balanced dataset with AI-generated content
    """
    list_of_datasets = []
    ai_ds_raid = raid_dataset.filter(lambda example: example["model"] != 'human' and example['attack'] == 'none')
    
    print("\nBalancing AI dataset across domains and models:")
    
    # Define models to extract with their filtering conditions
    raid_model_filters = {
        "llama-chat": lambda ex, domain: (
            ex['model'] == 'llama-chat' and ex['domain'] == domain.lower() and
            ex['decoding'] == 'sampling' and ex['repetition_penalty'] == 'yes'
        ),
        "mistral": lambda ex, domain: (
            ex['model'] == 'mistral' and ex['domain'] == domain.lower() and
            ex['decoding'] == 'sampling' and ex['repetition_penalty'] == 'yes'
        )
    }
    
    m4gt_model_filters = {
        "gpt4": lambda ex, domain: (
            ex['model'] == 'gpt4' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        ),
        "mixtral-8x7b": lambda ex, domain: (
            ex['model'] == 'mixtral-8x7b' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        ),
        "gemma-7b-it": lambda ex, domain: (
            ex['model'] == 'gemma-7b-it' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        ),
        "cohere": lambda ex, domain: (
            ex['model'] == 'cohere' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        ),
        "davinci": lambda ex, domain: (
            ex['model'] == 'davinci' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        ),
        "llama3-8b": lambda ex, domain: (
            ex['model'] == 'llama3-8b' and ex['source'] == 'm4gt' and 
            ex['lang'] == 'en' and ex['domain'] == domain.lower()
        )
    }
    
    # Check that all specified models are supported
    for model in raid_models:
        if model not in raid_model_filters:
            raise ValueError(f"Unsupported RAID model: {model}")
    
    for model in m4gt_models:
        if model not in m4gt_model_filters:
            raise ValueError(f"Unsupported M4GT model: {model}")
    
    for raid_domain, m4gt_domain in zip(raid_domains, m4gt_domains):
        print(f"Processing domain pair: RAID '{raid_domain}' - M4GT '{m4gt_domain}'")
        
        # Process RAID models
        for model_name in raid_models:
            filtered_dataset = ai_ds_raid.filter(
                lambda example: raid_model_filters[model_name](example, raid_domain)
            )
            
            available_samples = len(filtered_dataset)
            print(f"  - Found {available_samples} samples from RAID model '{model_name}' in domain '{raid_domain}'")
            
            if available_samples < raid_samples_per_model:
                print(f"  - Warning: Not enough samples. Using all {available_samples} available samples.")
                list_of_datasets.append(filtered_dataset)
            else:
                print(f"  - Using {raid_samples_per_model} samples")
                list_of_datasets.append(filtered_dataset.select(range(raid_samples_per_model)))
        
        # Process M4GT models
        for model_name in m4gt_models:
            filtered_dataset = m4gt_dataset['train'].filter(
                lambda example: m4gt_model_filters[model_name](example, m4gt_domain)
            )
            
            available_samples = len(filtered_dataset)
            print(f"  - Found {available_samples} samples from M4GT model '{model_name}' in domain '{m4gt_domain}'")
            
            if available_samples < m4gt_samples_per_model:
                print(f"  - Warning: Not enough samples. Using all {available_samples} available samples.")
                list_of_datasets.append(filtered_dataset)
            else:
                print(f"  - Using {m4gt_samples_per_model} samples")
                list_of_datasets.append(filtered_dataset.select(range(m4gt_samples_per_model)))
        
        print("------")
    
    result = concatenate_datasets(list_of_datasets)
    print(f"Total AI samples: {len(result)}")
    return result

def analyze_datasets(human_dataset: Dataset, ai_dataset: Dataset, domains: List[str]) -> None:
    """
    Analyze the balanced datasets and print statistics.
    
    Args:
        human_dataset: The balanced human dataset
        ai_dataset: The balanced AI dataset
        domains: List of domains in the datasets
    """
    print("\nDataset Statistics:")
    
    # Calculate average text length for both datasets
    if len(human_dataset) > 0:
        human_avg_length = sum(len(example['generation'].split()) for example in human_dataset) / len(human_dataset)
        print(f"Human dataset average length: {human_avg_length:.2f} words")
    
    if len(ai_dataset) > 0:
        ai_avg_length = sum(len(example['generation'].split()) for example in ai_dataset) / len(ai_dataset)
        print(f"AI dataset average length: {ai_avg_length:.2f} words")
    
    # Calculate per-domain statistics
    total_human = len(human_dataset)
    total_ai = len(ai_dataset)
    domains_count = len(domains)
    
    print(f"Total human samples: {total_human} (avg {total_human/domains_count:.1f} per domain)")
    print(f"Total AI samples: {total_ai} (avg {total_ai/domains_count:.1f} per domain)")
    
    # Display model distribution in AI dataset
    model_counts = {}
    for example in ai_dataset:
        model = example['model']
        model_counts[model] = model_counts.get(model, 0) + 1
    
    print("\nAI Model Distribution:")
    for model, count in sorted(model_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {model}: {count} samples ({count/total_ai*100:.1f}%)")

def apply_dpo_template(example: Dict[str, Any], tokenizer: Any) -> Dict[str, Any]:
    """
    Format an example for DPO (Direct Preference Optimization) training.
    
    Args:
        example: A dataset example containing text and labels
        tokenizer: Tokenizer for the target model
        
    Returns:
        Formatted example with prompt, chosen and rejected responses
    """
    text_to_detect = example['generation']
    text_to_detect = re.sub(r'\s+', ' ', text_to_detect)
    text_to_detect = text_to_detect.strip()
    
    item = {}
    prompt = f"""Given the following text:

        "{text_to_detect}"

        Analyze the text and determine if it was written by a human or generated by a large language model.
        Answer ONLY with "human" or "machine", without any additional comments."""
    
    # Create tokenized prompts using model's chat template
    item['prompt'] = tokenizer.apply_chat_template([{'content': prompt, 'role': 'user'}], tokenize=False)
    
    # Clean up any system headers that might be added
    item['prompt'] = re.sub(
        r'<\|begin_of_text\|><\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>',
        '',
        item['prompt']
    )
    
    # Create chosen and rejected responses based on ground truth
    h_tokenized = tokenizer.apply_chat_template([{'content': 'human', 'role': 'assistant'}], tokenize=False)
    a_tokenized = tokenizer.apply_chat_template([{'content': 'machine', 'role': 'assistant'}], tokenize=False)
    
    # Clean up headers from responses too
    h_tokenized = re.sub(
        r'<\|begin_of_text\|><\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>',
        '',
        h_tokenized
    )
    a_tokenized = re.sub(
        r'<\|begin_of_text\|><\|start_header_id\|>system<\|end_header_id\|>.*?<\|eot_id\|>',
        '',
        a_tokenized
    )
    
    # Assign correct response as chosen, incorrect as rejected
    item['chosen'] = h_tokenized if example['model'] == 'human' else a_tokenized
    item['rejected'] = h_tokenized if example['model'] != 'human' else a_tokenized

    return item

def format_standard_template(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format an example for standard fine-tuning.
    
    Args:
        example: A dataset example containing text and labels
        
    Returns:
        Formatted example with instruction and response
    """
    # Clean the text
    text_to_detect = example['generation']
    text_to_detect = re.sub(r'\s+', ' ', text_to_detect)
    text_to_detect = text_to_detect.strip()
    
    # Determine the correct answer
    answer = 'human' if example['model'] == 'human' else 'machine'
    
    # Create the instruction
    instruction = f"""Given the following text:

    "{text_to_detect}"

    Analyze the text and determine if it was written by a human or generated by a large language model.
    Answer ONLY with "human" or "machine", without any additional comments."""
    
    # Format according to standard chat template
    return {
        'text': f"<|start_header_id|>user<|end_header_id|>{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>{answer}<|eot_id|>"
    }

def prepare_final_dataset(human_dataset: Dataset, ai_dataset: Dataset, args: argparse.Namespace) -> Dataset:
    """
    Combine human and AI datasets into a single dataset with proper formatting.
    
    Args:
        human_dataset: Dataset with human-written content
        ai_dataset: Dataset with AI-generated content
        args: Command line arguments
        
    Returns:
        Combined and formatted dataset
    """
    # Combine datasets first
    combined_dataset = concatenate_datasets([human_dataset, ai_dataset])
    
    # Apply the appropriate formatting
    if args.dpo_format:
        print("\nPreparing dataset in DPO format...")
        # Load the tokenizer for DPO formatting
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
        
        # Keep only necessary columns and apply DPO template
        column_names = list(combined_dataset.features)
        formatted_dataset = combined_dataset.map(
            lambda example: apply_dpo_template(example, tokenizer),
            remove_columns=column_names
        )
    else:
        print("\nPreparing dataset in standard fine-tuning format...")
        # Keep all original columns and add formatted text
        formatted_dataset = combined_dataset.map(format_standard_template)
    
    print(f"Final dataset size: {len(formatted_dataset)} examples")
    return formatted_dataset

def export_dataset(dataset: Dataset, args: argparse.Namespace) -> None:
    """
    Export the dataset in the requested format.
    
    Args:
        dataset: The formatted dataset to export
        args: Command line arguments
    """
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define a descriptive name for the dataset
    format_type = "dpo" if args.dpo_format else "standard"
    domains_str = "_".join(args.raid_domains)
    
    # Export based on chosen format
    if args.output_format == "disk":
        dataset_path = output_dir / f"dataset_{format_type}_{domains_str}"
        dataset.save_to_disk(dataset_path)
        print(f"Saved dataset to disk at: {dataset_path}")
        
    elif args.output_format == "json":
        # Convert to list of dictionaries for JSON export
        dataset_list = [example for example in dataset]
        
        json_filename = f"dataset_{format_type}_{domains_str}.json"
        json_path = output_dir / json_filename
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_list, f, indent=2, ensure_ascii=False)
        
        print(f"Saved dataset as JSON file: {json_path}")
        
    elif args.output_format == "hf":
        # Check if we have a repository ID
        if not args.hf_repo_id:
            raise ValueError("You must provide --hf_repo_id when using --output_format=hf")
        
        # Check for token in arguments or environment
        token = args.hf_token or os.environ.get('PUSH_HF_TOKEN')
        if not token:
            raise ValueError("HuggingFace token required. Provide it via --hf_token or set PUSH_HF_TOKEN env var")
        
        # Login to HuggingFace
        login(token=token)
        
        # Push to HuggingFace
        dataset.push_to_hub(args.hf_repo_id, private=True)
        print(f"Dataset pushed to HuggingFace: {args.hf_repo_id}")

def main():
    """Main function to execute the dataset balancing and preparation workflow."""
    args = parse_arguments()
    
    # Validate argument combinations
    if args.output_format == "hf" and not args.hf_repo_id:
        print("Error: --hf_repo_id is required when using --output_format=hf")
        return
    
    if len(args.raid_domains) != len(args.m4gt_domains):
        print("Error: The number of RAID domains must match the number of M4GT domains")
        return
    
    try:
        # Load datasets
        raid_dataset, m4gt_dataset = load_datasets(args)
        
        # Create balanced datasets
        human_dataset = balance_dataset_human(
            raid_dataset, m4gt_dataset,
            args.raid_domains, args.m4gt_domains,
            args.human_samples_per_domain
        )
        
        ai_dataset = balance_dataset_ai(
            raid_dataset, m4gt_dataset,
            args.raid_domains, args.m4gt_domains,
            args.raid_models, args.m4gt_models,
            args.raid_ai_samples_per_model, args.m4gt_ai_samples_per_model
        )
        
        # Analyze the datasets
        analyze_datasets(human_dataset, ai_dataset, args.raid_domains)
        
        # Prepare the final dataset with appropriate formatting
        final_dataset = prepare_final_dataset(human_dataset, ai_dataset, args)
        
        # Export the dataset in the requested format
        export_dataset(final_dataset, args)
        
        print("\nDataset preparation completed successfully!")
        
    except Exception as e:
        print(f"Error during dataset preparation: {e}")
        raise

if __name__ == '__main__':
    main()