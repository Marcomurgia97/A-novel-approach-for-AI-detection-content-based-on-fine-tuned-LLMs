import os
import re
import random
import argparse
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict

import pandas as pd
import datasets
from datasets import load_dataset, Dataset, concatenate_datasets, load_from_disk
from openai import OpenAI
import mistralai
import cohere
import google.generativeai as genai


def parse_arguments():
    """
    Parse command line arguments for dataset generation configuration.
    
    Returns:
        argparse.Namespace: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description='Generate and balance AI/human text datasets')
    
    # Dataset size parameters
    parser.add_argument('--total_samples', type=int, default=300,
                      help='Total number of samples in the dataset')
    parser.add_argument('--samples_per_model', type=int, default=50,
                      help='Number of samples per AI model')
    
    # Dataset configuration
    parser.add_argument('--domains', nargs='+', default=['reviews'],
                      help='Domains to use (reviews, finance, medicine, etc.)')
    parser.add_argument('--models', nargs='+', 
                      default=['cohere-chat', 'mistral-chat', 'gpt4'],
                      help='AI models to use')
    parser.add_argument('--rep_pen', action='store_true',
                      help='Enable repetition penalty')
    
    # Paths
    parser.add_argument('--data_path', type=str, default='~/.cache/huggingface/datasets',
                      help='Base path for loading and saving datasets')
    parser.add_argument('--output_path', type=str, 
                      default='~/.cache/huggingface/datasets/test_set',
                      help='Path to save the generated dataset')
    parser.add_argument('--output_name', type=str, default=None,
                      help='Name for the output dataset (default: auto-generated based on settings)')
    
    return parser.parse_args()


def truncate_string(text: str) -> str:
    """
    Truncate text at the last period to ensure complete sentences.
    
    Args:
        text (str): Text to truncate
        
    Returns:
        str: Truncated text ending with a complete sentence
    """
    last_point = text.rfind('.')
    if last_point != -1:
        return text[:last_point + 1]
    return text


def create_balanced_dataset_for_attack(
    data_h: Dataset, 
    data_ai: Dataset, 
    attack_type: str, 
    selected_titles: List[str]
) -> Tuple[Dataset, Dataset]:
    """
    Create a balanced dataset for a specific attack type with equal distribution
    of human and AI-generated samples.
    
    Args:
        data_h (Dataset): Human-generated text dataset
        data_ai (Dataset): AI-generated text dataset
        attack_type (str): Type of attack to filter for
        selected_titles (List[str]): List of titles to include in the dataset
        
    Returns:
        Tuple[Dataset, Dataset]: Balanced human and AI datasets
    """
    # Filter data by attack type
    attack_human = data_h.filter(lambda x: x['attack'] == attack_type)
    attack_ai = data_ai.filter(lambda x: x['attack'] == attack_type)

    # Split titles for sampling and greedy decoding
    titles_for_sampling = selected_titles[:75]
    titles_for_greedy = selected_titles[75:]
    
    # Filter human samples by title
    human_samples_sampling = attack_human.filter(
        lambda x: x['title'] in titles_for_sampling
    )
    human_samples_greedy = attack_human.filter(
        lambda x: x['title'] in titles_for_greedy
    )

    # Filter AI samples by title and decoding method
    ai_sampling = attack_ai.filter(
        lambda x: x['title'] in titles_for_sampling and x['decoding'] == 'sampling'
    )
    ai_greedy = attack_ai.filter(
        lambda x: x['title'] in titles_for_greedy and x['decoding'] == 'greedy'
    )

    ai_sampling_mistral = ai_sampling.filter(
        lambda x: (x['model'].startswith('mistral') and x['repetition_penalty'] == 'yes')).select(range(0, 25))
    ai_sampling_cohere = ai_sampling.filter(
        lambda x: (x['model'].startswith('cohere') and x['repetition_penalty'] == 'no')).select(range(25, 50))
    ai_sampling_gpt4 = ai_sampling.filter(
        lambda x: (x['model'].startswith('gpt4') and x['repetition_penalty'] == 'no')).select(range(50, 75))

    ai_sampling = concatenate_datasets([ai_sampling_mistral, ai_sampling_cohere, ai_sampling_gpt4])

    ai_greedy_mistral = ai_greedy.filter(
        lambda x: (x['model'].startswith('mistral') and x['repetition_penalty'] == 'no')).select(range(0, 25))
    ai_greedy_cohere = ai_greedy.filter(
        lambda x: (x['model'].startswith('cohere') and x['repetition_penalty'] == 'no')).select(range(25, 50))
    ai_greedy_gpt4 = ai_greedy.filter(
        lambda x: (x['model'].startswith('gpt4') and x['repetition_penalty'] == 'no')).select(range(50, 75))

    # Combine greedy datasets
    ai_greedy = concatenate_datasets([ai_greedy_mistral, ai_greedy_cohere, ai_greedy_gpt4])

    # Combine all samples
    human_samples = concatenate_datasets([human_samples_sampling, human_samples_greedy])
    ai_samples = concatenate_datasets([ai_sampling, ai_greedy])
    
    
    return human_samples, ai_samples


def create_complete_balanced_dataset(
    data_h: Dataset, 
    data_ai: Dataset, 
    selected_titles: List[str]
) -> Tuple[Dataset, Dataset]:
    """
    Create a complete balanced dataset across all attack types.
    
    Args:
        data_h (Dataset): Human-generated text dataset
        data_ai (Dataset): AI-generated text dataset
        selected_titles (List[str]): List of titles to include in the dataset
        
    Returns:
        Tuple[Dataset, Dataset]: Balanced human and AI datasets across all attack types
    """
    attack_types = set(data_ai['attack'])
    all_human_datasets = []
    all_ai_datasets = []

    for attack in attack_types:
        try:
            print(f"\nProcessing attack: {attack}")
            human_dataset, ai_dataset = create_balanced_dataset_for_attack(data_h, data_ai, attack, selected_titles)

            all_human_datasets.append(human_dataset)
            all_ai_datasets.append(ai_dataset)

            # Print statistics for the current attack type
            print(f"Human samples: {len(human_dataset)}")
            print(f"AI samples: {len(ai_dataset)}")
            print(f"AI greedy: {len(ai_dataset.filter(lambda x: x['decoding'] == 'greedy'))}")
            print(f"AI sampling: {len(ai_dataset.filter(lambda x: x['decoding'] == 'sampling'))}")

            greedy_titles = set(ai_dataset.filter(lambda x: x['decoding'] == 'greedy')['title'])
            sampling_titles = set(ai_dataset.filter(lambda x: x['decoding'] == 'sampling')['title'])
            print(f"Overlap between greedy and sampling titles: {len(greedy_titles & sampling_titles)} (should be 0)")

        except ValueError as e:
            print(f"Error processing attack {attack}: {str(e)}")
            continue

    # Combine all datasets
    if all_human_datasets and all_ai_datasets:
        final_human = concatenate_datasets(all_human_datasets)
        final_ai = concatenate_datasets(all_ai_datasets)
        return final_human, final_ai
    else:
        raise ValueError("No datasets were created")


def load_data(
    domains: List[str], 
    models: List[str], 
    num_samples: int, 
    data_path: str
) -> Dataset:
    """
    Load data from various sources based on the specified domain.
    
    Args:
        domains (List[str]): List of domains to load data from
        models (List[str]): List of AI models to include
        num_samples (int): Number of samples to include
        data_path (str): Base path for loading datasets
        
    Returns:
        Dataset: Combined dataset with human and AI samples
    """
    transformed_data = []
    domain = domains[0]  # Currently only supporting one domain at a time
    
    if domain not in ['reviews', 'finance', 'medicine']:
        # Load data for non-specific domains
        data = load_dataset("json", data_files=f"sources/{domain}_cohere.jsonl")['train'].remove_columns(
            ['source', 'source_ID'])
        data = data.filter(lambda x: (x['human_text'] is not None))
        print(f"Initial dataset size: {len(data)}")
        data = data.filter(lambda x: (len(x['human_text'].split()) < 500))
        print(f"After filtering long texts: {len(data)}")
        data = data.select(range(num_samples, len(data)))
        
        for item in data:
            prompt = item['prompt']
            human_text = item['human_text']
            machine_text = item['machine_text']
            
            if len(human_text.split()) < 50:
                print(f"Short human text: {human_text}")
                
            if 'abstracts' in domains:
                prompt = prompt.replace('150-220-word', '180-240-word')
                
            # Add human sample
            transformed_data.append({
                'prompt': prompt,
                'generation': human_text,
                'model': 'human',
                'attack': 'none',
                'domain': domain
            })
            
            # Add AI sample
            transformed_data.append({
                'prompt': prompt,
                'generation': machine_text,
                'model': 'gpt-3.5-turbo',
                'attack': 'none',
                'domain': domain
            })
            
    elif domain in ['finance', 'medicine']:
        # Load data for finance or medicine domains
        data = load_dataset("Hello-SimpleAI/HC3", trust_remote_code=True, name="all")
        size_of_texts = 160 if domain == 'finance' else 120
        data = data.filter(lambda x: (x['source'] == domain) and len(x['human_answers'][0].split()) > size_of_texts)
        
        # Filter and transform human answers
        filtered_human = data['train'].map(
            lambda x: {'model': 'human', 'text': x['human_answers'], 'prompt': x['question']}).select(
            range(num_samples // 2, num_samples))
            
        # Filter and transform AI answers
        filtered_ai = data['train'].map(
            lambda x: {'model': 'machine', 'text': x['chatgpt_answers'], 'prompt': x['question']}).select(
            range(num_samples // 2, num_samples))

        print(f"Intersection of questions: {len(set(filtered_human['question']).intersection(filtered_ai['question']))}")
        data = datasets.concatenate_datasets([filtered_human, filtered_ai])

        for item in data:
            min_words = "200" if domain == 'finance' else "120"
            transformed_data.append({
                'prompt': f"{item['question']}.  The text must be at least {min_words} words",
                'generation': item['text'][0],
                'model': 'human' if item['model'] == 'human' else 'machine',
                'attack': 'none',
                'domain': domain
            })

    elif domain == 'reviews':
        # Load data for reviews domain
        data = load_dataset('MarcoMurgia97/raid_training_set')['train']
        data = data.filter(lambda x: (x['domain'] == domain and x['attack'] != 'zero_width_space'))
        
        # Load test and validation sets to avoid overlaps
        test_set = load_from_disk(f'{data_path}/test_set/test_set_setting_3')
        val_set = load_from_disk(f'{data_path}/validation/validation_set')

        # Filter out prompts that are in test or validation sets
        prompts = list(set(test_set['prompt']))
        prompts += list(set(val_set['prompt']))
        prompts = [el.replace('.  The text must be at least 200 words', '') for el in prompts if el is not None]
        
        print(f"Initial data size: {len(data)}")
        data = data.filter(lambda x: (x['domain'] == domain and x['prompt'] not in prompts))
        print(f"After filtering out test/val prompts: {len(data)}")
        
        # Split data into human and AI
        data_h = data.filter(lambda x: (x['model'] == 'human'))
        data_ai = data.filter(lambda x: (x['model'] in models))
        
        # Find common titles
        human_titles = set(item['title'] for item in data_h)
        ai_titles = set(item['title'] for item in data_ai)
        common_titles = list(human_titles & ai_titles)
        print(f"Common titles: {len(common_titles)}")
        
        # Select titles and create balanced dataset
        selected_titles = common_titles[0:150]
        final_human_dataset, final_ai_dataset = create_complete_balanced_dataset(data_h, data_ai, selected_titles)
        
        print(f"Total human samples: {len(final_human_dataset)}")
        print(f"Total AI samples: {len(final_ai_dataset)}")
        
        # Combine datasets
        final_dataset = concatenate_datasets([final_human_dataset, final_ai_dataset])

        for item in final_dataset:
            transformed_data.append({
                'prompt': f"{item['prompt']}.",
                'decoding': item['decoding'],
                'generation': item['generation'],
                'model': 'human' if item['model'] == 'human' else item['model'],
                'attack': item['attack'],
                'domain': domain,
                'title': item['title']
            })

    # Create Hugging Face dataset
    return datasets.Dataset.from_list(transformed_data)


def generate_text_cohere(prompt: str, decoding: str) -> str:
    """
    Generate text using the Cohere API.
    
    Args:
        prompt (str): Text prompt
        decoding (str): Decoding method ('greedy' or 'sampling')
        
    Returns:
        str: Generated text
    """
    prompt = f'{prompt}. Only answer the request, without phrases like 'sure, here\'s...\' or similar phrases'
    co = cohere.Client(api_key=os.environ['COHERE_API_KEY'])
    
    res = co.chat(
        model="command",
        preamble="Write a fluent text.",
        chat_history=[
            {"role": "user", "message": "Hello"},
            {"role": "chatbot", "message": "Hi, how can I help you today?"},
        ],
        message=prompt,
        max_tokens=512,
        temperature=0.0 if decoding == 'greedy' else 1.0,
        frequency_penalty=0.0 if decoding == 'greedy' else 0.5,
        presence_penalty=0.0 if decoding == 'greedy' else 0.0,
        p=0.1 if decoding == 'greedy' else 1.0,
    )

    print(f"Cohere response length: {len(res.text.split())}")

    answer = res.text
    answer = re.sub(r'\s+', ' ', answer)
    
    if 'recipes' not in prompt.lower():
        answer = truncate_string(answer)
        
    return answer


def generate_text_mistral(prompt: str, decoding: str) -> str:
    """
    Generate text using the Mistral API.
    
    Args:
        prompt (str): Text prompt
        decoding (str): Decoding method ('greedy' or 'sampling')
        
    Returns:
        str: Generated text
    """
    api_key = os.environ["MISTRAL_API_KEY"]
    model = "open-mistral-7b"

    client = mistralai.Mistral(api_key=api_key)

    chat_response = client.chat.complete(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            },
        ],
        max_tokens=512,
        temperature=0.0 if decoding == 'greedy' else 1.0,
        frequency_penalty=0.0 if decoding == 'greedy' else 0.5,
        presence_penalty=0.0 if decoding == 'greedy' else 0.0,
        top_p=1.0,
    )
    
    answer = chat_response.choices[0].message.content
    answer = re.sub(r'\s+', ' ', answer)
    
    if 'recipes' not in prompt.lower():
        answer = truncate_string(answer)
        
    print(f"Mistral response length: {len(answer.split())}")
    return answer


def generate_text_gpt4(prompt: str, decoding: str) -> str:
    """
    Generate text using the OpenAI GPT-4 API.
    
    Args:
        prompt (str): Text prompt
        decoding (str): Decoding method ('greedy' or 'sampling')
        
    Returns:
        str: Generated text
    """
    prompt = f'{prompt}. Answer only the request, without phrases such as \'sure, here\'s...\' or similar'
    client = OpenAI(api_key=os.environ["OPEN_API_KEY"])
    
    chat_completion = client.chat.completions.create(
        model="gpt-4-1106-preview",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.0 if decoding == 'greedy' else 1.0,
        frequency_penalty=0.0 if decoding == 'greedy' else 0.5,
        presence_penalty=0.0 if decoding == 'greedy' else 0.0,
        top_p=0.1 if decoding == 'greedy' else 1.0,
    )
    
    response = chat_completion.choices[0].message.content
    response = re.sub(r'\s+', ' ', response)
    
    if 'recipes' not in prompt.lower():
        response = truncate_string(response)
        
    print(f"GPT-4 response length: {len(response.split())}")
    return response


def clean_text(example: Dict) -> Dict:
    """
    Clean text by removing extra whitespace.
    
    Args:
        example (Dict): Dataset example
        
    Returns:
        Dict: Example with cleaned text
    """
    text = example['generation']
    if not isinstance(text, str):
        return {'generation': None}
    return {'generation': re.sub(r'\s+', ' ', text)}


def generate_dataset(
    ds: Dataset, 
    total_samples: int, 
    models: List[str], 
    samples_per_model: int, 
    rep_pen: bool
) -> Dataset:
    """
    Generate a balanced dataset with human and AI-generated texts.
    
    Args:
        ds (Dataset): Source dataset
        total_samples (int): Total samples to generate
        models (List[str]): List of AI models to use
        samples_per_model (int): Number of samples per model
        rep_pen (bool): Whether to use repetition penalty
        
    Returns:
        Dataset: Generated dataset
    """
    human_samples = int(total_samples * 0.5)
    
    # Filter human samples
    ds_h = ds.filter(lambda example: example['model'] == 'human').select(range(human_samples))
    ds_h = ds_h.map(clean_text)
    
    list_of_ds = [ds_h]
    
    # Generate AI samples for each model
    for i, model in enumerate(models):
        start_idx = i * samples_per_model
        end_idx = start_idx + samples_per_model
        halfway = start_idx + samples_per_model // 2
        
        # Select samples for this model
        model_samples = ds.filter(lambda example: example['model'] != 'human').select(range(start_idx, end_idx))
        
        # Generate with greedy decoding
        if model.startswith('gpt4'):
            greedy_samples = model_samples.select(range(0, samples_per_model // 2)).map(
                lambda x: {'generation': generate_text_gpt4(x['prompt'], 'greedy'), 
                          'model': model,
                          'decoding': 'greedy',
                          'repetition_penalty': 'no'}
            )
            list_of_ds.append(greedy_samples)

            sampling_samples = model_samples.select(range(samples_per_model // 2, samples_per_model)).map(
                lambda x: {'generation': generate_text_gpt4(x['prompt'], 'sampling'),
                          'model': model,
                          'decoding': 'sampling', 
                          'repetition_penalty': 'yes' if rep_pen else 'no'}
            )
            list_of_ds.append(sampling_samples)
            
        elif model.startswith('cohere'):
            greedy_samples = model_samples.select(range(0, samples_per_model // 2)).map(
                lambda x: {'generation': generate_text_cohere(x['prompt'], 'greedy'), 
                          'model': model,
                          'decoding': 'greedy',
                          'repetition_penalty': 'no'}
            )
            list_of_ds.append(greedy_samples)

            sampling_samples = model_samples.select(range(samples_per_model // 2, samples_per_model)).map(
                lambda x: {'generation': generate_text_cohere(x['prompt'], 'sampling'),
                          'model': model,
                          'decoding': 'sampling', 
                          'repetition_penalty': 'no'}
            )
            list_of_ds.append(sampling_samples)
            
        elif model.startswith('mistral'):
            greedy_samples = model_samples.select(range(0, samples_per_model // 2)).map(
                lambda x: {'generation': generate_text_mistral(x['prompt'], 'greedy'), 
                          'model': model,
                          'decoding': 'greedy',
                          'repetition_penalty': 'no'}
            )
            list_of_ds.append(greedy_samples)

            sampling_samples = model_samples.select(range(samples_per_model // 2, samples_per_model)).map(
                lambda x: {'generation': generate_text_mistral(x['prompt'], 'sampling'),
                          'model': model,
                          'decoding': 'sampling', 
                          'repetition_penalty': 'yes' if rep_pen else 'no'}
            )
            list_of_ds.append(sampling_samples)

    return datasets.concatenate_datasets(list_of_ds)


def main():
    """
    Main function to execute the dataset generation pipeline.
    """
    # Parse command-line arguments
    args = parse_arguments()
    
    # Calculate human/AI sample counts
    human_samples = int(args.total_samples * 0.5)
    ai_samples_per_model = args.samples_per_model
    
    # Set up output path
    output_path = os.path.expanduser(args.output_path)
    os.makedirs(output_path, exist_ok=True)
    
    # Generate output name if not provided
    if args.output_name is None:
        rep_suffix = '_rep_pen' if args.rep_pen else ''
        args.output_name = f"test_set_setting_4_{args.domains[0]}{rep_suffix}_v2"
    
    print(f"=== Dataset Generation Configuration ===")
    print(f"Domains: {args.domains}")
    print(f"Models: {args.models}")
    print(f"Total samples: {args.total_samples}")
    print(f"Human samples: {human_samples}")
    print(f"AI samples per model: {ai_samples_per_model}")
    print(f"Using repetition penalty: {args.rep_pen}")
    print(f"Output path: {output_path}/{args.output_name}")
    print(f"=======================================")
    
    # Load data
    dataset = load_data(args.domains, args.models, args.total_samples, args.data_path)
    print(f"Initial dataset loaded: {len(dataset)} samples")
    
    # Generate new samples if needed (not for reviews which are pre-loaded)
    if args.domains[0] != 'reviews':
        dataset = generate_dataset(
            dataset, 
            args.total_samples,
            args.models,
            args.samples_per_model,
            args.rep_pen
        )
        print(f"Dataset generated: {len(dataset)} samples")
    
    
    # Save the dataset
    dataset.save_to_disk(f'{output_path}/{args.output_name}')
    print(f"Dataset saved to {output_path}/{args.output_name}")


if __name__ == "__main__":
    main()
