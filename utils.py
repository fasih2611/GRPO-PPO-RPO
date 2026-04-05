from datasets import load_dataset
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from datasets import Dataset

def split_prompt_response(text):
    """Split HH-RLHF format into prompt and response."""
    split_token = "Assistant:"
    if split_token not in text:
        return None, None
    prompt, response = text.split(split_token, 1)
    prompt = prompt + split_token  
    response = response.strip()
    return prompt, response


def process_sft(example):
        prompt, response = split_prompt_response(example["chosen"])
        return {
            "prompt": prompt,
            "response": response
        }

def process_rm(example):
    prompt_c, chosen = split_prompt_response(example["chosen"])
    prompt_r, rejected = split_prompt_response(example["rejected"])

    # sanity: prompts should match
    assert prompt_c == prompt_r

    return {
        "prompt": prompt_c,
        "chosen": chosen,
        "rejected": rejected
    }

def process_dpo(example):
    prompt_c, chosen = split_prompt_response(example["chosen"])
    prompt_r, rejected = split_prompt_response(example["rejected"])

    assert prompt_c == prompt_r

    return {
        "prompt": prompt_c,
        "chosen": chosen,
        "rejected": rejected
    }

def apply_lora(model, task_type="CAUSAL_LM"):
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=task_type
    )
    model.enable_input_require_grads()
    return get_peft_model(model, lora_config)
    

def get_dataset_loader(loader: str,test_set=False) -> Dataset:
    if test_set:
        dataset = load_dataset("Anthropic/hh-rlhf", split="test")
    else:
        dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    loader = loader.lower()

    

    if loader == "sft":
        return dataset.map(process_sft, remove_columns=dataset.column_names)
    elif loader == "rm":
        return dataset.map(process_rm, remove_columns=dataset.column_names)
    elif loader == "dpo":
        return dataset.map(process_dpo, remove_columns=dataset.column_names)
    else:
        raise ValueError(f"Unknown loader type: {loader}")


# small check to see printing of dataset
if __name__ == "__main__":
    dataset = load_dataset("Anthropic/hh-rlhf")
    # print out one example from training set
    print("chosen:")
    print(dataset["train"][0]["chosen"])
    print("rejected:")
    print(dataset["train"][0]["rejected"])

    print(get_dataset_loader("sft"))
    print(get_dataset_loader("rm"))
    print(get_dataset_loader("dpo"))
    