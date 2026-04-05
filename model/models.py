import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_models(reward_model=False, policy_model=False, tokenizer=True)->tuple:
    # Policy model
    policy_model_name = "HuggingFaceTB/SmolLM2-360M"
    reward_model_name = "meta-llama/Llama-3.2-1B-Instruct"    

    if tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(policy_model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if policy_model:
        policy_model = AutoModelForCausalLM.from_pretrained(policy_model_name, torch_dtype=torch.bfloat16, device_map="auto",)
        policy_model.gradient_checkpointing_enable()
    
    if reward_model:
        reward_model = AutoModelForCausalLM.from_pretrained(reward_model_name, torch_dtype=torch.bfloat16, device_map="auto")
    
    return policy_model, reward_model, tokenizer

if __name__ == "__main__":
    policy_model, reward_model, tokenizer = load_models(reward_model=True, policy_model=True, tokenizer=True)
    print("Tokenizer:", tokenizer)
    # total parameters
    total_params = sum(p.numel() for p in policy_model.parameters())
    print("Total parameters:", total_params)
    total_params = sum(p.numel() for p in reward_model.parameters())
    print("Total parameters:", total_params)

    print("Memory: ",torch.cuda.memory_allocated() / 1e9, "GB")
    
    