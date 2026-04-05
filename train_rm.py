import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from model.models import load_models
from utils import get_dataset_loader, apply_lora

BATCH_SIZE = 4
EPOCHS = 1
LAMBDA_REG = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

rm_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
rm_tokenizer.pad_token = rm_tokenizer.eos_token

reward_model = AutoModelForSequenceClassification.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    num_labels=1
)
reward_model.config.pad_token_id = rm_tokenizer.eos_token_id 
reward_model = apply_lora(reward_model, task_type="SEQ_CLS")
reward_model = reward_model.to(device)
data_training = get_dataset_loader("rm")
data_test = get_dataset_loader("rm", test_set=True)

optimizer = torch.optim.AdamW(reward_model.parameters(), lr=1e-5)

for epoch in range(EPOCHS):
    reward_model.train()
    pbar = tqdm(data_training.iter(batch_size=BATCH_SIZE), desc=f"Epoch {epoch+1}/{EPOCHS}", total=len(data_training) // BATCH_SIZE)
    for batch in pbar:
        chosen = [p + c for p, c in zip(batch["prompt"], batch["chosen"])]
        rejected = [p + r for p, r in zip(batch["prompt"], batch["rejected"])]

        chosen_tokenized = rm_tokenizer(
            chosen, return_tensors="pt", padding=True, truncation=True
        )
        rejected_tokenized = rm_tokenizer(
            rejected, return_tensors="pt", padding=True, truncation=True
        )

        chosen_tokenized = {k: v.to(device) for k, v in chosen_tokenized.items()}
        rejected_tokenized = {k: v.to(device) for k, v in rejected_tokenized.items()}

        chosen_output = reward_model(**chosen_tokenized)
        rejected_output = reward_model(**rejected_tokenized)

        preference_accuracy = (
            chosen_output.logits > rejected_output.logits
        ).float().mean()

        loss = (
            -torch.log(torch.sigmoid(chosen_output.logits - rejected_output.logits)).mean()
            + LAMBDA_REG * (chosen_output.logits**2 + rejected_output.logits**2).mean()
        )

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{preference_accuracy.item():.4f}"
        })

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# Evaluation
reward_model.eval()
running_preference_accuracy = 0.0
reward_distribution = []
num_batches = 0

with torch.no_grad():
    pbar_eval = tqdm(data_test.iter(batch_size=BATCH_SIZE), desc="Evaluating", total=len(data_test) // BATCH_SIZE)
    for batch in pbar_eval:
        chosen = [p + c for p, c in zip(batch["prompt"], batch["chosen"])]
        rejected = [p + r for p, r in zip(batch["prompt"], batch["rejected"])]

        chosen_tokenized = rm_tokenizer(
            chosen, return_tensors="pt", padding=True, truncation=True
        )
        rejected_tokenized = rm_tokenizer(
            rejected, return_tensors="pt", padding=True, truncation=True
        )

        chosen_tokenized = {k: v.to(device) for k, v in chosen_tokenized.items()}
        rejected_tokenized = {k: v.to(device) for k, v in rejected_tokenized.items()}

        chosen_output = reward_model(**chosen_tokenized)
        rejected_output = reward_model(**rejected_tokenized)

        reward_distribution.append(chosen_output.logits.mean().item())
        reward_distribution.append(rejected_output.logits.mean().item())

        running_preference_accuracy += (
            chosen_output.logits > rejected_output.logits
        ).float().mean().item()
        num_batches += 1

print(f"Preference Accuracy: {running_preference_accuracy / num_batches:.4f}")
print(f"Reward Distribution: {reward_distribution}")
# save as frozen artifact
reward_model = reward_model.merge_and_unload()
reward_model.eval()
reward_model.save_pretrained("./model/reward_model", safe_serialization=False)
