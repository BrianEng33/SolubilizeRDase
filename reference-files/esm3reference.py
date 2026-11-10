import torch
from huggingface_hub import login
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, ESM3InferenceClient

# 1. Authenticate with Hugging Face Hub (Required to download weights)
# Ensure your token has "Read" permissions
login()

# 2. Load the ESM3 model locally onto your GPU or CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
model: ESM3InferenceClient = ESM3.from_pretrained("esm3-sm-open-v1", cache_dir = "/Users/brian/Desktop/Education/Princeton/Fall 2026/IW/SolubilizeRDase/esm3sm-model").to(device)

# 3. Load the Wildtype Structure (from a local PDB file)
# ESMProtein.from_pdb automatically tokenizes both the sequence and 3D structure coordinates
wt_protein = ESMProtein.from_pdb("path/to/wildtype.pdb")

# Define your mutant sequence (must match the length of the wildtype)
mutant_sequence = "M...MUTANT_SEQUENCE...K" 

# 4. Construct the Masked Prompt
# We mask out the sequence positions that we want ESM3 to evaluate/score,
# but we leave the 3D structure coordinates fully intact.
prompt_seq = list(wt_protein.sequence)
masked_positions = []

for i, (wt_aa, mut_aa) in enumerate(zip(wt_protein.sequence, mutant_sequence)):
    if wt_aa != mut_aa:
        prompt_seq[i] = "_"  # "_" represents the mask token in ESM3
        masked_positions.append(i)

# Update the sequence track with the masked string while retaining wildtype structure tracks
prompt_protein = ESMProtein(
    sequence="".join(prompt_seq),
    coordinates=wt_protein.coordinates,
    secondary_structure=wt_protein.secondary_structure,
    sasa=wt_protein.sasa
)

# 5. Get Model Predictions
# We pass the prompt to the model to infer probabilities for the masked tokens
with torch.no_grad():
    # Forward pass returns the log probabilities across all token tracks
    output_logits = model.forward(prompt_protein)
    
    # Access the sequence track logits
    sequence_logits = output_logits.sequence  # Shape: (1, sequence_length, alphabet_size)
    sequence_log_probs = torch.log_softmax(sequence_logits, dim=-1)

# 6. Score the Mutation
# We compare the model's log-probability score for the mutant amino acid vs. the wildtype amino acid
total_score = 0.0

print(f"{'Position':<10}{'WT':<5}{'MUT':<5}{'Score (ΔLL)':<12}")
print("-" * 35)

for pos in masked_positions:
    wt_aa = wt_protein.sequence[pos]
    mut_aa = mutant_sequence[pos]
    
    # Convert characters to token IDs using the model's tokenizer
    wt_token_id = model.tokenizer.sequence_tokenizer.encode(wt_aa)[0]
    mut_token_id = model.tokenizer.sequence_tokenizer.encode(mut_aa)[0]
    
    # Extract log probabilities for this specific position
    wt_log_prob = sequence_log_probs[0, pos, wt_token_id].item()
    mut_log_prob = sequence_log_probs[0, pos, mut_token_id].item()
    
    # Score is the difference in log-likelihood (Mutant - Wildtype)
    # Higher/less negative numbers mean the mutation is better tolerated by the structure
    delta_score = mut_log_prob - wt_log_prob
    total_score += delta_score
    
    print(f"{pos:<10}{wt_aa:<5}{mut_aa:<5}{delta_score:<12.4f}")

print("-" * 35)
print(f"Total Mutational Fitness Score: {total_score:.4f}")
