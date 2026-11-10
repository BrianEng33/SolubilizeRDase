import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig

# Google Gemini (AIO) code suggestions

# 1. Load the ESM3 Open model and send to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ESM3.from_pretrained("esm3-sm-open-v1").to(device)

# 2. Load the Wildtype Structure
# ESMProtein.from_pdb automatically parses coordinates, sequence, and secondary structure
wt_pdb_path = "wildtype.pdb" 
protein_data = ESMProtein.from_pdb(wt_pdb_path)

# 3. Define your mutation (e.g., mutating the 10th residue 'A' to 'G')
mutation_position = 9  # 0-indexed position
wt_amino_acid = protein_data.sequence[mutation_position]
mut_amino_acid = "G"

print(f"Wildtype Sequence: {protein_data.sequence}")
print(f"Mutating {wt_amino_acid} -> {mut_amino_acid} at index {mutation_position}")

# 4. Construct the Mutant Sequence Track while KEEPING the Wildtype Structure
mutant_sequence = list(protein_data.sequence)
mutant_sequence[mutation_position] = mut_amino_acid
mutant_sequence = "".join(mutant_sequence)

# Create a new protein prompt mixing the mutant sequence and wildtype coordinates
mutant_protein_prompt = ESMProtein(
    sequence=mutant_sequence,
    coordinates=protein_data.coordinates, # Keeps the precise WT structure backbones
)

# 5. Get Model Predictions (Log-likelihood estimation)
with torch.no_grad():
    # Forward pass to fetch logits for the sequence track
    output = model.forward(mutant_protein_prompt)
    
    # Sequence logits have shape: (batch_size, sequence_length, alphabet_size)
    # Tokenize your specific target amino acid to grab its exact log-prob
    sequence_logits = output.sequence_logits
    sequence_log_probs = torch.log_softmax(sequence_logits, dim=-1)
    
    # Tokenize amino acids using the ESM3 sequence tokenizer
    tokenizer = model.sequence_tokenizer
    wt_token = tokenizer.encode(wt_amino_acid)[0]
    mut_token = tokenizer.encode(mut_amino_acid)[0]
    
    # Extract the log probabilities at the mutation site
    # (Accounting for any potential structural padding or batch indices)
    wt_score = sequence_log_probs[0, mutation_position + 1, wt_token].item()
    mut_score = sequence_log_probs[0, mutation_position + 1, mut_token].item()
    
    # Score variance (Zero-shot variant effect score)
    # Higher/Positive value usually implies a more stable or tolerated mutation
    variant_effect_score = mut_score - wt_score

print(f"Wildtype Log-Prob: {wt_score:.4f}")
print(f"Mutant Log-Prob: {mut_score:.4f}")
print(f"Zero-shot Variant Score (Mut - WT): {variant_effect_score:.4f}")
