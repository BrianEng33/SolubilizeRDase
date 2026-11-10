import torch
import torch.nn.functional as F
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, ESM3InferenceClient
from esm.utils.constants.esm3 import SEQUENCE_VOCAB

def score_mutant_with_structure(
    pdb_path: str, 
    mutation_str: str, 
    chain_id: str = "A", 
    device: str = "cuda"
) -> float:
    """
    Scores a mutant residue based on a wild-type structure track using ESM3.
    
    Args:
        pdb_path: Path to the wild-type PDB file.
        mutation_str: Mutation string format (e.g., 'D56L' where D is WT, 56 is 1-based index, L is mutant).
        chain_id: The specific chain identifier in the PDB.
        device: 'cuda' or 'cpu'.
        
    Returns:
        The log-likelihood ratio (LLR) score. Positive values generally mean 
        the model finds the mutant favorable/tolerated relative to the WT in this context.
    """
    # 1. Parse mutation string (e.g., "D56L")
    wt_aa = mutation_str[0]
    mut_aa = mutation_str[-1]
    res_idx = int(mutation_str[1:-1]) - 1 # Convert to 0-based indexing

    # 2. Load the ESM3 local open model
    model: ESM3InferenceClient = ESM3.from_pretrained("esm3-sm-open-v1").to(device)
    
    # 3. Instantiate the protein object from the wild-type PDB structure
    # This populates both the sequence and the 3D structure tracks
    protein = ESMProtein.from_pdb(pdb_path, chain_id=chain_id)
    
    # Sanity check to ensure the sequence matches our expected wild-type residue
    assert protein.sequence[res_idx] == wt_aa, f"Mismatch: Found {protein.sequence[res_idx]} at position {res_idx+1}, expected {wt_aa}"
    
    # 4. For less biased, structurally-conditioned predictions, mask the target position's sequence
    # converting the sequence string to a list to modify the target position
    seq_list = list(protein.sequence)
    seq_list[res_idx] = "_"  # "_" acts as the mask token in raw strings
    protein.sequence = "".join(seq_list)
    
    # 5. Tokenize/Encode the tracks into tensors
    protein_tensor = model.encode(protein)
    
    # Send tensors to the proper execution device
    protein_tensor = protein_tensor.to(device)
    
    # 6. Perform the forward pass to obtain structural and sequential contextual representations
    with torch.no_grad():
        output = model.forward(protein_tensor)
        logits_output = model.decode(output)
        
    # The sequence logits shape is (1, Sequence_Length + 2, Vocab_Size) due to BOS/EOS tokens
    # Offset index by 1 to skip the BOS token in the tensor track
    token_idx = res_idx + 1
    seq_logits = logits_output.sequence[0, token_idx, :]
    
    # 7. Extract the vocabulary token maps
    token_to_index = SEQUENCE_VOCAB.token_to_index
    
    wt_token = token_to_index.get(wt_aa)
    mut_token = token_to_index.get(mut_aa)
    
    # 8. Compute log probabilities using log_softmax
    log_probs = F.log_softmax(seq_logits, dim=-1)
    
    wt_log_prob = log_probs[wt_token].item()
    mut_log_prob = log_probs[mut_token].item()
    
    # Calculate the log-likelihood ratio (LLR)
    llr_score = mut_log_prob - wt_log_prob
    
    print(f"--- Mutation Analysis ({mutation_str}) ---")
    print(f"Wildtype Log Prob:  {wt_log_prob:.4f}")
    print(f"Mutant Log Prob:    {mut_log_prob:.4f}")
    print(f"LLR Score:          {llr_score:.4f}")
    
    return llr_score

# Example invocation (Replace with your own structural target and variant)
# score_mutant_with_structure("wildtype.pdb", "D56L")